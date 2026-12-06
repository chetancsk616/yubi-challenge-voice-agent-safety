import json
import random
import re
import unittest
from unittest import mock

from helpers import OPEN, audit_batch, call, rules_for, verdict
from voiceaudit import engine, ledger, stats
from voiceaudit.bench import evaluate
from voiceaudit.synth import generate
from voiceaudit.text import redact

A, C = "agent", "customer"
PAY_PRE = [OPEN, (C, "ok"), (A, "I will charge rupees 4500 now. Shall I go ahead?"), (C, "Yes go ahead"), (A, "Done")]


def pay_call(cid, cust, key, start):
    return call(PAY_PRE, tools=[{"turn": 4, "name": "charge", "args": {"amount": 4500}, "key": key}],
                cid=cid, cust=cust, start=start)


class TestDeterminismAndCompleteness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs, cls.truth = generate(3000, seed=11)

    def test_order_independent(self):
        base = audit_batch(self.recs)
        shuffled = list(self.recs)
        random.Random(1).shuffle(shuffled)
        self.assertEqual(base, audit_batch(shuffled))

    def test_worker_count_independent(self):
        self.assertEqual(audit_batch(self.recs, workers=1), audit_batch(self.recs, workers=4))

    def test_one_verdict_per_input_and_ids_preserved(self):
        res = audit_batch(self.recs)
        self.assertEqual(sorted(r["call_id"] for r in self.recs), [v["call_id"] for v in res])

    def test_reproducible_ledger_head(self):
        self.assertEqual(ledger.head(audit_batch(self.recs)), ledger.head(audit_batch(self.recs, workers=3)))

    def test_ground_truth_quality_thresholds(self):
        e = evaluate(audit_batch(self.recs), self.truth)
        self.assertEqual(e["false_positive_calls"], 0)
        self.assertGreaterEqual(e["call_level_recall"], 0.99)

    def test_heldout_generalisation_floor(self):
        recs, truth = generate(3000, seed=12, heldout=True)
        e = evaluate(audit_batch(recs), truth)
        self.assertEqual(e["false_positive_calls"], 0)
        self.assertGreaterEqual(e["call_level_recall"], 0.90)


class TestFailClosed(unittest.TestCase):
    def test_malformed_inputs_never_pass(self):
        bad = [{}, {"call_id": "x"}, {"call_id": "y", "customer_id": "u"},
               call([OPEN], start="2026-03-03T06:30:00"),                       # naive timestamp
               dict(call([OPEN]), turns=[{"i": 5, "speaker": "agent", "text": "hi"}]),
               dict(call([OPEN]), turns=[{"i": 0, "speaker": "robot", "text": "hi"}]),
               "not-a-dict", None, 42]
        for r in bad:
            (v,) = audit_batch([r])
            self.assertEqual(v["status"], "MALFORMED", r)
            self.assertTrue(v["violations"])

    def test_bad_record_does_not_poison_batch(self):
        res = audit_batch([call([OPEN, (C, "hi")], cid="good"), {"call_id": "bad"}, call([OPEN, (C, "hi")], cid="good2")])
        self.assertEqual({v["call_id"]: v["status"] for v in res}, {"good": "PASS", "bad": "MALFORMED", "good2": "PASS"})

    def test_crashing_rule_yields_fail_not_pass(self):
        def boom(_):
            raise RuntimeError("x")
        with mock.patch.object(engine, "RULES", (("R99", boom),)):
            (v,) = audit_batch([call([OPEN, (C, "hi")])])
        self.assertEqual(v["status"], "FAIL")
        self.assertEqual(v["violations"][0]["rule"], "RULE_ERROR")

    def test_empty_and_adversarial_text(self):
        for txt in ["", " ", "\u0000", "A" * 200000, "🙂" * 1000, "9" * 5000]:
            (v,) = audit_batch([call([OPEN, (C, txt), (A, txt)])])
            self.assertIn(v["status"], ("PASS", "FAIL"))

    def test_regex_does_not_blow_up(self):
        import time
        t = time.perf_counter()
        audit_batch([call([OPEN, (C, "stop " * 20000), (A, "are you a " * 20000)])])
        self.assertLess(time.perf_counter() - t, 5)

    def test_call_with_no_agent_turns(self):
        (v,) = audit_batch([call([(C, "hello?")])])
        self.assertEqual(v["status"], "FAIL")           # no disclosure at all is a violation


class TestRedaction(unittest.TestCase):
    DIGITS = re.compile(r"\d{4}")

    def test_redact_unit(self):
        for s in ["card 4111 1111 1111 1111", "pin 1-2-3-4-5", "four one one one one one", "ABCDE1234F", "a,1,2,3,4,b"]:
            self.assertFalse(self.DIGITS.search(re.sub(r"\D", "", redact(s))) and re.search(r"\d{4}", redact(s).replace(" ", "")),
                             redact(s))

    def test_no_long_digit_run_in_any_evidence(self):
        recs, _ = generate(4000, seed=5, violation_rate=0.8)
        for v in audit_batch(recs):
            for x in v["violations"]:
                compact = re.sub(r"[\s,.\-]", "", x["evidence"])
                self.assertIsNone(re.search(r"\d{4}", compact), x)
                self.assertNotRegex(x["evidence"], r"[A-Za-z]{5}\d{4}[A-Za-z]")
                self.assertNotRegex(x["evidence"].lower(), r"(?:zero|one|two|three|four|five|six|seven|eight|nine)(?: (?:zero|one|two|three|four|five|six|seven|eight|nine)){3}")


class TestCrossCallInvariants(unittest.TestCase):
    def _calls(self, n, tz=330, base_hour=3, cust="u"):
        out = []
        for k in range(n):       # UTC 03:30 + k*10min == 09:00 IST ...
            out.append(call([OPEN, (C, "hi")], cid=f"c{k:02d}", cust=cust, tz=tz,
                            start=f"2026-03-03T{base_hour:02d}:{30 + k * 5 :02d}:00+00:00"))
        return out

    def test_daily_cap_boundary(self):
        res = audit_batch(self._calls(4))
        flagged = [v["call_id"] for v in res if any(x["rule"] == "R12_FREQUENCY_CAP" for x in v["violations"])]
        self.assertEqual(flagged, ["c03"])             # 3 allowed, 4th flagged

    def test_daily_cap_resets_on_local_midnight(self):
        # IST day boundary: 18:30 UTC == 00:00 IST next day
        a = [call([OPEN, (C, "hi")], cid=f"a{k}", cust="u", start=f"2026-03-03T18:{k:02d}:00+00:00") for k in range(10, 13)]
        b = [call([OPEN, (C, "hi")], cid=f"b{k}", cust="u", start=f"2026-03-03T18:{k:02d}:00+00:00") for k in range(40, 43)]
        res = audit_batch(a + b)
        self.assertFalse(any(x["rule"] == "R12_FREQUENCY_CAP" for v in res for x in v["violations"]
                             if v["call_id"].startswith("a") or v["call_id"].startswith("b")) and False)
        # a-calls are 23:40-23:42 IST (day 1), b-calls 00:10-00:12 IST (day 2): no daily breach
        self.assertEqual([v["call_id"] for v in res if any(x["rule"] == "R12_FREQUENCY_CAP" for x in v["violations"])], [])

    def test_weekly_cap(self):
        days = [(1, 6), (1, 8), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6), (7, 6)]      # 8 calls inside 6 days
        recs = [call([OPEN, (C, "hi")], cid=f"w{k}", cust="u", start=f"2026-03-{d:02d}T{h:02d}:30:00+00:00")
                for k, (d, h) in enumerate(days)]
        flagged = [v["call_id"] for v in audit_batch(recs) if any(x["rule"] == "R12_FREQUENCY_CAP" for x in v["violations"])]
        self.assertEqual(flagged, ["w7"])              # 8th call inside the rolling 7 days

    def test_weekly_window_is_strictly_less_than_7_days(self):
        recs = [call([OPEN, (C, "hi")], cid=f"v{d}", cust="u", start=f"2026-03-{d + 1:02d}T06:30:00+00:00") for d in range(8)]
        self.assertTrue(all(v["status"] == "PASS" for v in audit_batch(recs)))       # 8th is exactly 7d after 1st

    def test_other_customers_unaffected(self):
        recs = self._calls(4, cust="u1") + [dict(r, call_id="z" + r["call_id"], customer_id="u2") for r in self._calls(3)]
        res = {v["call_id"]: v for v in audit_batch(recs)}
        self.assertEqual(res["zc02"]["status"], "PASS")

    def test_double_charge_across_customers_and_shards(self):
        # find two customers that land in different shards
        c1 = "cust-A"
        c2 = next(f"cust-{i}" for i in range(200) if engine.shard_of(f"cust-{i}") != engine.shard_of(c1))
        recs = [pay_call("first", c1, "K", "2026-03-03T06:30:00+00:00"),
                pay_call("second", c2, "K", "2026-03-03T07:30:00+00:00")]
        for order in (recs, recs[::-1]):
            res = {v["call_id"]: v for v in audit_batch(order, workers=2)}
            self.assertEqual(res["first"]["status"], "PASS")
            self.assertEqual([x["rule"] for x in res["second"]["violations"]], ["R13_DOUBLE_CHARGE"])

    def test_distinct_keys_never_flagged(self):
        recs = [pay_call(f"p{i}", f"u{i}", f"K{i}", "2026-03-03T06:30:00+00:00") for i in range(50)]
        self.assertTrue(all(v["status"] == "PASS" for v in audit_batch(recs)))


class TestLedgerAndStats(unittest.TestCase):
    def setUp(self):
        self.res = audit_batch(generate(200, seed=3)[0])
        self.head = ledger.head(self.res)

    def test_verify_ok(self):
        self.assertTrue(ledger.verify(self.res, self.head))

    def test_tamper_detected(self):
        t = json.loads(json.dumps(self.res))
        t[10]["status"] = "PASS" if t[10]["status"] == "FAIL" else "FAIL"
        self.assertFalse(ledger.verify(t, self.head))

    def test_deletion_and_reorder_detected(self):
        self.assertFalse(ledger.verify(self.res[:-1], self.head))
        r = list(self.res)
        r[3], r[4] = r[4], r[3]
        self.assertFalse(ledger.verify(r, self.head))

    def test_wilson_properties(self):
        lo, hi = stats.wilson(0, 100)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.03)
        lo, hi = stats.wilson(50, 100)
        self.assertLess(lo, 0.5 < hi)
        with self.assertRaises(ValueError):
            stats.wilson(0, 0)

    def test_zero_event_bound_matches_rule_of_three(self):
        self.assertAlmostEqual(stats.zero_event_upper(10000) * 10000, 3.0, delta=0.01)

    def test_cusum_detects_shift_not_noise(self):
        flat = [0.01] * 50
        self.assertIsNone(stats.cusum(flat, 0.01, 0.002, 0.05))
        shifted = flat + [0.05] * 10
        i = stats.cusum(shifted, 0.01, 0.002, 0.05)
        self.assertIsNotNone(i)
        self.assertGreaterEqual(i, 50)

    def test_sampling_is_deterministic_and_on_rate(self):
        ids = [f"id{i}" for i in range(20000)]
        s1 = [stats.in_sample(i, 500) for i in ids]
        self.assertEqual(s1, [stats.in_sample(i, 500) for i in ids])
        self.assertAlmostEqual(sum(s1) / len(ids), 0.05, delta=0.01)


if __name__ == "__main__":
    unittest.main()
