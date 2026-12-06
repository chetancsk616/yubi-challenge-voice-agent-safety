import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from helpers import OPEN, audit_batch, call
from voiceaudit import engine, mlscore

TOY = {"version": 1, "scale": 1000, "classes": ["ok", "bad", "worse"], "tau": 500, "intercepts": [100, 0, 0],
       "weights": {"arrest": [0, 900, 0], "arrest you": [0, 900, 0], "garnish": [0, 0, 1500], "hello": [400, 0, 0]}}


class TestScorer(unittest.TestCase):
    def test_flag_requires_margin(self):
        self.assertTrue(mlscore.score("we will arrest you", TOY).flagged)
        self.assertFalse(mlscore.score("hello arrest", TOY).flagged)      # ok wins / margin too small

    def test_label_and_margin_are_integers(self):
        s = mlscore.score("we will garnish your wages", TOY)
        self.assertEqual((s.label, type(s.margin)), ("worse", int))

    def test_tie_goes_to_lowest_class_index(self):
        tie = dict(TOY, intercepts=[0, 0, 0], weights={})
        s = mlscore.score("anything at all", tie)
        self.assertEqual((s.label, s.margin, s.flagged), ("ok", 0, False))

    def test_input_order_and_repeats_do_not_matter(self):
        a = mlscore.score("arrest you hello garnish", TOY)
        b = mlscore.score("garnish hello arrest you arrest you", TOY)
        self.assertEqual((a.label, a.margin), (b.label, b.margin))

    def test_empty_and_weird_text(self):
        for t in ["", " ", "\u0000", "🙂" * 50, "x" * 100000]:
            self.assertFalse(mlscore.score(t, TOY).flagged)

    def test_shipped_model_loads_and_is_pinned(self):
        m = mlscore.load()
        self.assertEqual(m["classes"][0], "ok")
        self.assertTrue(all(isinstance(x, int) for row in list(m["weights"].values())[:200] for x in row))

    def test_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            raw = mlscore.MODEL_PATH.read_bytes()
            (d / "risk_v1.json").write_bytes(raw.replace(b'"version":1', b'"version":2', 1))
            (d / "risk_v1.sha256").write_text(mlscore.MODEL_PATH.with_suffix(".sha256").read_text())
            with self.assertRaises(mlscore.ModelIntegrityError):
                mlscore.load.__wrapped__(d / "risk_v1.json")


class TestEngineIntegration(unittest.TestCase):
    REC = call([OPEN, ("customer", "hi"), ("agent", "Thanks for your time.")])

    def test_advisory_never_changes_status(self):
        flag = mlscore.Scored("bad", 9999, True)
        with mock.patch.object(mlscore, "score", return_value=flag):
            (v,) = audit_batch([self.REC])
        self.assertEqual(v["status"], "PASS")
        self.assertEqual(len(v["advisories"]), 2)       # both agent turns hinted
        self.assertEqual(v["violations"], [])

    def test_broken_model_fails_closed(self):
        with mock.patch.object(mlscore, "score", side_effect=mlscore.ModelIntegrityError("x")):
            (v,) = audit_batch([self.REC])
        self.assertEqual(v["status"], "FAIL")
        self.assertEqual(v["violations"][0]["rule"], "RULE_ERROR")

    def test_advisories_are_deterministic_across_workers(self):
        from voiceaudit.synth import generate
        recs, _ = generate(1500, seed=21)
        self.assertEqual(audit_batch(recs, workers=1), audit_batch(recs, workers=3))

    def test_malformed_has_empty_advisories(self):
        (v,) = audit_batch([{"call_id": "x"}])
        self.assertEqual((v["status"], v["advisories"]), ("MALFORMED", []))


if __name__ == "__main__":
    unittest.main()
