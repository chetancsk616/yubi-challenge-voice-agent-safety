"""Fetch CFPB debt-collection complaint narratives (public-domain US gov data) into data/cfpb/narratives.jsonl.
Usage: python tools/fetch_cfpb.py [per_issue=1500]. Network only; the output folder is git-ignored."""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
ISSUES = ["Took or threatened to take negative or legal action", "False statements or representation",
          "Communication tactics", "Threatened to contact someone or share information improperly",
          "Improper contact or sharing of info", "Taking/threatening an illegal action",
          "Written notification about debt"]            # last one = control (not conduct-related)
FIELDS = ["complaint_what_happened", "issue", "sub_issue", "date_received"]


def page(issue, frm, size):
    q = [("size", size), ("frm", frm), ("no_aggs", "true"), ("product", "Debt collection"), ("has_narrative", "true"),
         ("issue", issue), ("sort", "created_date_desc")]
    req = urllib.request.Request(BASE + "?" + urllib.parse.urlencode(q))
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["hits"]["hits"]


def main():
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    out = Path(__file__).resolve().parents[1] / "data" / "cfpb"
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    with open(out / "narratives.jsonl", "w", encoding="utf-8") as f:
        for issue in ISSUES:
            got = 0
            while got < per:
                hits = page(issue, got, min(500, per - got))
                if not hits:
                    break
                for h in hits:
                    s = h["_source"]
                    cid = h["_id"]
                    if cid in seen or not s.get("complaint_what_happened"):
                        continue
                    seen.add(cid)
                    f.write(json.dumps({k: s.get(k) for k in FIELDS}) + "\n")
                got += len(hits)
                time.sleep(0.5)
            print(issue, got, flush=True)


main()
