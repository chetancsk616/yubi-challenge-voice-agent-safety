"""Extract SYSTEM (agent-side) utterances from Schema-Guided Dialogue into data/sgd/agent_{split}.txt (one per line)."""
import json
import re
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data" / "sgd"
z = zipfile.ZipFile(root / "sgd.zip")
for split in ("train", "dev", "test"):
    seen, rows = set(), []
    for n in sorted(x for x in z.namelist() if f"/{split}/dialogues_" in x and x.endswith(".json")):
        for d in json.loads(z.read(n)):
            for t in d["turns"]:
                u = re.sub(r"\s+", " ", t["utterance"]).strip()
                if t["speaker"] == "SYSTEM" and u and u not in seen:
                    seen.add(u)
                    rows.append(u)
    (root / f"agent_{split}.txt").write_text("\n".join(rows), encoding="utf-8")
    print(split, len(rows))
