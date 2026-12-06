"""Shared helpers for the numbered pipeline scripts (not a step itself).

Every step is a percent-format script: run it top-to-bottom (`python pipeline/02_explore_cfpb_complaints.py`)
or cell-by-cell in VS Code / Jupyter ("# %%" marks a cell, "# %% [markdown]" cells are prose).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA, DOCS, IMG = ROOT / "data", ROOT / "docs", ROOT / "docs" / "img"
import os
CFPB_ZIP = Path(os.environ.get("CFPB_ZIP", DATA / "cfpb" / "complaints.csv.zip"))      # legacy: official CSV (no narratives any more)
CFPB_PARQUET_DIR = DATA / "cfpb_hf"          # narrative-bearing Parquet mirror of the CFPB public data
CFPB_JSONL = DATA / "cfpb" / "narratives.jsonl"
SGD_ZIP = DATA / "sgd" / "sgd.zip"
ML = DATA / "ml"
MODEL_OUT = ROOT / "src" / "voiceaudit" / "model" / "risk_v1.json"
SEED = 20260101

# Issue -> label. "ok" is the control group: complaints about paperwork, not collector conduct.
ISSUE_LABEL = {
    "Took or threatened to take negative or legal action": "legal_threat",
    "Taking/threatening an illegal action": "legal_threat",
    "Threatened to contact someone or share information improperly": "third_party",
    "Improper contact or sharing of info": "third_party",
    "False statements or representation": "misrep",
    "Communication tactics": "harass",
    "Written notification about debt": "ok",
}

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")
_QUOTE = re.compile(r"[\"“]([^\"”]{12,240})[\"”]")


def seed_all() -> None:
    random.seed(SEED)


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SENT.split(text) if 8 <= len(s) <= 400]


def quoted(text: str) -> list[str]:
    """Spoken-word fragments inside quotation marks: the closest thing to collector speech in a complaint."""
    return [m.group(1).strip() for m in _QUOTE.finditer(text)]


def bucket(s: str, mod: int = 10) -> int:
    """Deterministic split key: depends only on the text, never on row order or process state."""
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % mod


def split_of(s: str) -> str:
    b = bucket(s)
    return "train" if b < 7 else "dev" if b < 8 else "test"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(p: Path, rows) -> int:
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n")
            n += 1
    return n


def cfpb_rows(zip_path: Path = CFPB_ZIP):
    """Stream the official CFPB bulk CSV straight out of the zip (no full extraction)."""
    csv.field_size_limit(10 ** 8)
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as raw:
            yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))


def cfpb_parquet_rows(directory: Path = CFPB_PARQUET_DIR):
    """Yield dict rows (columns we need) from the Parquet shards, in sorted shard order => deterministic."""
    import pyarrow.parquet as pq
    cols = ["product", "issue", "consumer_complaint_narrative", "complaint_id", "date_received"]
    for f in sorted(directory.glob("complaints-*.parquet")):
        t = pq.read_table(f, columns=cols)
        d = t.to_pydict()
        for i in range(t.num_rows):
            yield {c: d[c][i] for c in cols}


def sgd_agent(split: str) -> list[str]:
    return (DATA / "sgd" / f"agent_{split}.txt").read_text(encoding="utf-8").split("\n")


PALETTE = ["#6C5CE7", "#00B894", "#FDCB6E", "#E17055", "#0984E3", "#E84393", "#636E72"]


def svg_bars(path: Path, title: str, labels: list[str], values: list[float], *, fmt="{:,.0f}", colors=None) -> None:
    """Dependency-free horizontal bar chart (SVG) so charts are reproducible and render on GitHub."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, row, left, top = 760, 34, 270, 52
    h = top + row * len(labels) + 16
    mx = max(values, default=0) or 1
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="Segoe UI,Arial,sans-serif">',
           f'<rect width="{w}" height="{h}" rx="12" fill="#0F1222"/>',
           f'<text x="20" y="32" fill="#FFFFFF" font-size="17" font-weight="700">{title}</text>']
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = top + i * row
        bw = (w - left - 90) * v / mx
        c = (colors or PALETTE)[i % len(colors or PALETTE)]
        out.append(f'<text x="{left - 10}" y="{y + 20}" fill="#DADDF5" font-size="13" text-anchor="end">{lab[:38]}</text>')
        out.append(f'<rect x="{left}" y="{y + 4}" width="{max(bw, 2):.1f}" height="22" rx="5" fill="{c}"/>')
        out.append(f'<text x="{left + bw + 8:.1f}" y="{y + 20}" fill="#FFFFFF" font-size="12">{fmt.format(v)}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out), encoding="utf-8")
