"""Speech-to-text check: send WAV clips through the same /infer audio path the iPad uses, report WER.

    python stt.py --audio path/to/dataset   (clips are not included in this repo)
Expects NNNN_*.wav next to synthetic_id_formal_informal.jsonl (id -> reference text).
"""
import argparse
import base64
import json
import re
from pathlib import Path

import requests
from jiwer import wer

CATALOG = json.load(open(Path(__file__).with_name("test_set.json")))["metadata"]["catalog"]


NUMS = "nol satu dua tiga empat lima enam tujuh delapan sembilan sepuluh".split()


def norm(t):
    # Whisper writes "2", references say "dua": compare both as words.
    words = re.sub(r"[^\w\s]", " ", t.lower()).split()
    return [NUMS[int(w)] if w.isdigit() and int(w) <= 10 else w for w in words]


ap = argparse.ArgumentParser()
ap.add_argument("--audio", required=True)
ap.add_argument("--url", default="http://localhost:8001")
args = ap.parse_args()

folder = Path(args.audio)
refs = {r["id"]: r for r in map(json.loads, open(folder / "synthetic_id_formal_informal.jsonl"))}
rows = []
for wav in sorted(folder.glob("*.wav")):
    ref = refs[int(wav.name[:4])]
    body = {"session_id": "stt", "table_number": "A1", "catalog": CATALOG, "cart": [], "history": [],
            "input": {"audio_base64": base64.b64encode(wav.read_bytes()).decode()}}
    hyp = requests.post(f"{args.url}/infer", json=body, timeout=120).json().get("transcript") or ""
    score = wer(" ".join(norm(ref["text"])), " ".join(norm(hyp)) or "-")
    rows.append((ref["style"], score))
    print(f"{wav.name}  WER {score:.2f}\n  ref: {ref['text']}\n  hyp: {hyp}")

for style in ("formal", "informal"):
    s = [w for st, w in rows if st == style]
    print(f"{style}: mean WER {sum(s) / len(s):.2f} over {len(s)} clips")
