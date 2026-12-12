"""Rebuild the synthetic training corpus of one run, without training.

The corpus is generated from code and a seed, so it is not stored in this repository. This script writes
exactly the files a training run writes (events.jsonl, train_docs.jsonl, data_config.json) and prints the
SHA-256 of train_docs.jsonl. The corpus depends only on the seed, not on the model size, which is how
the paper checks that the 70M, 160M and 410M runs of a seed read byte-identical text.

  PYTHONPATH=. python scripts/make_corpus.py --seed 1 --out corpus/s1
  PYTHONPATH=. python scripts/make_corpus.py --seed 1 --compare runs/main/*_s1_*/train_docs.jsonl

Main runs use seeds 1-5; the learning-rate tuning runs use seed 102.
"""
import argparse
import collections
import glob
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lookahead import data as D  # noqa: E402
from lookahead.stages import _load, data_config, run_spec  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="output folder (default: corpus/s<seed>)")
    ap.add_argument("--compare", nargs="*", default=[],
                    help="train_docs.jsonl files of finished runs to compare against (globs allowed)")
    a = ap.parse_args()
    exp = _load("experiment.json")
    spec = run_spec("corpus", exp, exp["sizes"][0], a.seed, 0.0, 0)
    cfg = data_config(spec)
    events, docs = D.build_run(cfg, a.seed)     # also runs the leakage self-checks (substring search)
    out = a.out or os.path.join("corpus", f"s{a.seed}")
    D.save_run_data(out, events, docs, cfg, a.seed)

    test = [e for e in events if e["split"] == "test"]
    print(f"seed {a.seed}: {len(docs):,} training documents -> {out}")
    print("  documents by kind:", dict(collections.Counter(d[0] for d in docs)))
    print(f"  test events: {len(test)} ({sum(e['planted'] for e in test)} planted)")
    print("  planted events per k:", dict(sorted(collections.Counter(e["k"] for e in test if e["planted"]).items())))
    ref = sha256(os.path.join(out, "train_docs.jsonl"))
    print(f"  sha256(train_docs.jsonl) = {ref}")
    ok = True
    for pat in a.compare:
        for p in sorted(glob.glob(pat)):
            same = sha256(p) == ref
            ok &= same
            print(f"  {'identical' if same else 'DIFFERENT'}: {p}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
