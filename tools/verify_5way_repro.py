#!/usr/bin/env python3
"""Reproduction check: run the container blend on a small val sub-shard and compare per-patch predictions
to the stored leaderboard CSV (submission_5way_gated_w05050_m4ppgf1_m5conch.csv). Run in the training env.

  python tools/verify_5way_repro.py --input /path/to/input_small --ref /path/to/stored.csv
"""
import argparse, sys, os
from pathlib import Path
import numpy as np, pandas as pd, torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from src.inference_dependencies import discover_inputs, load_blend_spec, predict_blend


def main(a):
    shards = discover_inputs(Path(a.input))
    spec = load_blend_spec()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names, preds = predict_blend(shards, spec, device, batch_size=a.batch_size)
    got = dict(zip(names, preds))

    ref = pd.read_csv(a.ref)
    refd = dict(zip(ref["SubjectID"].astype(str), ref["Prediction"].astype(int)))
    common = [n for n in names if n in refd]
    assert common, "no overlapping SubjectIDs between container output and reference CSV"
    agree = sum(1 for n in common if got[n] == refd[n])
    print(f"\n=== repro: {agree}/{len(common)} match ({100*agree/len(common):.4f}%) over {len(common)} patches ===")
    mism = [(n, got[n], refd[n]) for n in common if got[n] != refd[n]]
    for n, g, r in mism[:15]:
        print(f"  MISMATCH {n}: container={g} ref={r}")
    if len(mism) > 15:
        print(f"  ... +{len(mism)-15} more")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/home/lzhao@novateur.com/Projects/Medical-AI/bratspath_io/input_small")
    ap.add_argument("--ref", default="/home/lzhao@novateur.com/Projects/Medical-AI/ai_pathology/submission_5way_gated_w05050_m4ppgf1_m5conch.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    main(ap.parse_args())
