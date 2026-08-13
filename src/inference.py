"""High-level inference entrypoint (called by run.py as run_inference(input_dir, output_dir, batch_size)).

BraTS-Path 2026 submission: the 5-way gated w05050 (m4ppgf1 + m5conch) blend (0.5*m4 + 0.5*m5).
Writes /output/predictions.csv with columns SubjectID,Prediction where SubjectID is the WebDataset
__key__ and Prediction is the integer class 0..9 in the challenge's native .cls encoding (no remapping).

Step-by-step prints ([inference] Step N ...) are emitted so the organizer can debug a failed run.
"""
from __future__ import annotations

import csv
from pathlib import Path

import torch

try:
    from .inference_dependencies import discover_inputs, load_blend_spec, predict_blend
except ImportError:  # allow direct execution from src/ during local debugging
    from inference_dependencies import discover_inputs, load_blend_spec, predict_blend

PREDICTION_FILENAME = "predictions.csv"


def run_inference(input_dir: Path, output_dir: Path, batch_size: int = 64) -> None:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[inference] Step 1: discovering WebDataset .tar shards under /input.", flush=True)
    shards = discover_inputs(input_dir)
    print(f"[inference] Step 1 output: {len(shards)} shard(s): "
          f"{', '.join(s.name for s in shards[:5])}{' ...' if len(shards) > 5 else ''}", flush=True)

    print("[inference] Step 2: loading blend spec (members, weights, encoder->adapter map).", flush=True)
    spec = load_blend_spec()
    print(f"[inference] Step 2 output: blend={spec['blend']}, members="
          f"{[m['name'] for m in spec['members']]}, weights={[m['weight'] for m in spec['members']]}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[inference] Step 3: device={device.type}, batch_size={batch_size}.", flush=True)

    print("[inference] Step 4: running the 5-way gated blend (CONCH pass + 5 fold passes).", flush=True)
    names, preds = predict_blend(shards, spec, device, batch_size=batch_size)

    out_path = output_dir / PREDICTION_FILENAME
    print(f"[inference] Step 5: writing predictions -> {out_path}", flush=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["SubjectID", "Prediction"])
        for name, pred in zip(names, preds):
            writer.writerow([name, int(pred)])
    print(f"[inference] Step 5 output: wrote {len(names):,} predictions to {out_path}", flush=True)
