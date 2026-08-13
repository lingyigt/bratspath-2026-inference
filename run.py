#!/usr/bin/env python3
"""Challenge entrypoint for the BraTS-Path 5-way gated w05050 (m4ppgf1 + m5conch) submission.

Stable CLI contract: --input /input --output /output (the challenge runner calls the image with the
baked-in CMD and no extra args). Batch size is a RUNTIME knob for the evaluator: it defaults to the
BATCH_SIZE env var (so `docker run -e BATCH_SIZE=32 ...` lowers it if the GPU OOMs, WITHOUT changing the
fixed CMD), and can still be overridden by --batch_size. Batch size does not change predictions
(per-patch softmax); it only trades speed vs VRAM.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from src.inference import run_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BraTS-Path challenge inference.")
    parser.add_argument("--input", required=True, help="Input directory inside the container (/input).")
    parser.add_argument("--output", required=True, help="Output directory inside the container (/output).")
    # Default reads the BATCH_SIZE env var so the evaluator can tune VRAM via `docker run -e BATCH_SIZE=..`
    # even though the fixed CMD passes no --batch_size. Lower it (e.g. 32) if the A6000 OOMs.
    parser.add_argument("--batch_size", type=int, default=int(os.environ.get("BATCH_SIZE", "64")),
                        help="Per-forward batch size (default: env BATCH_SIZE or 64). Does not change results.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)

    print("[run] Starting BraTS-Path 5-way gated inference.", flush=True)
    print(f"[run] Input directory : {input_dir}", flush=True)
    print(f"[run] Output directory: {output_dir}", flush=True)
    print(f"[run] Batch size      : {args.batch_size} (override with -e BATCH_SIZE= or --batch_size)", flush=True)
    if torch.cuda.is_available():
        print(f"[run] CUDA device     : {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB)", flush=True)
    else:
        print("[run] CUDA device     : NONE (running on CPU — this will be very slow)", flush=True)

    if not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] Output directory is ready: {output_dir}", flush=True)

    run_inference(input_dir=input_dir, output_dir=output_dir, batch_size=args.batch_size)
    print("[run] Finished challenge inference.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
