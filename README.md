# BraTS-Path 2026 — 5-way gated (w05050, m4ppgf1 + m5conch) submission container

Docker container for the BraTS-Path 2026 submission, packaging the **gated 5-way blend**
`0.5·m4 + 0.5·m5`. It follows the challenge's fixed container interface:

- Input WebDataset `.tar` shards mounted read-only at `/input`.
- Predictions written to `/output/predictions.csv` (columns `SubjectID,Prediction`; `SubjectID` = the
  WebDataset `__key__`, `Prediction` = integer class `0..9` in the challenge's native `.cls` encoding).
- Runs through the fixed `CMD`; GPU required (`--gpus all`); fully **offline** (no Hugging Face Hub at runtime).

```text
CMD ["python", "run.py", "--input", "/input", "--output", "/output"]
```

## The algorithm

Blend of two members, each a `BlendHeadLoRA` combiner over frozen per-fold encoder embeddings, decoded
under the deployed WM/IC per-fold gate, then soft-averaged across 5 folds and blended 0.5 / 0.5:

- **m4** (weight 0.5): combiner (LoRA r=8) over `[V2 2560 | U1 3072 | U2 3072] = 8704`-d.
- **m5** (weight 0.5): combiner (LoRA r=4) over `[V2 | U1 | U2 | CONCH 530] = 9234`-d.

Encoders (all LoRA-fine-tuned, rebuilt offline from local weights; only the ~2.5 MB adapter is per-fold):

- **V2** — Virchow2 (dsnat per-fold-best).
- **U1** — UNI2-h, ds1000 aug per-fold-best-F1.
- **U2** — UNI2-h, dsnat aug per-fold-best-F1 (shares the UNI2 base weights with U1; differs only by LoRA).
- **CONCH** — frozen CoCa ViT-B/16 image tower (448 px) → 512-d, projected to 530-d against 18 frozen
  concept-text prototypes. Not fine-tuned; one shared forward pass over all patches.

Per fold `g`, each member's probabilities are temperature-scaled and reshaped by the **frozen WM/IC gate**
(`src/gate_params_5way.npz`): a PCA-2 + logistic readout (over the full 9234-d embedding) that reassigns
WM↔IC mass on patches whose calibrated top-2 is `{WM, IC}`. The gate was fit offline on fixed OOF data
(deterministic) and is **apply-only** at inference — no OOF data ships in the image.

Inference streams the shards once for CONCH, then once per fold for V2/U1/U2 (6 passes total). Peak GPU
memory ≈ 10 GB at `BATCH_SIZE=64`.

## Runtime knobs

The challenge `CMD` passes only `--input`/`--output`. Tune the run without changing the interface:

- **`--batch_size N`** (argparse, default `64`) — appended to the run command if desired.
- **`BATCH_SIZE` env** (declared in the `Dockerfile`, default `64`) — `docker run -e BATCH_SIZE=32 ...`.
  **Lower it if the GPU OOMs**: less VRAM, slightly slower, **does not change predictions** (per-patch softmax).
- `NUM_WORKERS` (default 0), `PROGRESS_EVERY` (default 50) are exposed the same way.

## File map

- `Dockerfile` / `.dockerignore` — image recipe (base `pytorch/pytorch:2.2.0-cuda12.1-cudnn8`) + build-context excludes.
- `requirements.txt` — inference deps (timm, peft, webdataset, safetensors, scikit-learn, transformers/tokenizers/ftfy/regex/einops for the vendored CONCH tower).
- `run.py` — challenge entrypoint (`--input`/`--output`/`--batch_size`).
- `src/inference.py` — high-level flow: discover shards → load spec → `predict_blend` → write `predictions.csv`.
- `src/inference_dependencies.py` — the blend: streaming, encoder/combiner loading, frozen-gate apply, 0.5/0.5 blend.
- `src/blend_spec.json` — members, weights, encoder→adapter map, gate/concept/CONCH pointers.
- `src/gate_params_5way.npz` — frozen per-fold/per-member WM/IC gate params.
- `src/conch_concept_text_v3.npz` — 18 frozen CONCH concept-text prototypes.
- `src/model/{virchow2_peft,uni2_peft}.py` — offline encoder classes (`.embed()`).
- `src/model/blend_head.py` — `BlendHeadLoRA` combiner + `build_combiner()`.
- `src/model/conch_loader.py` — offline CONCH loader + `ConceptProjector.to530`.
- `src/conch/` — vendored CONCH `open_clip_custom` package (offline; imported as top-level `conch`).
- `src/encoders/{V2,U1,U2}/fold{0-4}.pt` — 15 LoRA+head encoder adapters.
- `src/combiners/{m4,m5}/fold{0-4}.pt` — 10 trained combiner heads.
- `src/foundation_model_weights/` — base encoder weights (Virchow2 `model.safetensors`, UNI2-h `pytorch_model.bin`, CONCH `conch/pytorch_model.bin`). **Gitignored** (large); re-copy from the HF cache (see that folder's `README.md`).
- `scripts/0{1,2,3}_*.sh` — build image + save tar / run image / convert tar → Apptainer SIF.
- `tools/export_5way_assets.py` — assembles the adapters + combiners + `blend_spec.json`.
- `tools/verify_5way_repro.py` — reproduction check vs the stored leaderboard CSV.

## Build and run

Run from the repo root. Omit `sudo` if your Docker doesn't require it.

### 1. Build image and save the Docker tar (the submission artifact)

```bash
IMAGE_NAME=bratspath_5way IMAGE_TAG=latest ./scripts/01_build_image.sh
# -> docker_archives/bratspath_5way_latest.tar
```

### 2. Run the Docker image on input data

```bash
INPUT_DIR=/path/to/challenge_input OUTPUT_DIR=/path/to/challenge_output \
  IMAGE_NAME=bratspath_5way IMAGE_TAG=latest ./scripts/02_run_docker_image.sh
# INPUT_DIR -> /input (ro), OUTPUT_DIR -> /output; --gpus all; SHM_SIZE default 16g.
# lower VRAM: add  -e BATCH_SIZE=32  (or set it in the script's docker run).
```

### 3. Validate with an Apptainer SIF (first runtime-validation target on clusters)

```bash
IMAGE_NAME=bratspath_5way IMAGE_TAG=latest FORCE=1 ./scripts/03_convert_tar_to_sif.sh
# docker_archives/bratspath_5way_latest.tar -> sif/bratspath_5way_latest.sif

apptainer exec --nv --cleanenv --pwd /workspace \
  --bind /path/to/challenge_input:/input:ro \
  --bind /path/to/challenge_output:/output \
  sif/bratspath_5way_latest.sif \
  python run.py --input /input --output /output
```

## Submission notes

- **Submission artifact = the Docker `.tar`** (`docker_archives/bratspath_5way_latest.tar`), produced by
  `scripts/01_build_image.sh`. The Apptainer SIF is a validation target, not the submitted file.
- The image runs fully offline; all encoder weights are baked in.
- Validated: in-env reproduction 100% (128/128); full official-val in-container (image reconstructed
  purely from the tar) 99.71% (114,160/114,496) vs the stored `submission_5way_gated_w05050_m4ppgf1_m5conch.csv`
  (the small delta is bf16 / torch-version borderline, net-neutral).
