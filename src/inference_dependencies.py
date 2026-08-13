"""Algorithm helpers for the BraTS-Path 5-way gated w05050 (m4ppgf1 + m5conch) submission.

Reproduces build_submission_5way.py --m4_ppgf1 --weights 0.0 0.5 0.5 (U1 standalone dropped), but sources
all embeddings from the raw /input WebDataset images instead of precomputed .npz:

  CONCH (frozen, once)         : image 512-d -> to530 (concat 18 concept cosines) -> 530-d
  per fold g (0..4):
    V2[g],U1[g],U2[g].embed    : LoRA-adapted encoders -> [2560|3072|3072] = 8704-d
    e9234                      : [8704 | CONCH530]
    m4[g] = BlendHeadLoRA(r=8) : softmax(m4(e8704))                       -> member4 fold probs
    m5[g] = BlendHeadLoRA(r=4,+CONCH): softmax(m5(e9234))                 -> member5 fold probs
    WM/IC gate (frozen params) : per member, temp T10 -> PCA/LR readout on e9234 -> Tbin -> reshape
  member ensemble              : average the 5 gated fold-probs
  blend                        : 0.5*m4 + 0.5*m5 -> renormalize -> argmax (native .cls class 0..9)

Encoders (Virchow2, UNI2-h) and CONCH are rebuilt offline from local weights; only the ~2.5 MB LoRA+head
adapter is loaded per fold. The gate params (gate_params_5way.npz) were frozen offline by
freeze_gate_5way.py from the fixed OOF data (deterministic), so inference is APPLY-only.
"""
from __future__ import annotations

import json
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
import webdataset as wds
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))  # so vendored `conch` package imports as top-level

try:
    from .model.virchow2_peft import Virchow2ClassifierPEFT, build_virchow2_transform
    from .model.uni2_peft import UNI2ClassifierPEFT, build_uni2h_transform
    from .model.blend_head import build_combiner
    from .model.conch_loader import load_conch, encode_images, ConceptProjector
except ImportError:  # direct execution with src/ on sys.path
    from model.virchow2_peft import Virchow2ClassifierPEFT, build_virchow2_transform
    from model.uni2_peft import UNI2ClassifierPEFT, build_uni2h_transform
    from model.blend_head import build_combiner
    from model.conch_loader import load_conch, encode_images, ConceptProjector

WM, IC = 8, 2
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "0"))
PROGRESS_EVERY = int(os.environ.get("PROGRESS_EVERY", "50"))


# ---------------------------------------------------------------- inputs / spec

def discover_inputs(input_dir: Path) -> list[Path]:
    tar_paths = sorted(p for p in Path(input_dir).rglob("*") if p.is_file() and p.suffix.lower() == ".tar")
    if not tar_paths:
        raise FileNotFoundError(f"No WebDataset .tar shards found under {input_dir}")
    return tar_paths


def count_samples(shards) -> int:
    total = 0
    for s in shards:
        with tarfile.open(str(s)) as t:
            total += sum(1 for n in t.getnames() if n.lower().endswith(".jpg"))
    return total


def load_blend_spec(path: Path | None = None) -> dict:
    return json.loads(Path(path or (SRC_DIR / "blend_spec.json")).read_text())


def load_gate_params(path: Path | None = None) -> dict:
    """Return gate[member][fold] = dict of frozen params (T10, Tbin, mu, sd, pca_mean, pca_comp, lr_*)."""
    z = np.load(path or (SRC_DIR / "gate_params_5way.npz"), allow_pickle=True)
    members = [str(m) for m in z["members"]]
    gate = {m: [dict() for _ in range(5)] for m in members}
    for m in members:
        for g in range(5):
            for k in ("T10", "Tbin", "mu", "sd", "pca_mean", "pca_comp", "lr_coef", "lr_intercept"):
                gate[m][g][k] = z[f"{m}_f{g}_{k}"]
    return gate


# ---------------------------------------------------------------- encoders

def _build_encoder(arch: str, adapter_rel: str, device):
    cls = Virchow2ClassifierPEFT if arch in ("virchow2", "v2") else UNI2ClassifierPEFT
    m = cls(num_classes=10, img_size=224, lora_r=4, lora_alpha=8, pool="mean").to(device)
    ck = torch.load(SRC_DIR / adapter_rel, map_location=device, weights_only=False)
    missing, unexpected = m.load_state_dict(ck["model_state_dict"], strict=False)
    assert not unexpected, f"unexpected keys loading {adapter_rel}: {unexpected[:5]}"
    bad = [k for k in missing if ("lora_" in k) or k.startswith("classifier.") or k.startswith("attn_pool")]
    assert not bad, f"adapter keys missing after load {adapter_rel}: {bad[:5]}"
    m.eval()
    return m


def _load_combiner(member: dict, g: int, device):
    m = build_combiner(use_conch=member["use_conch"], r=member["lora_r"], device=device)
    sd = torch.load(SRC_DIR / member["combiners"][g], map_location=device, weights_only=False)
    sd = sd["state_dict"] if "state_dict" in sd else sd
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


# ---------------------------------------------------------------- math (verbatim from build_submission_5way / conch_wmic_gated_oof)

def _ts(p, T):
    if abs(float(T) - 1.0) < 1e-12:
        return p
    q = np.power(np.clip(p.astype(np.float64), 1e-12, 1.0), 1.0 / float(T))
    return q / q.sum(1, keepdims=True)


def _bin_temp(pic, T):
    z = np.log(np.clip(pic, 1e-6, 1 - 1e-6) / (1 - np.clip(pic, 1e-6, 1 - 1e-6)))
    return 1.0 / (1.0 + np.exp(-z / float(T)))


def _gate_apply(P, emb9234, gp):
    """Val half of member_gated: temp-scale P, PCA/LR WM/IC readout on emb9234, reshape fired {WM,IC}."""
    q = _ts(P, gp["T10"])
    z = (emb9234.astype(np.float32) - gp["mu"]) / gp["sd"]
    pca2 = (z - gp["pca_mean"]) @ gp["pca_comp"].T
    raw = 1.0 / (1.0 + np.exp(-(pca2 @ gp["lr_coef"] + float(gp["lr_intercept"]))))
    picv = _bin_temp(raw, gp["Tbin"])
    o = np.argsort(-q, 1)
    fired = np.array([set(o[i, :2]) == {WM, IC} for i in range(len(q))])
    mass = q[:, WM] + q[:, IC]
    q = q.copy()
    q[fired, IC] = mass[fired] * picv[fired]
    q[fired, WM] = mass[fired] * (1 - picv[fired])
    return q


def _combiner_fwd(model, X, device, num_classes=10):
    out = np.zeros((len(X), num_classes))
    Xt = torch.from_numpy(np.ascontiguousarray(X.astype(np.float32)))
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out[i:i + 8192] = torch.softmax(model(Xt[i:i + 8192].to(device)), 1).cpu().numpy()
    return out


# ---------------------------------------------------------------- streaming embedders

def _stream(shards, batch_size, num_workers):
    """Yield (list[PIL], list[key]) batches in deterministic shard order (no shuffle)."""
    pipe = wds.WebDataset([str(s) for s in shards], shardshuffle=False).decode("pil").to_tuple("jpg", "__key__")
    loader = DataLoader(pipe, batch_size=None, num_workers=num_workers)
    imgs, keys = [], []
    for img, key in loader:
        imgs.append(img); keys.append(key)
        if len(keys) >= batch_size:
            yield imgs, keys; imgs, keys = [], []
    if keys:
        yield imgs, keys


def _nbatches(total, batch_size):
    return (total + batch_size - 1) // batch_size if total else 0


def _conch_pass(shards, conch_model, conch_prep, projector, device, batch_size, num_workers, total):
    """Stream all patches through CONCH once -> (names, C530[N,530] float16)."""
    names, chunks = [], []
    nb = _nbatches(total, batch_size)
    b = 0
    for b, (imgs, keys) in enumerate(_stream(shards, batch_size, num_workers), 1):
        x = torch.stack([conch_prep(im) for im in imgs]).to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            e = encode_images(conch_model, x).float().cpu().numpy()
        chunks.append(projector.to530(e).astype(np.float16)); names.extend(keys)
        if PROGRESS_EVERY and b % PROGRESS_EVERY == 0:
            print(f"[inference] CONCH pass: batch {b:,}/{nb:,}, patches {len(names):,}/{total:,}", flush=True)
    print(f"[inference] CONCH pass complete: {len(names):,} patches in {b:,} batches", flush=True)
    return names, np.concatenate(chunks, 0)


def _fold_pass(shards, v2, u1, u2, v2_tr, uni2_tr, C530, device, batch_size, num_workers, ref_names, total, tag):
    """Stream once for fold g: build e9234 per batch; return e8704, e9234 as float16 arrays aligned to ref."""
    names, e8704_chunks = [], []
    pos = 0
    nb = _nbatches(total, batch_size)
    b = 0
    e9234 = np.zeros((len(ref_names), 9234), np.float16)
    for b, (imgs, keys) in enumerate(_stream(shards, batch_size, num_workers), 1):
        xv = torch.stack([v2_tr(im) for im in imgs]).to(device, non_blocking=True)
        xu = torch.stack([uni2_tr(im) for im in imgs]).to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            ev = v2.embed(xv).float().cpu().numpy(); e1 = u1.embed(xu).float().cpu().numpy(); e2 = u2.embed(xu).float().cpu().numpy()
        cat = np.concatenate([ev, e1, e2], 1).astype(np.float16)
        n = len(keys)
        e9234[pos:pos + n, :8704] = cat
        e9234[pos:pos + n, 8704:] = C530[pos:pos + n]
        e8704_chunks.append(cat); names.extend(keys); pos += n
        if PROGRESS_EVERY and b % PROGRESS_EVERY == 0:
            print(f"[inference]{tag} batch {b:,}/{nb:,}, patches {len(names):,}/{total:,}", flush=True)
    print(f"[inference]{tag} complete: {len(names):,} patches in {b:,} batches", flush=True)
    assert names == ref_names, f"{tag}: sample order differs from CONCH pass"
    return np.concatenate(e8704_chunks, 0), e9234


# ---------------------------------------------------------------- blend

def predict_blend(shards, spec, device, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """Return (names: list[str], preds: np.ndarray[int])."""
    gate = load_gate_params()
    nc = spec["num_classes"]
    total = count_samples(shards)
    print(f"[inference] {total:,} patches across {len(shards)} shard(s); batch_size={batch_size}, "
          f"device={device.type}. Frozen WM/IC gate loaded for members {list(gate.keys())}.", flush=True)
    v2_tr, uni2_tr = build_virchow2_transform(), build_uni2h_transform()

    # ---- pass 0: CONCH 530 for all patches (frozen, shared across folds) ----
    print(f"[inference] pass 0/6: CONCH ({spec['conch_weights']}) — 1 frozen forward over all patches.", flush=True)
    conch_model, conch_prep = load_conch(SRC_DIR / spec["conch_weights"], device)
    ref_names, C530 = _conch_pass(shards, conch_model, conch_prep, ConceptProjector(SRC_DIR / spec["concept_bank"]),
                                   device, batch_size, num_workers, total)
    del conch_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[inference] CONCH done: {len(ref_names):,} patches", flush=True)

    enc = spec["encoders"]
    m4 = next(m for m in spec["members"] if m["name"] == "m4")
    m5 = next(m for m in spec["members"] if m["name"] == "m5")
    M4_sum = np.zeros((len(ref_names), nc), np.float64)
    M5_sum = np.zeros((len(ref_names), nc), np.float64)

    # ---- passes 1..5: per fold, 3 encoders + both combiners + gate ----
    for g in range(5):
        print(f"[inference] pass {g + 1}/6: fold {g} — loading V2/U1/U2 encoders (+m4/m5 combiners).", flush=True)
        v2 = _build_encoder(enc["V2"]["arch"], enc["V2"]["adapters"][g], device)
        u1 = _build_encoder(enc["U1"]["arch"], enc["U1"]["adapters"][g], device)
        u2 = _build_encoder(enc["U2"]["arch"], enc["U2"]["adapters"][g], device)
        e8704, e9234 = _fold_pass(shards, v2, u1, u2, v2_tr, uni2_tr, C530, device, batch_size, num_workers,
                                  ref_names, total, tag=f" [fold {g}/5 encode]")
        del v2, u1, u2
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cm4 = _load_combiner(m4, g, device); P4 = _combiner_fwd(cm4, e8704, device, nc); del cm4
        cm5 = _load_combiner(m5, g, device); P5 = _combiner_fwd(cm5, e9234, device, nc); del cm5
        M4_sum += _gate_apply(P4, e9234, gate["m4"][g])
        M5_sum += _gate_apply(P5, e9234, gate["m5"][g])
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.empty_cache()
            print(f"[inference] fold {g} done (m4+m5 gated); peak VRAM so far {peak:.1f} GB", flush=True)
        else:
            print(f"[inference] fold {g} done (m4+m5 gated)", flush=True)

    M4e, M5e = M4_sum / 5.0, M5_sum / 5.0
    blend = m4["weight"] * M4e + m5["weight"] * M5e
    blend /= blend.sum(1, keepdims=True)
    return ref_names, blend.argmax(1).astype(int)
