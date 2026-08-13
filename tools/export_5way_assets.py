#!/usr/bin/env python3
"""Assemble the 5-way gated w05050 (m4ppgf1 + m5conch) container assets and emit src/blend_spec.json.

Blend = 0.5*m4 + 0.5*m5 (U1 standalone member dropped). Both members are BlendHeadLoRA combiners over
per-fold V2/U1/U2 (+CONCH for m5) embeddings, with the deployed WM/IC gate applied via the pre-frozen
gate_params_5way.npz (see freeze_gate_5way.py).

Exports, per fold g (0..4):
  encoders/{V2,U1,U2}/fold{g}.pt : LoRA+head adapter (~2.5 MB) for .embed(); sources = the exact
                                   aug/pfb ckpts used by extract_insample_foldg_aug.ckpts_for(g).
                                   V2 = non-aug best_mcc (identical source to the container's
                                   dsnatV2_pfbNEW); U1/U2 = the AUG per-fold-best-F1 fine-tunes.
  combiners/{m4,m5}/fold{g}.pt   : the trained BlendHeadLoRA state_dict (carries frozen base heads
                                   W1/b1, so no heads_g reconstruction is needed at inference).
                                   m4 = per-fold-best-F1 (pp,gamma) noconch r=8; m5 = conch_gate10 r=4.

Reproduces submission_5way_gated_w05050_m4ppgf1_m5conch.csv (verified by the downstream repro check).

  python tools/export_5way_assets.py
"""
import os, sys, json, glob, shutil
import torch

REPO = "/home/lzhao@novateur.com/Projects/Medical-AI/ai_pathology"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # container repo root
SRC = os.path.join(HERE, "src")
sys.path.insert(0, REPO); os.chdir(REPO)  # so ckpts_for globs + module imports resolve

from extract_insample_foldg_aug import ckpts_for          # V2/U1/U2 exact per-fold ckpt paths
from build_submission_5way import m4_ckpt_paths            # m4 ppgf1 per-fold-best-F1 ckpts

ENC_DIM = {"V2": 2560, "U1": 3072, "U2": 3072}
ENC_ARCH = {"V2": "virchow2", "U1": "uni2", "U2": "uni2"}


def is_adapter_key(k):
    return ("lora_" in k) or k.startswith("classifier.") or k.startswith("attn_pool") or ("modules_to_save" in k)


def export_adapter(src, dst, encoder):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    small = {k: v for k, v in sd.items() if is_adapter_key(k)}
    assert small, f"no adapter/head keys in {src}"
    out = {"model_state_dict": small,
           "peft_export": dict(encoder=encoder, num_classes=10, lora_r=4, lora_alpha=8, pool="mean",
                               img_size=224, format="adapter_head_only",
                               src=os.path.basename(os.path.realpath(src)))}
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    torch.save(out, dst)
    return len(small), os.path.getsize(dst)


def copy_combiner(src, dst):
    assert os.path.exists(src), f"MISSING combiner ckpt: {src}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return os.path.getsize(dst)


def main():
    m4ck = m4_ckpt_paths(True)  # ppgf1
    total = 0

    # ---- clean stale f1swap layout on this branch ----
    for stale in ("ckpts",):
        p = os.path.join(SRC, stale)
        if os.path.isdir(p):
            print(f"  removing stale dir src/{stale}/"); shutil.rmtree(p)
    old_spec = os.path.join(SRC, "blend_spec.json")

    # ---- encoder adapters (V2 / U1 / U2) per fold ----
    encoders = {}
    for enc in ("V2", "U1", "U2"):
        adapters = []
        for g in range(5):
            src = ckpts_for(g)[enc]
            rel = f"encoders/{enc}/fold{g}.pt"
            n, sz = export_adapter(src, os.path.join(SRC, rel), ENC_ARCH[enc]); total += sz
            adapters.append(rel)
            print(f"  {enc}/fold{g}: {n} tensors, {sz/1e6:.2f} MB  <- {os.path.basename(os.path.realpath(src))}")
        encoders[enc] = {"arch": ENC_ARCH[enc], "dim": ENC_DIM[enc], "adapters": adapters}

    # ---- combiner heads (m4 / m5) per fold ----
    members = []
    for name, r, use_conch, paths in (
        ("m4", 8, False, m4ck),
        ("m5", 4, True, {g: f"{REPO}/ds1000_warmstart_exp/conch_gate10_lora_fold{g}.pt" for g in range(5)}),
    ):
        combiners = []
        for g in range(5):
            rel = f"combiners/{name}/fold{g}.pt"
            sz = copy_combiner(paths[g], os.path.join(SRC, rel)); total += sz
            combiners.append(rel)
            print(f"  {name}/fold{g}: {sz/1e6:.2f} MB  <- {os.path.basename(paths[g])}")
        members.append({"name": name, "weight": 0.5, "lora_r": r, "use_conch": use_conch,
                        "gate": name, "combiners": combiners})

    spec = {
        "blend": "5way_gated_w05050_m4ppgf1_m5conch",
        "num_classes": 10,
        "gate_params": "gate_params_5way.npz",
        "concept_bank": "conch_concept_text_v3.npz",
        "conch_weights": "foundation_model_weights/conch/pytorch_model.bin",
        "conch_dim": 530,
        "encoder_order": ["V2", "U1", "U2"],  # concat order -> 8704; +CONCH(530) -> 9234
        "encoders": encoders,
        "members": members,
    }
    with open(os.path.join(SRC, "blend_spec.json"), "w") as fh:
        json.dump(spec, fh, indent=2)
    print(f"\nWrote {os.path.join(SRC, 'blend_spec.json')}")
    print(f"TOTAL adapter+combiner size: {total/1e6:.1f} MB")


if __name__ == "__main__":
    main()
