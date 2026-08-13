"""Offline CONCH (CoCa ViT-B/16, 448px) image tower + concept projection for member5.

Loaded from the LOCAL checkpoint (foundation_model_weights/conch/pytorch_model.bin) via the vendored
conch package's create_model_from_pretrained(checkpoint_path=...); verified byte-identical to the hub
build (max|Δembed| = 0.0). No Hugging Face Hub access at runtime.

to530 reproduces build_submission_5way.to530: L2-normalize the 512-d image embed, then concat the
cosine scores against the 18 L2-normalized concept prototypes (conch_concept_text_v3.npz) -> 530-d.
"""
import numpy as np
import torch
import torch.nn.functional as F

from conch.open_clip_custom import create_model_from_pretrained

MODEL_CFG = "conch_ViT-B-16"


def load_conch(weights_path, device):
    model, preprocess = create_model_from_pretrained(MODEL_CFG, checkpoint_path=str(weights_path), device=device)
    model.eval()
    return model, preprocess


@torch.no_grad()
def encode_images(model, x, normalize=True):
    """L2-normalized (n, 512) image embeddings in the contrastive space (proj_contrast)."""
    e = model.encode_image(x, proj_contrast=True, normalize=False)
    return F.normalize(e, dim=-1) if normalize else e


class ConceptProjector:
    def __init__(self, bank_path):
        p = np.load(bank_path, allow_pickle=True)["proto"].astype(np.float32)
        self.proto = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)   # (18, 512)

    def to530(self, e512: np.ndarray) -> np.ndarray:
        e = e512.astype(np.float32); e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        return np.concatenate([e, e @ self.proto.T], 1)                       # (n, 530)
