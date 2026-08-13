from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.data import create_transform
from peft import LoraConfig, get_peft_model

# --- OFFLINE (container) build -------------------------------------------------
# Training used timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, ...),
# which downloads from the HF Hub. The submission container must run offline, so we
# rebuild the SAME architecture (timm arch "vit_huge_patch14_224" + Virchow2's hub
# model_args) with pretrained=False and load the local weights. Verified byte-
# identical to the hub build (max|Δlogit|=0.0) under the pinned timm==1.0.15.
#
# Weight file: src/foundation_model_weights/model.safetensors  (== paige-ai/Virchow2).
_FMW = Path(__file__).resolve().parents[1] / "foundation_model_weights"
_V2_WEIGHTS = _FMW / "model.safetensors"


def _build_virchow2_backbone():
    m = timm.create_model(
        "vit_huge_patch14_224", pretrained=False,
        img_size=224, init_values=1e-5, num_classes=0, reg_tokens=4,
        mlp_ratio=5.3375, global_pool="", dynamic_img_size=True,
        mlp_layer=timm.layers.SwiGLUPacked, act_layer=nn.SiLU,
    )
    if not _V2_WEIGHTS.exists():
        raise FileNotFoundError(
            f"Virchow2 weights not found at {_V2_WEIGHTS}. Place paige-ai/Virchow2's "
            f"model.safetensors under src/foundation_model_weights/ (offline, no HF Hub).")
    from safetensors.torch import load_file
    missing, unexpected = m.load_state_dict(load_file(str(_V2_WEIGHTS)), strict=False)
    assert not unexpected, f"unexpected keys loading Virchow2 weights: {unexpected[:5]}"
    return m


def build_virchow2_transform():
    """Virchow2 inference transform — the exact config timm==1.0.15's
    resolve_data_config yields for hf-hub:paige-ai/Virchow2 (bicubic, crop_pct 0.875,
    ImageNet mean/std), hardcoded so no HF Hub metadata lookup is needed offline."""
    return create_transform(
        input_size=(3, 224, 224), interpolation="bicubic", crop_pct=0.875,
        crop_mode="center", mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
        is_training=False)


class GatedAttentionPool(nn.Module):
    """Gated attention MIL pooling (Ilse et al., 2018).

    For each token h_k:  a_k = tanh(V h_k) ⊙ sigmoid(U h_k);  w = softmax_k(p·a_k);
    output z = Σ_k w_k h_k. Learns to up-weight informative tokens (e.g. a focal
    microvascular structure) instead of diluting them by mean-pooling.

    last_attn stashes the most recent forward's (B, K) weights for overlay viz.
    It is a plain attribute (NOT a buffer), so it is never saved to state_dict.
    Read it per-batch, immediately after forward. Not safe under nn.DataParallel.
    """

    def __init__(self, dim, hidden=256):
        super().__init__()
        self.V = nn.Linear(dim, hidden)
        self.U = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)
        self.last_attn = None

    def forward(self, tokens):                      # tokens: (B, K, D)
        a = torch.tanh(self.V(tokens)) * torch.sigmoid(self.U(tokens))   # (B, K, hidden)
        w = F.softmax(self.w(a).squeeze(-1), dim=1)                       # (B, K)
        self.last_attn = w.detach()
        return torch.bmm(w.unsqueeze(1), tokens).squeeze(1)              # (B, D)


# LoRA target-module regexes by preset. "qkv" = the original (attn input proj only);
# "qkv_proj_mlp" also adapts the attention output proj and the SwiGLU MLP (fc1/fc2) --
# more adapter capacity where most of the representation work happens.
LORA_TARGET_PRESETS = {
    "qkv": r"blocks\.\d+\.attn\.qkv",
    "qkv_proj_mlp": r"blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(fc1|fc2))",
}


class Virchow2ClassifierPEFT(nn.Module):
    def __init__(self, num_classes=9, lora_r=4, lora_alpha=8, freeze_backbone=True, img_size=224,
                 pool="mean", attn_dim=256, lora_dropout=0.0, dropout=0.0, lora_targets="qkv"):
        super().__init__()
        self.pool = pool

        # 1. backbone (offline: rebuilt arch + local weights, == the hf-hub build)
        self.backbone = _build_virchow2_backbone()
        
        # 2. classifier head
        with torch.no_grad():
            dummy = torch.randn(1, 3, img_size, img_size)
            out = self.backbone(dummy)
            cls_dim = out[:, 0].shape[1]
            patch_dim = out[:, 5:].shape[2]
            self.embedding_dim = cls_dim + patch_dim
        # Dropout before the classifier (regularizes the head). p=0.0 -> identity, so this
        # is backward-compatible with checkpoints trained before dropout was added.
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.embedding_dim, num_classes)

        # optional gated-attention pooling over patch tokens (replaces mean-pool).
        # Separate module (not part of backbone), so its params train under the PEFT freeze.
        self.attn_pool = GatedAttentionPool(patch_dim, hidden=attn_dim) if pool == "gated_attn" else None

        # 3. LoRA Config -- lora_dropout regularizes the trainable adapter path (0.0 = none).
        if lora_targets not in LORA_TARGET_PRESETS:
            raise ValueError(f"lora_targets must be one of {list(LORA_TARGET_PRESETS)}, got {lora_targets!r}")
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=LORA_TARGET_PRESETS[lora_targets],  # see LORA_TARGET_PRESETS
            modules_to_save=["classifier"],  # keep the head (classifier) without LoRA training
        )

        # 4. PEFT model wrapping
        self.backbone = get_peft_model(self.backbone, lora_config)

        # 5. backbone freeze: train only LoRA and classifier
        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if ("lora_" in name) or ("classifier" in name):
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            for name, param in self.classifier.named_parameters():
                param.requires_grad = True

        return self.backbone.print_trainable_parameters()
        
    def embed(self, x):
        """Return the pre-classifier embedding cat[CLS, pooled patch tokens] (B, D).

        Exposed so callers (e.g. an adversarial patient head) can read the same
        feature the classifier sits on, from one backbone pass. No dropout here --
        dropout is applied in forward(), just before the classifier.
        """
        x = self.backbone(x)
        class_token = x[:, 0]
        patch_tokens = x[:, 5:]  # skip 1 CLS token (index 0) and 4 register tokens (indices 1-4)
        if self.pool == "gated_attn":
            pooled = self.attn_pool(patch_tokens)       # (B, D) attention-weighted sum
        else:
            pooled = patch_tokens.mean(dim=1)           # (B, D) original mean-pool
        return torch.cat([class_token, pooled], dim=1)

    def forward(self, x):
        return self.classifier(self.head_dropout(self.embed(x)))