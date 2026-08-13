from pathlib import Path

import torch
import torch.nn as nn
import timm
from timm.data import create_transform
from peft import LoraConfig, get_peft_model

from .virchow2_peft import GatedAttentionPool


# UNI2-h (MahmoodLab) architecture kwargs — an INDEPENDENT encoder lineage from
# Virchow2 (different pretraining/architecture). Must match the values used at
# embedding-extraction time (see extract_uni2h_ds2000.py) so the fine-tuned head
# sits on the same feature definition.
UNI2H_KW = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
                mlp_layer=timm.layers.SwiGLUPacked, act_layer=nn.SiLU,
                reg_tokens=8, dynamic_img_size=True)

# --- OFFLINE (container) build -------------------------------------------------
# Training used timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, ...).
# The container rebuilds the SAME arch ("vit_giant_patch14_224" + UNI2H_KW) with
# pretrained=False and loads local weights. Verified byte-identical to the hub build
# (max|Δfeat|=0.0) under the pinned timm==1.0.15.
#
# Weight file: src/foundation_model_weights/pytorch_model.bin  (== MahmoodLab/UNI2-h).
_FMW = Path(__file__).resolve().parents[1] / "foundation_model_weights"
_UNI2_WEIGHTS = _FMW / "pytorch_model.bin"


def _build_uni2h_backbone():
    m = timm.create_model("vit_giant_patch14_224", pretrained=False, **UNI2H_KW)
    if not _UNI2_WEIGHTS.exists():
        raise FileNotFoundError(
            f"UNI2-h weights not found at {_UNI2_WEIGHTS}. Place MahmoodLab/UNI2-h's "
            f"pytorch_model.bin under src/foundation_model_weights/ (offline, no HF Hub).")
    missing, unexpected = m.load_state_dict(
        torch.load(str(_UNI2_WEIGHTS), map_location="cpu"), strict=False)
    assert not unexpected, f"unexpected keys loading UNI2-h weights: {unexpected[:5]}"
    return m


def build_uni2h_transform():
    """UNI2-h inference transform — the exact config timm==1.0.15's resolve_data_config
    yields for hf-hub:MahmoodLab/UNI2-h (bilinear, crop_pct 1.0, ImageNet mean/std),
    hardcoded so no HF Hub metadata lookup is needed offline."""
    return create_transform(
        input_size=(3, 224, 224), interpolation="bilinear", crop_pct=1.0,
        crop_mode="center", mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
        is_training=False)


class UNI2ClassifierPEFT(nn.Module):
    """LoRA-fine-tuned UNI2-h classifier — same recipe as Virchow2ClassifierPEFT
    (LoRA on every block's attn.qkv, frozen backbone, trainable head), but on the
    UNI2-h encoder.

    The classification head sits on the FULL embedding: cat[CLS, pooled patch
    tokens] = 1536 + 1536 = 3072-d (Virchow2-style). UNI2-h has 9 prefix tokens
    (1 CLS + 8 register), so patch tokens start at index `num_prefix_tokens`.
    """

    def __init__(self, num_classes=9, lora_r=4, lora_alpha=8, freeze_backbone=True, img_size=224,
                 pool="mean", attn_dim=256, lora_dropout=0.0, dropout=0.0, lora_targets="qkv"):
        super().__init__()
        self.pool = pool

        # 1. backbone (offline: rebuilt arch + local weights, == the hf-hub build)
        self.backbone = _build_uni2h_backbone()
        # UNI2-h: 1 CLS + 8 register tokens = 9 prefix tokens before the patch tokens.
        self.num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 9)

        # 2. classifier head — full dim = cat[CLS, mean(patch tokens)] = 3072
        with torch.no_grad():
            dummy = torch.randn(1, 3, img_size, img_size)
            feats = self.backbone.forward_features(dummy)        # (1, tokens, 1536)
            cls_dim = feats[:, 0].shape[1]
            patch_dim = feats[:, self.num_prefix_tokens:].shape[2]
            self.embedding_dim = cls_dim + patch_dim             # 1536 + 1536 = 3072
        # Dropout before the classifier (regularizes the head). p=0.0 -> identity.
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.embedding_dim, num_classes)

        # optional gated-attention pooling over patch tokens (replaces mean-pool).
        self.attn_pool = GatedAttentionPool(patch_dim, hidden=attn_dim) if pool == "gated_attn" else None

        # 3. LoRA Config -- lora_dropout regularizes the trainable adapter path (0.0 = none).
        # Same timm-ViT module names as Virchow2: attn.qkv/attn.proj + SwiGLU mlp.fc1/fc2.
        _LORA_TARGETS = {
            "qkv": r"blocks\.\d+\.attn\.qkv",
            "qkv_proj_mlp": r"blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(fc1|fc2))",
        }
        if lora_targets not in _LORA_TARGETS:
            raise ValueError(f"lora_targets must be one of {list(_LORA_TARGETS)}, got {lora_targets!r}")
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=_LORA_TARGETS[lora_targets],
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

        self.backbone.print_trainable_parameters()

    def embed(self, x):
        """Return the pre-classifier embedding cat[CLS, pooled patch tokens] (B, 3072).

        Exposed so callers (e.g. an adversarial patient head) can read the same
        feature the classifier sits on, from one backbone pass. No dropout here --
        dropout is applied in forward(), just before the classifier.
        """
        feats = self.backbone.forward_features(x)        # (B, tokens, 1536)
        class_token = feats[:, 0]
        patch_tokens = feats[:, self.num_prefix_tokens:]  # skip 1 CLS + 8 register tokens
        if self.pool == "gated_attn":
            pooled = self.attn_pool(patch_tokens)        # (B, D) attention-weighted sum
        else:
            pooled = patch_tokens.mean(dim=1)            # (B, D) mean-pool
        return torch.cat([class_token, pooled], dim=1)

    def forward(self, x):
        return self.classifier(self.head_dropout(self.embed(x)))
