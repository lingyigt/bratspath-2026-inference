"""Vendored BlendHeadLoRA (verbatim from ai_pathology/warm_start_blend_head_conch.py) for the 5-way
gated blend's member4/member5 combiner heads.

The combiner ckpts (combiners/{m4,m5}/fold{g}.pt) carry the frozen base heads W1/b1 as buffers plus the
trained per-member LoRA (A/B) and L2 blend, so the container constructs the module with ZERO placeholder
heads of the correct shapes and load_state_dict(strict=True) restores everything exactly. Only the
V2/U1/U2 (+CONCH) input-block dims and lora rank must match training (m4: r=8 no CONCH; m5: r=4 +CONCH).
"""
import numpy as np
import torch
import torch.nn as nn


class BlendHeadLoRA(nn.Module):
    """Frozen block-diagonal member heads (base) + per-member zero-init LoRA (rank r) + trainable L2
    blend. Linear (no activation) so ep0 == the logit blend (LoRA B=0 -> zero update). Regularized
    alternative to fully fine-tuning L1: only the low-rank per-member updates + L2 are trained; the
    base member heads stay frozen. Optional frozen-embedding blocks: CONCH (conch_head) and/or H-optimus
    (hopt_head), each fused the same way (base head fit on the frozen embedding + per-member LoRA).
    Input x = concat of member embeddings in `members` order (V2|U1|U2|[CONCH]|[HOPT]|[MDNT])."""
    DIMS = {"V2": 2560, "U1": 3072, "U2": 3072, "CONCH": 512 + 18, "HOPT": 3072, "MDNT": 3072}
    OFF = {"V2": 0, "U1": 2560, "U2": 5632, "CONCH": 8704}   # legacy; offsets now computed per-instance below

    def __init__(self, heads, conch_head=None, hopt_head=None, mdnt_head=None, mdnt_mlp=None, wc=0.10, wh=0.10, wm=0.10, r=4, alpha=None):
        super().__init__()
        self.scale = (float(alpha) / r) if alpha is not None else 1.0   # LoRA scaling alpha/r (default 1 = no scaling)
        has_mdnt = (mdnt_head is not None) or (mdnt_mlp is not None)
        self.members = ["V2", "U1", "U2"] + (["CONCH"] if conch_head is not None else []) + (["HOPT"] if hopt_head is not None else []) + (["MDNT"] if has_mdnt else [])
        self.nblk = len(self.members)
        extra = {"CONCH": conch_head, "HOPT": hopt_head, "MDNT": mdnt_head}
        self.mdnt_mlp = mdnt_mlp is not None                            # MDNT block base = frozen 2-layer MLP (else linear)
        self.off = {}; off = 0                                          # dynamic block offsets in the concatenated input
        for m in self.members:
            self.off[m] = off; off += self.DIMS[m]
        indim = off
        W1 = torch.zeros(self.nblk * 10, indim); b1 = torch.zeros(self.nblk * 10)
        for i, m in enumerate(self.members):
            if m == "MDNT" and self.mdnt_mlp:
                continue                                                # MLP supplies the MDNT base; leave W1 slice zero
            W, b = (extra[m] if m in extra else heads[m])
            W1[i * 10:i * 10 + 10, self.off[m]:self.off[m] + self.DIMS[m]] = W
            b1[i * 10:i * 10 + 10] = b
        self.register_buffer("W1", W1); self.register_buffer("b1", b1)   # frozen base heads
        if self.mdnt_mlp:                                               # frozen MLP base for MDNT (std folded into layer 1)
            Win, bin_, Wout, bout = mdnt_mlp
            self.register_buffer("m_Win", torch.as_tensor(Win, dtype=torch.float32))
            self.register_buffer("m_bin", torch.as_tensor(bin_, dtype=torch.float32))
            self.register_buffer("m_Wout", torch.as_tensor(Wout, dtype=torch.float32))
            self.register_buffer("m_bout", torch.as_tensor(bout, dtype=torch.float32))
        self.A = nn.ParameterList([nn.Parameter(torch.randn(r, self.DIMS[m]) * 0.01) for m in self.members])
        self.B = nn.ParameterList([nn.Parameter(torch.zeros(10, r)) for _ in self.members])   # zero -> ep0=blend
        self.l2 = nn.Linear(self.nblk * 10, 10)
        vec = lambda w: np.full(10, float(w), np.float32) if np.isscalar(w) else np.asarray(w, np.float32)
        WB = {"V2": 0.30, "U1": 0.35, "U2": 0.35, "CONCH": vec(wc), "HOPT": vec(wh), "MDNT": vec(wm)}
        with torch.no_grad():
            self.l2.weight.zero_(); self.l2.bias.zero_()
            for i, m in enumerate(self.members):
                for ci in range(10):
                    self.l2.weight[ci, i * 10 + ci] = float(WB[m][ci]) if m in extra else WB[m]

    def forward(self, x):
        base = x @ self.W1.t() + self.b1
        blocks = []
        for i, m in enumerate(self.members):
            xm = x[:, self.off[m]:self.off[m] + self.DIMS[m]]
            if m == "MDNT" and self.mdnt_mlp:                           # nonlinear frozen base for the MDNT block
                base_i = torch.relu(xm @ self.m_Win.t() + self.m_bin) @ self.m_Wout.t() + self.m_bout
            else:
                base_i = base[:, i * 10:i * 10 + 10]
            upd = self.scale * ((xm @ self.A[i].t()) @ self.B[i].t())   # (N,r)@(r,10)=(N,10); 0 at init; scaled by alpha/r
            blocks.append(base_i + upd)
        return self.l2(torch.cat(blocks, 1))


def build_combiner(use_conch: bool, r: int, device):
    """Construct a BlendHeadLoRA with zero placeholder heads; load_state_dict restores the real params."""
    zero = lambda d: (torch.zeros(10, d), torch.zeros(10))
    heads = {"V2": zero(2560), "U1": zero(3072), "U2": zero(3072)}
    conch_head = zero(530) if use_conch else None
    return BlendHeadLoRA(heads, conch_head=conch_head, r=r).to(device)
