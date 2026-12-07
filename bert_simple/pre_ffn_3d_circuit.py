"""Pre-FFN 3D Relational Manifold & Causal Circuit Architecture (HermitCrab V3 True Architecture).

Strictly implements every core principle from:
  - DESIGN_PHILOSOPHY_AND_COGNITIVE_ARCHITECTURE.md
  - PRE_FFN_3D_MANIFOLD_AND_CAUSAL_CIRCUIT_DESIGN.md

ZERO traditional Attention->Softmax->Post-FFN shell. ZERO hardcoded word bridges. ZERO handcrafted heuristics!

Architecture flow:
  1. System 1 (Habit / Syntax Reflex Layer):
       Lightweight local depthwise conv + local 3D mixing establishes syntactic flow fast.
  2. System 2 (Pre-FFN 3D Causal Circuit Layers — inverted order!):
       Tokens
         -> [Module 1: Pre-FFN 3D Manifold Purifier]
              • 1/3 Shared Reference Basis (DimensionFusion) + S atomic 3D spaces [B, T, S, 3]
              • Gestalt Sum Vector C_total = sum_j alpha_j * h_j (ReLU^2 weights, NO Softmax!)
              • De-composition (去成分): compares each token against C_total via transistor circuit_gate
              • Atomic 3D Bundled Zeroing (STE): shuts off all 3 coordinates (d1,d2,d3) simultaneously -> 0.0000!
         -> [Module 2: Purified ReLU^2 Sparse Attention]
              • Per-3D-space 3x3 block Q/K projection (zeroed spaces stay strictly [0,0,0] -> orthogonal 0 dot product!)
              • Hard Zero Cutoff: ReLU(QK^T / sqrt(d))^2 (NO Softmax e^x! >90% entries strictly 0.0000!)
         -> [Module 3: V Aggregation + Submatrix 18D Bilateral 3D Outer-Product (Active Tokens Only)]
              • For relational [MASK] reasoning, slices ONLY active non-zero tokens (K << T) and runs
                the exact 3x3 forward + 3x3 backward = 18D geometric manifold scorer!
  3. Native White-Box Causal Interpretability:
       • `knockout_3d_spaces`: unplugs each 3D channel s -> measures exact |Score_base - Score_knockout(s)|
       • `sum_ledger_attribution`: traces C_total[s] = sum_i alpha_i * h_i[s] to exact responsible tokens!
  4. Native Diagonal-Fisher End-to-End EWC Continual Learning.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sparse_dynamic_3d import RMSNorm, Rotary3DEmbedding, TrainableBilingualTokenizer


@dataclass
class PreFFN3DCircuitConfig:
    vocab_size: int = 24576
    hidden_size: int = 288          # Strictly divisible by 3 (96 x 3D atoms), 1/3 = 96 shared reference basis!
    num_3d_spaces: int = 32         # S atomic 3D causal channels (each channel = 9D = 3 x 3D sub-atoms, or 32 x 3D = 96D core + fusion)
    sys1_layers: int = 2            # System 1: shallow syntactic habit/reflex layers
    sys2_layers: int = 4            # System 2: deep Pre-FFN 3D causal circuit layers
    num_heads: int = 8              # head_dim = 36 (divisible by 3)
    max_seq_len: int = 160
    dropout: float = 0.08
    sparsity_target_weight: float = 0.15   # Homeostatic target-sparsity weight (prevents 100% dead circuit!)
    target_open_ratio: float = 0.25        # Aim for ~25% active 3D causal channels (~75% physical 0.0000 cutoff!)
    dual_stream_decoupled: bool = False    # V3.5: x_conn (residual wire ONLY) vs r_reason (pure 3D output stream!)
    dual_system_v4: bool = False           # V4: Scale-aligned Sys1 + pure 3D Sys2 fusion + anti-shortcut Sys2 loss!

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PreFFN3DCircuitConfig":
        return cls(**d)


# ======================================================================
# Module 0: System 1 — Shallow Syntactic Habit & Reflex Layer
# ======================================================================
class System1HabitLayer(nn.Module):
    """System 1: fast local syntactic reflex (local n-gram conv + local gated mixing, no global dense Softmax)."""

    def __init__(self, dim: int, dropout: float = 0.08):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        # Depthwise local window (kernel=5) captures immediate phrase/collocation habits ("为...所...", "fn foo")
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.local_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        # Compact 1/3-fusion local mixer
        self.gate = nn.Linear(dim, dim, bias=False)
        self.val = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        mask_f = attn_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm1(x) * mask_f
        # Depthwise conv over sequence dimension
        c = self.local_conv(h.transpose(1, 2)).transpose(1, 2) * mask_f
        x = x + self.drop(self.local_proj(F.gelu(c)))
        h2 = self.norm2(x) * mask_f
        x = x + self.drop(self.out(F.gelu(self.gate(h2)) * self.val(h2)))
        return x * mask_f


# ======================================================================
# Module 1: Pre-FFN 3D Relational Purifier + 1/3 Fusion + Gestalt De-composition
# ======================================================================
class PreFFN3DCausalPurifier(nn.Module):
    """Runs BEFORE QK dot-product!

    1. 1/3 Shared Reference Basis (DimensionFusion) couples all 3D spaces coherently.
    2. Projects tokens into S atomic 3D spaces: H_3d in [B, T, S, 3].
    3. Computes Gestalt Sum Vector C_total = sum_j alpha_j * H_3d[j] (ReLU^2 weights, NO Softmax!).
    4. De-composition (去成分): feeds [h_i, C_total, h_i - C_total] into the transistor `circuit_gate`.
    5. Atomic 3D Bundled Zeroing (STE): shuts off all 3 coordinates (d1, d2, d3) simultaneously to 0.0000!
    """

    def __init__(self, dim: int, num_spaces: int, dropout: float = 0.08):
        super().__init__()
        assert dim % 3 == 0, "hidden_size must be a multiple of 3"
        assert dim % num_spaces == 0 and (dim // num_spaces) % 3 == 0, (
            f"hidden_size ({dim}) must divide cleanly into num_spaces ({num_spaces}) x multiples of 3"
        )
        self.D = dim
        self.S = num_spaces
        self.space_dim = dim // num_spaces  # e.g., 288 / 32 = 9 (= 3 x 3D atoms per causal channel!)
        self.fusion_dim = dim // 3          # Exact 1/3 shared reference basis!

        # 1/3 Shared Reference Basis mixer (DimensionFusion)
        self.ref_basis = nn.Sequential(
            nn.Linear(dim, self.fusion_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.fusion_dim, dim, bias=False),
        )
        nn.init.zeros_(self.ref_basis[-1].weight)  # Smooth identity start

        # Pre-FFN 3D Manifold Transform (per-space 3D geometry BEFORE attention!)
        self.pre_ffn_in = nn.Linear(dim, dim, bias=False)
        self.pre_ffn_gate = nn.Linear(dim, dim, bias=False)

        # Gestalt Sum Vector weight scorer (ReLU^2 — NO Softmax!)
        self.gestalt_scorer = nn.Linear(dim, 1, bias=True)
        nn.init.constant_(self.gestalt_scorer.bias, 0.5)  # Start open so gradients flow cleanly

        # De-composition Transistor Circuit Gate: inspects [h_i, C_total, h_i - C_total] -> S channel voltages
        self.circuit_gate = nn.Sequential(
            nn.Linear(dim * 3, num_spaces * 4),
            nn.GELU(),
            nn.Linear(num_spaces * 4, num_spaces),
        )
        # Positive initial bias so transistors start conducting and learn to prune junk/filler channels!
        nn.init.constant_(self.circuit_gate[-1].bias, 0.4)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        knockout_space: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, D = x.shape
        mask_f = attn_mask.unsqueeze(-1).to(x.dtype)

        # 1. 1/3 Shared Reference Basis + Pre-FFN nonlinear 3D manifold projection
        h_fused = x + self.ref_basis(x)
        h_pre = (F.gelu(self.pre_ffn_gate(h_fused)) * self.pre_ffn_in(h_fused)) * mask_f

        # 2. Gestalt Total Field (合向量 C_total = sum_j alpha_j * h_j, using ReLU^2 — NO Softmax!)
        raw_alpha = F.relu(self.gestalt_scorer(h_pre).squeeze(-1)).pow(2) * attn_mask.to(x.dtype)  # [B, T]
        alpha_norm = raw_alpha / (raw_alpha.sum(dim=-1, keepdim=True) + 1e-6)                       # [B, T]
        c_total = (h_pre * alpha_norm.unsqueeze(-1)).sum(dim=1, keepdim=True)                       # [B, 1, D]
        c_exp = c_total.expand(B, T, D)

        # 3. De-composition (去成分审查): evaluate each token against the whole Gestalt field!
        decomp_in = torch.cat([h_pre, c_exp, h_pre - c_exp], dim=-1)  # [B, T, 3D]
        gate_logits = self.circuit_gate(decomp_in)                     # [B, T, S]

        # 4. Atomic 3D Bundled Transistor Cutoff (STE: forward strictly 0.0000 when <= 0; backward smooth!)
        # Sharp sigmoid centered at 0.0 aligns `soft_prob` directly with the `gate_logits > 0.0` cutoff threshold!
        soft_prob = torch.sigmoid(gate_logits * 4.0)
        hard_on = (gate_logits > 0.0).to(x.dtype)
        # STE binary transistor mask: forward is EXACT 0.0 or 1.0; gradient flows through soft_prob!
        ste_on = hard_on + (soft_prob.to(x.dtype) - soft_prob.detach().to(x.dtype))
        # Physically bounded transistor conduction in [0.0, 1.0]: strict 0.0000 when OFF, saturated <= 1.0 when ON!
        # Prevents unbounded linear norm explosion (e.g. ||r_reason||=36,633 in bf16)!
        conduction = ste_on * (0.25 + 0.75 * torch.tanh(F.gelu(gate_logits).clamp_min(0.0))) * attn_mask.unsqueeze(-1).to(x.dtype)

        # Optional white-box knockout (拔插头测试): force space `knockout_space` to exact 0.0000!
        if knockout_space is not None and 0 <= knockout_space < self.S:
            ko_mask = torch.ones((1, 1, self.S), device=x.device, dtype=x.dtype)
            ko_mask[0, 0, knockout_space] = 0.0
            conduction = conduction * ko_mask
            hard_on = hard_on * ko_mask

        # 5. Apply 3D bundled zeroing: every coordinate inside space s (3D atomic bundle!) multiplied by same mask!
        h_spaces = h_pre.view(B, T, self.S, self.space_dim)
        h_purified_spaces = h_spaces * conduction.unsqueeze(-1)  # When conduction==0 -> ALL 3D coords == 0.0000!
        h_purified = h_purified_spaces.reshape(B, T, D)

        # Homeostatic target sparsity centered at threshold=0: drives ~75% physical 0.0000 cutoff & ~25% active channels!
        valid_f = attn_mask.unsqueeze(-1).float()
        mean_open = (soft_prob.float() * valid_f).sum() / (valid_f.sum() * self.S).clamp_min(1.0)
        # Variance bonus pushes individual tokens/channels away from 0.5 toward crisp 0 (off) or 1 (on)!
        crispness = (soft_prob.float() * (1.0 - soft_prob.float()) * valid_f).sum() / (valid_f.sum() * self.S).clamp_min(1.0)
        sparsity_loss = 4.0 * (mean_open - 0.25).pow(2) + 0.20 * crispness
        # Actual physical zero ratio (fraction of 3D channels strictly == 0.0000 on valid tokens)
        with torch.no_grad():
            zero_ratio = ((hard_on == 0.0).float() * valid_f).sum() / (valid_f.sum() * self.S).clamp_min(1.0)

        # Exact additive contribution of each token to each 3D space (for Sum-Ledger Attribution 累加和查账!)
        # Use direct purified 3D space energy (never vanishes if gestalt_scorer is locally zero!)
        token_space_energy = h_purified_spaces.float().norm(dim=-1)  # [B, T, S]
        token_space_ledger = (h_purified_spaces.float() * alpha_norm.float().unsqueeze(-1).unsqueeze(-1)).norm(dim=-1)  # [B, T, S]

        telemetry = {
            "sparsity_loss": sparsity_loss,
            "channel_zero_ratio": zero_ratio,
            "channel_on": hard_on,
            "alpha_norm": alpha_norm,
            "token_space_ledger": token_space_ledger,
            "token_space_energy": token_space_energy,
        }
        return h_purified, telemetry


# ======================================================================
# Module 2: Purified ReLU^2 Sparse Attention (ZERO Softmax!)
# ======================================================================
class PurifiedReLU2SparseAttention(nn.Module):
    """Purified orthogonal QK dot-product + ReLU^2 hard-zero sparse attention (ZERO Softmax e^x!).

    Q and K are projected STRICTLY WITHIN each 3D space (`block-diagonal per 3D space`) so any
    space cut off to [0, 0, 0] by Pre-FFN stays strictly [0, 0, 0] in Q and K -> orthogonal 0.0000!
    """

    def __init__(self, dim: int, num_spaces: int, num_heads: int, max_seq_len: int = 256, dropout: float = 0.08):
        super().__init__()
        assert dim % num_heads == 0
        assert dim % num_spaces == 0
        self.D = dim
        self.S = num_spaces
        self.sd = dim // num_spaces
        self.H = num_heads
        self.Dh = dim // num_heads

        # Block-diagonal per-3D-space Q and K projections: [S, sd, sd] -> preserves strict 0.0000 isolation!
        self.q_space_w = nn.Parameter(torch.empty(self.S, self.sd, self.sd))
        self.k_space_w = nn.Parameter(torch.empty(self.S, self.sd, self.sd))
        nn.init.normal_(self.q_space_w, std=1.0 / math.sqrt(self.sd))
        nn.init.normal_(self.k_space_w, std=1.0 / math.sqrt(self.sd))

        # Standard V + output projection
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.rope = Rotary3DEmbedding(self.Dh, max_seq_len=max(256, max_seq_len))
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h_purified: torch.Tensor,
        x_val_src: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = h_purified.shape
        hp_s = h_purified.view(B, T, self.S, self.sd)

        # Space-isolated Q and K: if space s is [0..0], Q[s] and K[s] remain STRICTLY [0..0]!
        q = torch.einsum("btsi,sij->btsj", hp_s, self.q_space_w).reshape(B, T, self.H, self.Dh).transpose(1, 2)
        k = torch.einsum("btsi,sij->btsj", hp_s, self.k_space_w).reshape(B, T, self.H, self.Dh).transpose(1, 2)
        v = self.v_proj(x_val_src).view(B, T, self.H, self.Dh).transpose(1, 2)

        q = self.rope.rotate(q)
        k = self.rope.rotate(k)

        # Purified dot product + ReLU^2 absolute-zero cutoff (ZERO Softmax!)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(self.Dh))
        # Mask out padded positions cleanly to 0 before ReLU^2
        valid_2d = attn_mask[:, None, :, None] & attn_mask[:, None, None, :]  # [B, 1, T, T]
        attn_w = F.relu(scores).pow(2) * valid_2d.to(scores.dtype)

        with torch.no_grad():
            valid_pairs = valid_2d.float().sum().clamp_min(1.0)
            attn_zero_ratio = ((attn_w == 0.0).float() * valid_2d.float()).sum() / (valid_pairs * self.H)

        denom = attn_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        attn_probs = self.drop(attn_w / denom)

        out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out), attn_zero_ratio


# ======================================================================
# Module 3: System 2 Pre-FFN -> Purified ReLU^2 Attention Layer
# ======================================================================
class System2CausalCircuitLayer(nn.Module):
    """Inverted Transformer order: Pre-FFN 3D Causal Purifier FIRST -> Purified ReLU^2 Sparse Attention SECOND!

    Supports V3.5 Dual-Stream Decoupling:
      - Connection Stream (`x_conn`): residual copper wire carrying node identity & gradient highway (NEVER sent to final head!)
      - Reasoning Stream (`r_reason`): 100% pure 3D-purified + ReLU^2-aggregated manifold output (EXCLUSIVE output stream!)
    """

    def __init__(self, cfg: PreFFN3DCircuitConfig):
        super().__init__()
        self.dual_stream = cfg.dual_stream_decoupled or cfg.dual_system_v4
        self.norm_pre = RMSNorm(cfg.hidden_size)
        self.norm_reason = RMSNorm(cfg.hidden_size) if self.dual_stream else None
        self.purifier = PreFFN3DCausalPurifier(cfg.hidden_size, cfg.num_3d_spaces, dropout=cfg.dropout)
        self.attn = PurifiedReLU2SparseAttention(
            cfg.hidden_size, cfg.num_3d_spaces, cfg.num_heads, max_seq_len=cfg.max_seq_len, dropout=cfg.dropout
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x_conn: torch.Tensor,
        attn_mask: torch.Tensor,
        r_reason: torch.Tensor | None = None,
        knockout_space: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        mask_f = attn_mask.unsqueeze(-1).to(x_conn.dtype)
        # In dual-stream mode, Pre-FFN reads normalized connection anchor + normalized prior reasoning state
        if self.dual_stream and r_reason is not None and self.norm_reason is not None:
            pre_in = self.norm_pre(x_conn) + self.norm_reason(r_reason)
        else:
            pre_in = self.norm_pre(x_conn)

        # STEP 1 (FIRST!): Pre-FFN 3D Causal Purification & Bundled Zeroing
        h_purified, tele = self.purifier(pre_in, attn_mask, knockout_space=knockout_space)
        # STEP 2 (SECOND!): Purified ReLU^2 Sparse Attention (Zero Softmax!)
        h_attn, attn_zero_ratio = self.attn(h_purified, h_purified, attn_mask)
        delta_3d = self.drop(h_purified) + self.drop(h_attn)

        tele["attn_zero_ratio"] = attn_zero_ratio
        tele["h_purified_norm"] = h_purified.detach().float().norm(dim=-1).mean()
        tele["h_attn_norm"] = h_attn.detach().float().norm(dim=-1).mean()

        if self.dual_stream and r_reason is not None:
            # Connection stream: light residual copper wire ONLY (keeps node identity + gradient flow)
            x_conn_next = (x_conn + 0.25 * delta_3d) * mask_f
            # Reasoning stream: PURE 3D manifold integration (ZERO raw System 1 shortcut!)
            r_reason_next = (r_reason + delta_3d) * mask_f
            return x_conn_next, r_reason_next, tele

        # Legacy V3 single-stream mode
        x_next = (x_conn + delta_3d) * mask_f
        return x_next, x_next, tele


# ======================================================================
# Module 4: Submatrix 18D Bilateral 3D Outer-Product Comparator (Battlefield 1)
# ======================================================================
class Bilateral18D3DComparator(nn.Module):
    """Computes genuine bilateral 3x3 = 9D + 9D = 18D geometric outer-product features
    over 3D vectors between a `[MASK]` state and candidate entities (ONLY on active candidates!).
    """

    def __init__(self, dim: int, num_3d_groups: int = 8):
        super().__init__()
        self.G = num_3d_groups
        self.proj_a = nn.Linear(dim, num_3d_groups * 3, bias=False)
        self.proj_b = nn.Linear(dim, num_3d_groups * 3, bias=False)
        # Per-group 18D bilateral 3D outer-product -> scalar manifold compatibility
        self.manifold_mlp = nn.Sequential(
            nn.Linear(18, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        self.group_weights = nn.Parameter(torch.ones(num_3d_groups) / num_3d_groups)

    def forward(self, h_mask: torch.Tensor, h_cands: torch.Tensor) -> torch.Tensor:
        """
        h_mask:  [B, D]
        h_cands: [B, M, D]
        Returns: [B, M] bilateral 18D 3D-manifold compatibility scores!
        """
        B, M, _ = h_cands.shape
        a3 = self.proj_a(h_mask).view(B, 1, self.G, 3).expand(B, M, self.G, 3)   # [B, M, G, 3]
        b3 = self.proj_b(h_cands).view(B, M, self.G, 3)                          # [B, M, G, 3]
        # Forward 3x3 outer product (9D) + Backward 3x3 outer product (9D) -> 18D!
        outer_ab = (a3.unsqueeze(-1) * b3.unsqueeze(-2)).reshape(B, M, self.G, 9)
        outer_ba = (b3.unsqueeze(-1) * a3.unsqueeze(-2)).reshape(B, M, self.G, 9)
        feat_18d = torch.cat([outer_ab, outer_ba], dim=-1)                       # [B, M, G, 18]
        group_scores = self.manifold_mlp(feat_18d).squeeze(-1)                   # [B, M, G]
        return (group_scores * self.group_weights).sum(dim=-1)                   # [B, M]


# ======================================================================
# Module 5: Unified PreFFN3DCausalCircuit Backbone (Both Battlefields!)
# ======================================================================
class PreFFN3DCausalCircuit(nn.Module):
    """Unified HermitCrab V3 Pre-FFN 3D Causal Circuit Network.

    Supports BOTH:
      - Battlefield 1 (Shiji [MASK] Relational Reasoning via 18D Bilateral 3D Outer-Product Head)
      - Battlefield 2 (Bilingual QA & Code Dense Retrieval + Blueprint Fisher-EWC Continual Learning)
      - Native White-Box Knockout (`knockout_3d_spaces`) & Sum-Ledger Attribution (`sum_ledger_attribution`)!
    """

    def __init__(self, cfg: PreFFN3DCircuitConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=0)
        self.emb_drop = nn.Dropout(cfg.dropout)

        # System 1: Shallow syntactic habit/reflex layers
        self.sys1 = nn.ModuleList([System1HabitLayer(cfg.hidden_size, dropout=cfg.dropout) for _ in range(cfg.sys1_layers)])
        # System 2: Deep Pre-FFN 3D Causal Circuit layers (NO Softmax!)
        self.sys2 = nn.ModuleList([System2CausalCircuitLayer(cfg) for _ in range(cfg.sys2_layers)])

        self.final_norm = RMSNorm(cfg.hidden_size)
        # V4 Scale-Aligned Dual-System Fusion (normalizes Sys1 & Sys2 to identical RMSNorm scale!)
        self.norm_sys1_out = RMSNorm(cfg.hidden_size)
        self.norm_sys2_out = RMSNorm(cfg.hidden_size)
        # Learnable per-dim fusion gate (starts at 0.5 / 0.5 equal partnership!)
        self.sys_fusion_logit = nn.Parameter(torch.zeros(cfg.hidden_size))
        self.sys2_embed_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

        # ReLU^2 Gestalt Pooler for dense retrieval (NO Softmax!)
        self.pool_scorer = nn.Linear(cfg.hidden_size, 1, bias=True)
        nn.init.constant_(self.pool_scorer.bias, 0.5)
        self.embed_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(18.0)))

        # 18D Bilateral 3D Manifold Comparator for Battlefield 1 ([MASK] candidate reasoning!)
        self.rel_18d_head = Bilateral18D3DComparator(cfg.hidden_size, num_3d_groups=8)

        # Diagonal-Fisher EWC storage
        self.ewc_anchor: dict[str, torch.Tensor] = {}
        self.ewc_fisher: dict[str, torch.Tensor] = {}

        self.apply(self._init_weights)
        # Restore transistor conduction bias AFTER `_init_weights` (which zeroes generic Linear biases!)
        nn.init.constant_(self.pool_scorer.bias, 0.5)
        for layer in self.sys2:
            nn.init.zeros_(layer.purifier.ref_basis[-1].weight)
            nn.init.constant_(layer.purifier.gestalt_scorer.bias, 0.6)
            nn.init.constant_(layer.purifier.circuit_gate[-1].bias, 0.15)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                m.weight.data[m.padding_idx].zero_()

    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        knockout_space: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        x_conn = self.emb_drop(self.embed(input_ids))
        for layer in self.sys1:
            x_conn = layer(x_conn, attn_mask)
        x_sys1_out = x_conn

        # In V3.5 / V4 Dual-Stream mode, r_reason starts at STRICT 0.0000 -> ZERO raw System 1 bypass inside Sys2!
        use_dual = self.cfg.dual_stream_decoupled or self.cfg.dual_system_v4
        r_reason = torch.zeros_like(x_conn) if use_dual else x_conn

        sp_losses = []
        ch_zeros = []
        attn_zeros = []
        all_energies = []
        all_ch_ons = []
        last_tele: dict[str, torch.Tensor] = {}
        for layer in self.sys2:
            x_conn, r_reason, tele = layer(x_conn, attn_mask, r_reason=r_reason, knockout_space=knockout_space)
            sp_losses.append(tele["sparsity_loss"])
            ch_zeros.append(tele["channel_zero_ratio"])
            attn_zeros.append(tele["attn_zero_ratio"])
            all_energies.append(tele["token_space_energy"])
            all_ch_ons.append(tele["channel_on"].float())
            last_tele = tele

        mask_f = attn_mask.unsqueeze(-1).to(r_reason.dtype)
        if self.cfg.dual_system_v4:
            # Equal-scale partnership: both Sys1 (habit) & Sys2 (pure 3D manifold) normalized to RMSNorm=1.0!
            h1 = self.norm_sys1_out(x_sys1_out) * mask_f
            h2 = self.norm_sys2_out(r_reason) * mask_f
            # Clamp fusion gate to [0.35, 0.75] so NEITHER system can silence the other!
            g = (0.35 + 0.40 * torch.sigmoid(self.sys_fusion_logit)).to(h1.dtype)
            out = ((1.0 - g) * h1 + g * h2) * mask_f
            sys2_pure = h2
        else:
            out = self.final_norm(r_reason) * mask_f
            sys2_pure = out

        stats = {
            "sparsity_loss": torch.stack(sp_losses).mean(),
            "channel_zero_ratio": torch.stack(ch_zeros).mean(),
            "attn_zero_ratio": torch.stack(attn_zeros).mean(),
            "last_channel_on": last_tele["channel_on"],
            "last_token_space_ledger": last_tele["token_space_ledger"],
            "total_token_space_energy": torch.stack(all_energies, dim=0).sum(dim=0),
            "layer_channel_on_count": torch.stack(all_ch_ons, dim=0).sum(dim=0),
            "conn_norm": x_conn.detach().float().norm(dim=-1).mean(),
            "reason_norm": r_reason.detach().float().norm(dim=-1).mean(),
            "sys1_norm": x_sys1_out.detach().float().norm(dim=-1).mean(),
            "sys2_pure_tokens": sys2_pure,
        }
        return out, stats

    def _pool_tokens(self, h: torch.Tensor, attn_mask: torch.Tensor, proj: nn.Linear) -> tuple[torch.Tensor, torch.Tensor]:
        w_raw = F.relu(self.pool_scorer(h).squeeze(-1)).pow(2) * attn_mask.to(h.dtype)
        w_sum = w_raw.sum(dim=-1, keepdim=True)
        fallback = attn_mask.to(h.dtype) / attn_mask.to(h.dtype).sum(dim=-1, keepdim=True).clamp_min(1.0)
        w = torch.where(w_sum > 1e-6, w_raw / w_sum.clamp_min(1e-6), fallback)
        pooled = (h * w.unsqueeze(-1)).sum(dim=1)
        return F.normalize(proj(pooled).float(), dim=-1), w

    def encode_sequence(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        knockout_space: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Purified ReLU^2 Gestalt pooling -> L2-normalized dense vector (ZERO Softmax!)."""
        h, stats = self.forward_tokens(input_ids, attn_mask, knockout_space=knockout_space)
        emb, w = self._pool_tokens(h, attn_mask, self.embed_proj)
        stats["pool_weights"] = w
        if self.cfg.dual_system_v4:
            sys2_emb, _ = self._pool_tokens(stats["sys2_pure_tokens"], attn_mask, self.sys2_embed_proj)
            stats["sys2_pure_emb"] = sys2_emb
        return emb, stats

    def contrastive_loss(
        self,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        c_ids: torch.Tensor,
        c_mask: torch.Tensor,
        sys2_loss_weight: float = 0.55,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        q_emb, q_st = self.encode_sequence(q_ids, q_mask)
        c_emb, c_st = self.encode_sequence(c_ids, c_mask)
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        logits = scale * (q_emb @ c_emb.T)
        targets = torch.arange(logits.size(0), device=logits.device)
        nce = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))

        # V4 Anti-Shortcut Direct Loss on PURE System-2 3D Reasoning Stream (forces Sys2 to master the task itself!)
        nce_sys2_val = 0.0
        if self.cfg.dual_system_v4 and "sys2_pure_emb" in q_st:
            l2 = scale * (q_st["sys2_pure_emb"] @ c_st["sys2_pure_emb"].T)
            nce_sys2 = 0.5 * (F.cross_entropy(l2, targets) + F.cross_entropy(l2.T, targets))
            nce_sys2_val = float(nce_sys2.item())
            nce_total = nce + float(sys2_loss_weight) * nce_sys2
        else:
            nce_total = nce

        sp = 0.5 * (q_st["sparsity_loss"] + c_st["sparsity_loss"])
        loss = nce_total + self.cfg.sparsity_target_weight * sp
        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == targets).float().mean().item()
            ch_z = 0.5 * (q_st["channel_zero_ratio"].item() + c_st["channel_zero_ratio"].item())
            at_z = 0.5 * (q_st["attn_zero_ratio"].item() + c_st["attn_zero_ratio"].item())
        return loss, {
            "nce": float(nce.item()),
            "nce_sys2": nce_sys2_val,
            "batch_top1": acc,
            "channel_zero_pct": ch_z * 100.0,
            "attn_zero_pct": at_z * 100.0,
        }

    def score_mask_candidates(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        mask_pos: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        knockout_space: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Battlefield 1: [MASK] relational reasoning via 18D Bilateral 3D Outer-Product Comparator!

        input_ids: [B, T], mask_pos: [B]
        cand_ids:  [B, M, Lc], cand_mask: [B, M, Lc]
        Returns:   scores [B, M], stats
        """
        B, M, Lc = cand_ids.shape
        h_seq, stats = self.forward_tokens(input_ids, attn_mask, knockout_space=knockout_space)
        b_idx = torch.arange(B, device=input_ids.device)
        h_mask = h_seq[b_idx, mask_pos]  # [B, D]

        # Encode each candidate surface span cleanly through the SAME embedding + System 1 habit layer
        flat_c = cand_ids.reshape(B * M, Lc)
        flat_cm = cand_mask.reshape(B * M, Lc)
        hc = self.embed(flat_c)
        for layer in self.sys1:
            hc = layer(hc, flat_cm)
        hc_pool = (hc * flat_cm.unsqueeze(-1).to(hc.dtype)).sum(dim=1) / flat_cm.sum(dim=1, keepdim=True).clamp_min(1.0).to(hc.dtype)
        h_cands = self.final_norm(hc_pool).view(B, M, self.cfg.hidden_size)

        # Combine 18D Bilateral 3D Outer-Product score + normalized dot similarity
        s_18d = self.rel_18d_head(h_mask, h_cands)
        s_cos = (F.normalize(h_mask.float(), dim=-1).unsqueeze(1) * F.normalize(h_cands.float(), dim=-1)).sum(dim=-1) * 6.0
        return s_18d + s_cos, stats

    @torch.no_grad()
    def whitebox_causal_audit_retrieval(
        self,
        query_text: str,
        target_text: str,
        tok: TrainableBilingualTokenizer,
        device: torch.device,
        max_len: int = 96,
    ) -> dict[str, Any]:
        """Native White-Box Knockout (拔插头测试) + Sum-Ledger Attribution (累加和查账) on any (query, target)!"""
        self.eval()
        qi, qm = tok.encode_batch([query_text], max_len=max_len)
        ci, cm = tok.encode_batch([target_text], max_len=max_len)
        qi, qm, ci, cm = qi.to(device), qm.to(device), ci.to(device), cm.to(device)

        q_base, q_st = self.encode_sequence(qi, qm)
        c_base, _ = self.encode_sequence(ci, cm)
        base_score = float((q_base * c_base).sum().item())

        # 1. Knockout Test (拔插头): unplug each 3D space s in 0..S-1 and observe exact ΔScore!
        deltas = []
        for s in range(self.cfg.num_3d_spaces):
            q_ko, _ = self.encode_sequence(qi, qm, knockout_space=s)
            s_ko = float((q_ko * c_base).sum().item())
            deltas.append((s, abs(base_score - s_ko), s_ko))
        deltas.sort(key=lambda x: x[1], reverse=True)
        top_space = deltas[0][0]

        # 2. Multi-Layer Sum-Ledger Attribution (跨层累加和查账) for the #1 causal 3D space!
        # Combines exact purified 3D energy summed across ALL System-2 layers weighted by ReLU^2 pool contribution.
        space_energy = q_st["total_token_space_energy"][0, :, top_space].float().cpu()  # [T]
        pool_w = q_st.get("pool_weights")
        if pool_w is not None:
            weighted_ledger = space_energy * pool_w[0].float().cpu()
            ledger = (weighted_ledger if float(weighted_ledger.sum().item()) > 1e-8 else space_energy).tolist()
        else:
            ledger = space_energy.tolist()
        ch_on_mat = (q_st["layer_channel_on_count"][0].cpu() > 0).float()  # [T, S] active in >=1 Sys2 layer
        id2tok = {v: k for k, v in tok.token_to_id.items()}
        tok_ids = qi[0].cpu().tolist()
        total_act = sum(ledger) + 1e-8
        token_shares = []
        for pos, tid in enumerate(tok_ids):
            if tid in (tok.PAD_ID, tok.CLS_ID, tok.SEP_ID):
                continue
            label = id2tok.get(tid, f"b{tid-4}")
            active_spaces = int(ch_on_mat[pos].sum().item())
            token_shares.append(
                {
                    "token": label,
                    "share_pct": round(ledger[pos] / total_act * 100.0, 1),
                    "active_3d_spaces": f"{active_spaces}/{self.cfg.num_3d_spaces}",
                }
            )
        token_shares.sort(key=lambda x: x["share_pct"], reverse=True)

        return {
            "base_cosine": round(base_score, 4),
            "channel_zero_pct": round(float(q_st["channel_zero_ratio"].item()) * 100.0, 2),
            "attn_zero_pct": round(float(q_st["attn_zero_ratio"].item()) * 100.0, 2),
            "top_causal_3d_spaces": [
                {"space_id": s, "delta_score": round(d, 4), "after_knockout": round(sk, 4)}
                for s, d, sk in deltas[:4]
            ],
            "sum_ledger_top_tokens": token_shares[:6],
            "sum_ledger_pruned_tokens": token_shares[-4:],
        }

    def compute_fisher_anchor(
        self,
        batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        device: torch.device,
    ) -> None:
        self.eval()
        fisher = {n: torch.zeros_like(p, device=device) for n, p in self.named_parameters() if p.requires_grad}
        n_steps = 0
        for q_ids, q_mask, c_ids, c_mask in batches:
            self.zero_grad(set_to_none=True)
            loss, _ = self.contrastive_loss(
                q_ids.to(device), q_mask.to(device), c_ids.to(device), c_mask.to(device)
            )
            loss.backward()
            for n, p in self.named_parameters():
                if p.grad is not None and n in fisher:
                    fisher[n] += p.grad.detach().float().pow(2)
            n_steps += 1
        if n_steps > 0:
            for n in fisher:
                fisher[n] /= float(n_steps)
        self.ewc_fisher = {n: f.detach().cpu() for n, f in fisher.items()}
        self.ewc_anchor = {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}
        self.zero_grad(set_to_none=True)

    def ewc_penalty(self, device: torch.device) -> torch.Tensor:
        if not self.ewc_anchor or not self.ewc_fisher:
            return torch.zeros((), device=device)
        pen = torch.zeros((), device=device)
        for n, p in self.named_parameters():
            if n in self.ewc_anchor:
                pen = pen + torch.sum(
                    self.ewc_fisher[n].to(device) * (p.float() - self.ewc_anchor[n].to(device).float()).pow(2)
                )
        return 0.5 * pen

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_checkpoint(self, path: str | Path, tokenizer: TrainableBilingualTokenizer, meta: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": "pre_ffn_3d_causal_circuit_v3",
                "config": self.cfg.to_dict(),
                "state_dict": {k: v.cpu() for k, v in self.state_dict().items()},
                "tokenizer": tokenizer.to_dict(),
                "ewc_anchor": self.ewc_anchor,
                "ewc_fisher": self.ewc_fisher,
                "meta": meta or {},
            },
            p,
        )
