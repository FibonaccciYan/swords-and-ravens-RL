from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.distributions import Categorical

_ORDER_ACTION_DIM = 15
_MASK_LOGIT_FILL = -1e9


def normalize_adjacency(adjacency: Any, num_regions: int) -> torch.Tensor:
    """
    Convert an [R, R] adjacency matrix into a symmetrically normalized
    adjacency matrix with self-loops: D^{-1/2} (A + I) D^{-1/2}.
    """
    adj = torch.as_tensor(adjacency, dtype=torch.float32)
    if adj.shape != (num_regions, num_regions):
        raise ValueError(
            f"Expected adjacency shape ({num_regions}, {num_regions}), got {tuple(adj.shape)}"
        )
    a_hat = adj.clamp(min=0.0).clone()
    a_hat.fill_diagonal_(1.0)
    deg = a_hat.sum(dim=-1).clamp(min=1.0)
    deg_inv_sqrt = deg.pow(-0.5)
    return deg_inv_sqrt.unsqueeze(-1) * a_hat * deg_inv_sqrt.unsqueeze(-2)


def _init_linear(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def hl_gauss_targets(
    targets: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """
    Convert scalar targets in [-1, 1] (shape [...]) into truncated-Gaussian soft histogram
    probabilities over K bins (shape [..., K]) per Farebrother et al. (ICML 2024, HL-Gauss).
    """
    clamped = targets.float().clamp(-1.0, 1.0).unsqueeze(-1)  # [..., 1]
    edges = bin_edges.to(device=targets.device, dtype=torch.float32)  # [K + 1]
    inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * max(float(sigma), 1e-6))
    cdf = 0.5 * (1.0 + torch.erf((edges - clamped) * inv_sqrt2_sigma))  # [..., K + 1]
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
    denom = (cdf[..., -1:] - cdf[..., :1]).clamp(min=1e-8)
    probs = probs / denom
    return probs


class GraphTransformerBlock(nn.Module):
    """
    Interleaved residual GNN message-passing over map regions followed by
    Pre-LN Multi-Head Self-Attention and FFN over [GlobalToken, RegionTokens].
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        hidden_dim = ffn_dim if ffn_dim is not None else 4 * d_model

        # Residual GraphSAGE-style message passing over region nodes
        self.gnn_norm = nn.LayerNorm(d_model)
        self.gnn_self = nn.Linear(d_model, d_model)
        self.gnn_neigh = nn.Linear(d_model, d_model)
        self.gnn_act = nn.GELU()
        self.gnn_proj = nn.Linear(d_model, d_model)

        # Global + Region Multi-Head Self-Attention (PyTorch 1.12 & 2.x compatible)
        self.attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=0.0,
            batch_first=True,
        )

        # Feed-forward network
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

        _init_linear(self.gnn_self, gain=1.0)
        _init_linear(self.gnn_neigh, gain=1.0)
        _init_linear(self.gnn_proj, gain=1.0 / math.sqrt(2.0))
        _init_linear(self.ffn[0], gain=math.sqrt(2.0))
        _init_linear(self.ffn[2], gain=1.0 / math.sqrt(2.0))

    def forward(self, tokens: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: [B, 1 + R, d_model] where index 0 is the global token.
            adj_norm: [R, R] normalized adjacency matrix with self-loops.
        Returns:
            Updated tokens of shape [B, 1 + R, d_model].
        """
        global_tok = tokens[:, :1, :]
        region_x = tokens[:, 1:, :]

        r_norm = self.gnn_norm(region_x)
        agg = torch.matmul(adj_norm, r_norm)
        msg = self.gnn_act(self.gnn_neigh(agg) + self.gnn_self(r_norm))
        region_x = region_x + self.gnn_proj(msg)

        tokens = torch.cat([global_tok, region_x], dim=1)

        x_norm = self.attn_norm(tokens)
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm, need_weights=False)
        tokens = tokens + attn_out

        tokens = tokens + self.ffn(self.ffn_norm(tokens))
        return tokens


class AgotGraphPolicyValueNet(nn.Module):
    """
    Graph-Transformer Actor-Critic network for A Game of Thrones (2nd Ed).

    Action space layout [0 .. action_dim - 1]:
      - [0 .. 14]           : Order / phase discrete actions (15)
      - [15 .. 15 + R - 1]  : Spatial region selection actions (R), computed directly
                              from each region node embedding for spatial equivariance
      - [15 + R .. A - 1]   : Remaining global discrete tail actions (cards, bids, etc.)
    """

    def __init__(
        self,
        num_regions: int,
        region_feat_dim: int,
        global_feat_dim: int,
        action_dim: int,
        player_count: int = 3,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        adjacency: Optional[Any] = None,
        enable_aux_heads: bool = False,
        enable_intent_head: bool = False,
        value_num_bins: int = 1,
    ) -> None:
        super().__init__()
        if num_regions < 1:
            raise ValueError(f"num_regions must be >= 1, got {num_regions}")
        if player_count < 2:
            raise ValueError(f"player_count must be >= 2, got {player_count}")
        if action_dim < _ORDER_ACTION_DIM + num_regions:
            raise ValueError(
                f"action_dim ({action_dim}) must be >= {_ORDER_ACTION_DIM + num_regions} "
                f"({ _ORDER_ACTION_DIM } orders + {num_regions} regions)"
            )

        self.num_regions = int(num_regions)
        self.region_feat_dim = int(region_feat_dim)
        self.global_feat_dim = int(global_feat_dim)
        self.action_dim = int(action_dim)
        self.player_count = int(player_count)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.enable_aux_heads = bool(enable_aux_heads)
        self.enable_intent_head = bool(enable_intent_head)
        self.value_num_bins = max(1, int(value_num_bins))
        if self.value_num_bins == 2:
            raise ValueError("value_num_bins must be 1 (scalar) or >= 3 (distributional)")

        self.order_action_dim = _ORDER_ACTION_DIM
        self.tail_action_dim = self.action_dim - self.order_action_dim - self.num_regions

        if adjacency is None:
            adj_norm = torch.eye(self.num_regions, dtype=torch.float32)
        else:
            adj_norm = normalize_adjacency(adjacency, self.num_regions)
        self.register_buffer("adj_norm", adj_norm)

        # Input token encoders
        self.region_encoder = nn.Sequential(
            nn.Linear(self.region_feat_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.region_pos_emb = nn.Parameter(torch.randn(1, self.num_regions, self.d_model) * 0.02)

        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_feat_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

        self.blocks = nn.ModuleList(
            [GraphTransformerBlock(self.d_model, self.n_heads) for _ in range(self.n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_model)

        pooled_dim = 2 * self.d_model

        # Policy heads: non-region heads from pooled [global_out, mean_region_out],
        # region logits directly from per-region node embeddings.
        self.order_policy_head = nn.Sequential(
            nn.Linear(pooled_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.order_action_dim),
        )
        self.region_policy_head = nn.Linear(self.d_model, 1)
        self.tail_policy_head: Optional[nn.Module] = (
            nn.Sequential(
                nn.Linear(pooled_dim, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.tail_action_dim),
            )
            if self.tail_action_dim > 0
            else None
        )

        # Multi-player value head: scalar Tanh (value_num_bins == 1) or HL-Gauss categorical
        # distribution over [-1, 1] (value_num_bins >= 3, e.g., 21)
        if self.value_num_bins > 1:
            centers = torch.linspace(-1.0, 1.0, self.value_num_bins, dtype=torch.float32)
            half_w = 1.0 / float(self.value_num_bins - 1)
            edges = torch.linspace(
                -1.0 - half_w, 1.0 + half_w, self.value_num_bins + 1, dtype=torch.float32
            )
            self.register_buffer("value_bin_centers", centers)
            self.register_buffer("value_bin_edges", edges)
            self.value_head = nn.Sequential(
                nn.Linear(pooled_dim, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.player_count * self.value_num_bins),
            )
        else:
            self.register_buffer("value_bin_centers", torch.empty(0, dtype=torch.float32))
            self.register_buffer("value_bin_edges", torch.empty(0, dtype=torch.float32))
            self.value_head = nn.Sequential(
                nn.Linear(pooled_dim, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.player_count),
                nn.Tanh(),
            )

        # Optional self-supervised world-model heads predicting ~1 round ahead state
        if self.enable_aux_heads:
            self.aux_region_ctrl_head: Optional[nn.Module] = nn.Linear(
                self.d_model, self.player_count + 1
            )
            self.aux_house_econ_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(pooled_dim, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.player_count * 3),
            )
        else:
            self.aux_region_ctrl_head = None
            self.aux_house_econ_head = None

        # Optional Theory-of-Mind auxiliary head predicting revealed enemy order family
        # (5-way: March / Defense / Support / CP / Raid) per region during Planning Phase
        if self.enable_intent_head:
            self.aux_opp_order_head: Optional[nn.Module] = nn.Linear(self.d_model, 5)
        else:
            self.aux_opp_order_head = None

        self._init_weights()

    def _init_weights(self) -> None:
        _init_linear(self.region_encoder[0], gain=math.sqrt(2.0))
        _init_linear(self.region_encoder[3], gain=1.0)
        _init_linear(self.global_encoder[0], gain=math.sqrt(2.0))
        _init_linear(self.global_encoder[3], gain=1.0)

        _init_linear(self.order_policy_head[0], gain=math.sqrt(2.0))
        _init_linear(self.order_policy_head[2], gain=0.01)
        _init_linear(self.region_policy_head, gain=0.01)
        if self.tail_policy_head is not None:
            _init_linear(self.tail_policy_head[0], gain=math.sqrt(2.0))
            _init_linear(self.tail_policy_head[2], gain=0.01)

        _init_linear(self.value_head[0], gain=math.sqrt(2.0))
        _init_linear(self.value_head[2], gain=0.1)

        if self.aux_region_ctrl_head is not None:
            _init_linear(self.aux_region_ctrl_head, gain=0.1)
        if self.aux_house_econ_head is not None:
            _init_linear(self.aux_house_econ_head[0], gain=math.sqrt(2.0))
            _init_linear(self.aux_house_econ_head[2], gain=0.1)
        if self.aux_opp_order_head is not None:
            _init_linear(self.aux_opp_order_head, gain=0.1)

    @torch.no_grad()
    def init_dist_value_head_from_scalar(
        self,
        scalar_weight: torch.Tensor,
        scalar_bias: torch.Tensor,
        alpha: float = 3.2,
    ) -> None:
        """
        Zero-shock Langevin projection initializing a K-bin distributional value head
        from a pretrained scalar Tanh value head so E[V] ~= tanh(w^T h + b) at step 0.
        """
        if self.value_num_bins <= 1:
            raise RuntimeError("init_dist_value_head_from_scalar requires value_num_bins > 1")
        out_layer = self.value_head[2]
        assert isinstance(out_layer, nn.Linear)
        p = self.player_count
        k = self.value_num_bins
        w_s = scalar_weight.to(device=out_layer.weight.device, dtype=out_layer.weight.dtype)
        b_s = scalar_bias.to(device=out_layer.bias.device, dtype=out_layer.bias.dtype)
        centers = self.value_bin_centers.to(device=out_layer.weight.device, dtype=out_layer.weight.dtype)
        # logit_{p, k} = alpha * c_k * (w_p^T h + b_p) -> E[V_p] ~= tanh(w_p^T h + b_p)
        w_dist = (float(alpha) * centers[None, :, None] * w_s[:, None, :]).reshape(p * k, -1)
        b_dist = (float(alpha) * centers[None, :] * b_s[:, None]).reshape(p * k)
        out_layer.weight.copy_(w_dist)
        out_layer.bias.copy_(b_dist)

    @torch.no_grad()
    def set_adjacency(self, adjacency: Any) -> None:
        """Update the static map adjacency buffer on the model's current device."""
        adj_norm = normalize_adjacency(adjacency, self.num_regions).to(
            device=self.adj_norm.device, dtype=self.adj_norm.dtype
        )
        self.adj_norm.copy_(adj_norm)

    def _encode_backbone(
        self,
        region_obs: torch.Tensor,
        global_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not region_obs.is_floating_point():
            region_obs = region_obs.float()
        if not global_obs.is_floating_point():
            global_obs = global_obs.float()

        region_tokens = self.region_encoder(region_obs) + self.region_pos_emb
        global_token = self.global_encoder(global_obs).unsqueeze(1)
        tokens = torch.cat([global_token, region_tokens], dim=1)

        adj = self.adj_norm.to(dtype=tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens, adj)

        tokens = self.final_norm(tokens)
        global_out = tokens[:, 0, :]
        region_out = tokens[:, 1:, :]
        pooled = torch.cat([global_out, region_out.mean(dim=1)], dim=-1)
        return pooled, region_out

    def _compute_policy_value_with_vdist(
        self,
        pooled: torch.Tensor,
        region_out: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        order_logits = self.order_policy_head(pooled)
        region_logits = self.region_policy_head(region_out).squeeze(-1)
        if self.tail_policy_head is not None:
            tail_logits = self.tail_policy_head(pooled)
            logits = torch.cat([order_logits, region_logits, tail_logits], dim=-1)
        else:
            logits = torch.cat([order_logits, region_logits], dim=-1)

        # Compute masked logits and value expectations in float32 for AMP safety
        logits = logits.float()
        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, _MASK_LOGIT_FILL)

        if self.value_num_bins > 1:
            value_logits = self.value_head(pooled).float().view(
                -1, self.player_count, self.value_num_bins
            )
            value_probs = torch.softmax(value_logits, dim=-1)
            centers = self.value_bin_centers.to(device=value_probs.device, dtype=torch.float32)
            values = (value_probs * centers).sum(dim=-1)
            return logits, values, value_logits

        values = self.value_head(pooled).float()
        return logits, values, None

    def _compute_policy_value(
        self,
        pooled: torch.Tensor,
        region_out: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values, _ = self._compute_policy_value_with_vdist(pooled, region_out, action_mask)
        return logits, values

    def forward(
        self,
        region_obs: torch.Tensor,
        global_obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute masked policy logits [B, action_dim] and multi-player values [B, player_count].
        """
        pooled, region_out = self._encode_backbone(region_obs, global_obs)
        return self._compute_policy_value(pooled, region_out, action_mask)

    def forward_with_aux(
        self,
        region_obs: torch.Tensor,
        global_obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Compute policy logits, multi-player values, and optional world-model aux predictions:
        (logits [B, A], values [B, P], aux_region_logits [B, R, P+1] | None, aux_house_econ [B, P, 3] | None).
        """
        pooled, region_out = self._encode_backbone(region_obs, global_obs)
        logits, values = self._compute_policy_value(pooled, region_out, action_mask)
        if (
            self.enable_aux_heads
            and self.aux_region_ctrl_head is not None
            and self.aux_house_econ_head is not None
        ):
            aux_region_logits = self.aux_region_ctrl_head(region_out).float()
            aux_house_econ = self.aux_house_econ_head(pooled).float().view(-1, self.player_count, 3)
            return logits, values, aux_region_logits, aux_house_econ
        return logits, values, None, None

    def forward_all_aux(
        self,
        region_obs: torch.Tensor,
        global_obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """
        Compute policy logits, multi-player values, world-model aux heads, and optional
        opponent-order intent head:
        (logits [B, A], values [B, P], aux_region_logits [B, R, P+1] | None,
         aux_house_econ [B, P, 3] | None, aux_opp_order_logits [B, R, 5] | None).
        """
        pooled, region_out = self._encode_backbone(region_obs, global_obs)
        logits, values = self._compute_policy_value(pooled, region_out, action_mask)
        aux_region_logits: Optional[torch.Tensor] = None
        aux_house_econ: Optional[torch.Tensor] = None
        if (
            self.enable_aux_heads
            and self.aux_region_ctrl_head is not None
            and self.aux_house_econ_head is not None
        ):
            aux_region_logits = self.aux_region_ctrl_head(region_out).float()
            aux_house_econ = self.aux_house_econ_head(pooled).float().view(-1, self.player_count, 3)
        aux_opp_order_logits: Optional[torch.Tensor] = (
            self.aux_opp_order_head(region_out).float()
            if (self.enable_intent_head and self.aux_opp_order_head is not None)
            else None
        )
        return logits, values, aux_region_logits, aux_house_econ, aux_opp_order_logits

    def forward_all_aux_with_vdist(
        self,
        region_obs: torch.Tensor,
        global_obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """
        Full training forward pass returning:
        (logits [B, A], values [B, P], value_logits [B, P, K] | None,
         aux_region_logits [B, R, P+1] | None, aux_house_econ [B, P, 3] | None,
         aux_opp_order_logits [B, R, 5] | None).
        """
        pooled, region_out = self._encode_backbone(region_obs, global_obs)
        logits, values, value_logits = self._compute_policy_value_with_vdist(
            pooled, region_out, action_mask
        )
        aux_region_logits: Optional[torch.Tensor] = None
        aux_house_econ: Optional[torch.Tensor] = None
        if (
            self.enable_aux_heads
            and self.aux_region_ctrl_head is not None
            and self.aux_house_econ_head is not None
        ):
            aux_region_logits = self.aux_region_ctrl_head(region_out).float()
            aux_house_econ = self.aux_house_econ_head(pooled).float().view(-1, self.player_count, 3)
        aux_opp_order_logits: Optional[torch.Tensor] = (
            self.aux_opp_order_head(region_out).float()
            if (self.enable_intent_head and self.aux_opp_order_head is not None)
            else None
        )
        return (
            logits,
            values,
            value_logits,
            aux_region_logits,
            aux_house_econ,
            aux_opp_order_logits,
        )

    @staticmethod
    def get_acting_value(values: torch.Tensor, current_player: torch.Tensor) -> torch.Tensor:
        """
        Extract predicted value for the acting house from [B, player_count] values -> [B].
        Returns 0.0 for any entry where current_player < 0.
        """
        cp = current_player.long().view(-1)
        valid = cp >= 0
        safe_idx = cp.clamp(min=0).unsqueeze(1)
        selected = values.gather(dim=1, index=safe_idx).squeeze(1)
        return torch.where(valid, selected, torch.zeros_like(selected))

    def act(
        self,
        region_obs: torch.Tensor,
        global_obs: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or argmax) valid actions and return (actions, log_probs, entropy, values)."""
        logits, values = self.forward(region_obs, global_obs, action_mask)
        dist = Categorical(logits=logits)
        actions = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return actions, log_probs, entropy, values

    def evaluate_actions(
        self,
        region_obs: torch.Tensor,
        global_obs: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate given actions for PPO updates: returns (log_probs, entropy, values)."""
        logits, values = self.forward(region_obs, global_obs, action_mask)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions.long())
        entropy = dist.entropy()
        return log_probs, entropy, values
