"""Compact CPU-friendly pose models for the first action-recognition tournament."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.features import LEGACY_POSE_DIM
from ufc_tracker.pose.estimator import KEYPOINT_NAMES


def masked_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Binary loss over known labels only; unknown labels contribute no gradient."""
    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_weight)
    denominator = mask.sum().clamp_min(1).to(loss.dtype)
    return (loss * mask.to(loss.dtype)).sum() / denominator


@dataclass(frozen=True)
class PoseLossSpec:
    name: str = "bce"
    gamma_positive: float = 2.0
    gamma_negative: float = 2.0
    negative_clip: float = 0.0
    use_pos_weight: bool = True

    def __post_init__(self) -> None:
        if self.name not in {"bce", "focal", "asl"}:
            raise ValueError(f"Unsupported pose loss: {self.name}")
        if not (self.gamma_positive >= 0 and self.gamma_negative >= 0 and 0 <= self.negative_clip < 1):
            raise ValueError("Invalid focusing exponent or clipping margin")
        if self.name != "asl" and self.negative_clip:
            raise ValueError("Negative clipping requires ASL")

    def __call__(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor,
                 pos_weight: torch.Tensor) -> torch.Tensor:
        weights = pos_weight if self.use_pos_weight else None
        if self.name == "bce":
            return masked_bce_with_logits(logits, targets, mask, weights)
        known = mask.bool()
        logits = logits[known]
        positive = targets[known].bool()
        positive_loss = nn.functional.softplus(-logits) * (
            self.gamma_positive * nn.functional.logsigmoid(-logits)
        ).exp()
        if weights is not None:
            positive_loss = positive_loss * weights.expand_as(targets)[known]
        if self.negative_clip:
            # Evaluate log(min(1, sigmoid(-logit) + clip)) without underflow.
            clip = logits.new_tensor(self.negative_clip)
            negative_loss = -torch.logaddexp(nn.functional.logsigmoid(-logits), clip.log()).clamp_max(0)
            probability = (torch.sigmoid(logits) - clip).clamp_min(0)
            focusing = torch.where(
                probability > 0, probability.clamp_min(torch.finfo(probability.dtype).tiny).pow(self.gamma_negative),
                float(self.gamma_negative == 0),
            )
        else:
            negative_loss = nn.functional.softplus(logits)
            focusing = (self.gamma_negative * nn.functional.logsigmoid(logits)).exp()
        return torch.where(positive, positive_loss, negative_loss * focusing).sum() / known.sum().clamp_min(1)


def _temporal_inputs(features: torch.Tensor, frame_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if frame_mask.ndim == 3:
        # Keep the packed visibility used by checkpoint inference in sync with the loader mask.
        visibility_column = LEGACY_POSE_DIM - 1
        features = torch.cat((
            features[..., :visibility_column], frame_mask[..., 1:2].to(features.dtype),
            features[..., visibility_column + 1:],
        ), dim=-1)
        frame_mask = frame_mask[..., 0]
    return features, frame_mask


def _compress_biomechanics(features: torch.Tensor) -> torch.Tensor:
    """Compress the tails of distance and derivative channels while preserving zeros."""
    legacy, verified, distance, closing, angles, acceleration, heights, axes, widths = features.split(
        (LEGACY_POSE_DIM, 1, 16, 16, 4, 8, 8, 4, 2), dim=-1,
    )
    return torch.cat((
        legacy, verified, (distance / 8).asinh(), (closing / 30).asinh(), angles,
        (acceleration / 300).asinh(), (heights / 4).asinh(), axes, widths.asinh(),
    ), dim=-1)


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dropout: float, dilation: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, values: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        if valid is not None:
            residual = values
            for layer in self.layers:
                values = layer(values).masked_fill(~valid, 0)
            return residual + values
        return values + self.layers(values)


class PoseTCN(nn.Module):
    """Temporal CNN over attacker-relative pose, rival context and validity masks."""
    architecture = "pose_tcn_v1"

    def __init__(self, feature_dim: int, class_count: int, channels: int = 64, blocks: int = 3,
                 dropout: float = 0.2, *, compress_biomechanics: bool = False) -> None:
        super().__init__()
        self.compress_biomechanics = compress_biomechanics
        self.input = nn.Conv1d(feature_dim, channels, kernel_size=1)
        self.blocks = nn.Sequential(*(TemporalBlock(channels, dropout) for _ in range(blocks)))
        self.output = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, class_count))

    def pooled_features(self, features: torch.Tensor, attacker_frame_mask: torch.Tensor) -> torch.Tensor:
        features, attacker_frame_mask = _temporal_inputs(features, attacker_frame_mask)
        if self.compress_biomechanics:
            features = _compress_biomechanics(features)
        values = self.blocks(self.input(features.transpose(1, 2))).transpose(1, 2)
        mask = attacker_frame_mask.to(values.dtype).unsqueeze(-1)
        return (values * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    def forward(self, features: torch.Tensor, attacker_frame_mask: torch.Tensor) -> torch.Tensor:
        return self.output(self.pooled_features(features, attacker_frame_mask))


class AttentivePoseTCN(nn.Module):
    """TCN that preserves brief motion peaks while learning where to attend."""

    architecture = "pose_tcn_attention_v2"

    def __init__(self, feature_dim: int, class_count: int, channels: int = 64, blocks: int = 3,
                 dropout: float = 0.2, *, multiscale: bool = False, compress_biomechanics: bool = False) -> None:
        super().__init__()
        self.multiscale = multiscale
        self.compress_biomechanics = compress_biomechanics
        self.input = nn.Conv1d(feature_dim, channels, kernel_size=1)
        self.blocks = nn.Sequential(*(
            TemporalBlock(channels, dropout, dilation=2 ** (index % 3) if multiscale else 1)
            for index in range(blocks)
        ))
        if multiscale:
            self.input_norm = nn.LayerNorm(channels)
        self.attention = nn.Linear(channels, 1)
        self.output = nn.Sequential(nn.LayerNorm(channels * 2), nn.Linear(channels * 2, class_count))

    def forward(self, features: torch.Tensor, attacker_frame_mask: torch.Tensor) -> torch.Tensor:
        features, attacker_frame_mask = _temporal_inputs(features, attacker_frame_mask)
        if self.compress_biomechanics:
            features = _compress_biomechanics(features)
        valid = attacker_frame_mask.bool()
        if self.multiscale:
            temporal_mask = valid.unsqueeze(1)
            values = self.input(features.transpose(1, 2).masked_fill(~temporal_mask, 0))
            values = self.input_norm(values.transpose(1, 2)).transpose(1, 2).masked_fill(~temporal_mask, 0)
            for block in self.blocks:
                values = block(values, temporal_mask)
            values = values.transpose(1, 2)
        else:
            # Preserve the original hierarchical_tcn computation and checkpoint layout.
            values = self.blocks(self.input(features.transpose(1, 2))).transpose(1, 2)
        scores = self.attention(values).squeeze(-1).masked_fill(~valid, -1e4)
        weights = torch.softmax(scores, dim=1) * valid.to(values.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        attended = (values * weights.unsqueeze(-1)).sum(dim=1)
        masked_values = values.masked_fill(~valid.unsqueeze(-1), -1e4)
        peak = masked_values.amax(dim=1)
        peak = torch.where(valid.any(dim=1, keepdim=True), peak, torch.zeros_like(peak))
        return self.output(torch.cat((attended, peak), dim=1))


class GraphBlock(nn.Module):
    def __init__(self, channels: int, adjacency: torch.Tensor, dropout: float) -> None:
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.conv = nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0))
        self.norm = nn.BatchNorm2d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        spatial = torch.einsum("bctv,vw->bctw", values, self.adjacency)
        return values + self.dropout(torch.nn.functional.gelu(self.norm(self.conv(spatial))))


def _skeleton_adjacency(joints: int) -> torch.Tensor:
    edges = ((0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
    adjacency = torch.eye(joints)
    for first, second in edges:
        adjacency[first, second] = adjacency[second, first] = 1
    return adjacency / adjacency.sum(dim=1, keepdim=True).clamp_min(1)


class CompactSTGCN(nn.Module):
    """A local graph baseline; no external ST-GCN package or checkpoint required."""
    architecture = "compact_stgcn_v1"

    def __init__(self, feature_dim: int, class_count: int, channels: int = 48, blocks: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        joints = len(KEYPOINT_NAMES)
        self.joints, self.position_dim, self.confidence_offset = joints, joints * 4, joints * 8
        self.mask_offset = self.confidence_offset + joints * 2
        self.input = nn.Conv2d(6, channels, kernel_size=1)
        adjacency = _skeleton_adjacency(joints)
        self.blocks = nn.Sequential(*(GraphBlock(channels, adjacency, dropout) for _ in range(blocks)))
        self.output = nn.Linear(channels, class_count)

    def forward(self, features: torch.Tensor, attacker_frame_mask: torch.Tensor) -> torch.Tensor:
        batch, steps, dimension = features.shape
        if dimension < self.mask_offset + self.joints * 2:
            raise ValueError("Feature dimensionality is incompatible with CompactSTGCN")
        positions = features[:, :, :self.position_dim].reshape(batch, steps, 2, self.joints, 2)
        masks = features[:, :, self.mask_offset:self.mask_offset + self.joints * 2].reshape(batch, steps, 2, self.joints, 1)
        values = torch.cat((positions, masks), dim=-1).permute(0, 2, 4, 1, 3).reshape(batch, 6, steps, self.joints)
        values = self.blocks(self.input(values)).mean(dim=-1).transpose(1, 2)
        mask = attacker_frame_mask.to(values.dtype).unsqueeze(-1)
        pooled = (values * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.output(pooled)


class PunchHeadHybridTCN(nn.Module):
    """Keep the reference logits except for punch_head, which uses a second TCN."""

    def __init__(self, feature_dim: int, class_count: int, *, reference_parameters: dict, donor_parameters: dict) -> None:
        super().__init__()
        self.reference = PoseTCN(feature_dim, class_count, **reference_parameters)
        self.donor = PoseTCN(feature_dim, class_count, **donor_parameters)

    def forward(self, features: torch.Tensor, attacker_frame_mask: torch.Tensor) -> torch.Tensor:
        reference = self.reference(features, attacker_frame_mask)
        donor = self.donor(features, attacker_frame_mask)
        head = ACTION_CLASSES.index("punch_head")
        return torch.cat((reference[:, :head], donor[:, head:head + 1], reference[:, head + 1:]), dim=1)


class ConformerBlock(nn.Module):
    """Lightweight Macaron-style Conformer block for temporal pose sequences."""

    def __init__(self, channels: int, dropout: float, *, num_heads: int = 4, conv_kernel: int = 7,
                 ffn_expansion: int = 2) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        if conv_kernel % 2 == 0 or conv_kernel < 1:
            raise ValueError(f"conv_kernel must be a positive odd integer, got {conv_kernel}")
        hidden = channels * ffn_expansion
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.conv_norm = nn.LayerNorm(channels)
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(channels)

    def forward(self, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_f = valid.unsqueeze(-1).to(values.dtype)
        has_any = valid.any(dim=1)
        values = (values + 0.5 * self.ffn1(values)) * valid_f
        normed = self.attn_norm(values)
        if has_any.all():
            attn_out, _ = self.attn(normed, normed, normed, key_padding_mask=~valid, need_weights=False)
        else:
            attn_out = torch.zeros_like(normed)
            if has_any.any():
                sub = normed[has_any]
                sub_valid = valid[has_any]
                sub_out, _ = self.attn(sub, sub, sub, key_padding_mask=~sub_valid, need_weights=False)
                attn_out[has_any] = sub_out
        values = (values + self.attn_dropout(attn_out)) * valid_f
        conv_in = self.conv_norm(values).transpose(1, 2).masked_fill(~valid.unsqueeze(1), 0)
        conv_out = self.conv(conv_in).transpose(1, 2)
        values = (values + conv_out) * valid_f
        values = (values + 0.5 * self.ffn2(values)) * valid_f
        return self.final_norm(values) * valid_f


def _sinusoidal_position_encoding(steps: int, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    positions = torch.arange(steps, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, channels, 2, device=device, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0, device=device)) / channels)
    )
    encoding = torch.zeros((1, steps, channels), device=device, dtype=torch.float32)
    encoding[0, :, 0::2] = torch.sin(positions * div_term)
    encoding[0, :, 1::2] = torch.cos(positions * div_term[: channels // 2])
    return encoding.to(dtype=dtype)


class PoseConformer(nn.Module):
    """Lightweight Conformer encoder with attention + peak pooling over pose sequences."""

    architecture = "pose_conformer_v1"

    def __init__(self, feature_dim: int, class_count: int, channels: int = 64, blocks: int = 3,
                 dropout: float = 0.2, *, num_heads: int = 4, conv_kernel: int = 7,
                 compress_biomechanics: bool = False) -> None:
        super().__init__()
        self.channels = channels
        self.compress_biomechanics = compress_biomechanics
        self.input = nn.Linear(feature_dim, channels)
        self.input_norm = nn.LayerNorm(channels)
        self.blocks = nn.ModuleList(
            ConformerBlock(channels, dropout, num_heads=num_heads, conv_kernel=conv_kernel)
            for _ in range(blocks)
        )
        self.attention = nn.Linear(channels, 1)
        self.output = nn.Sequential(nn.LayerNorm(channels * 2), nn.Linear(channels * 2, class_count))

    def forward(self, features: torch.Tensor, attacker_frame_mask: torch.Tensor) -> torch.Tensor:
        features, attacker_frame_mask = _temporal_inputs(features, attacker_frame_mask)
        if self.compress_biomechanics:
            features = _compress_biomechanics(features)
        valid = attacker_frame_mask.bool()
        valid_f = valid.unsqueeze(-1).to(features.dtype)
        values = self.input_norm(self.input(features * valid_f)) * valid_f
        pos = _sinusoidal_position_encoding(values.shape[1], self.channels, values.device, values.dtype)
        values = (values + pos) * valid_f
        for block in self.blocks:
            values = block(values, valid)
        scores = self.attention(values).squeeze(-1).masked_fill(~valid, -1e4)
        weights = torch.softmax(scores, dim=1) * valid.to(values.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        attended = (values * weights.unsqueeze(-1)).sum(dim=1)
        masked_values = values.masked_fill(~valid.unsqueeze(-1), -1e4)
        peak = masked_values.amax(dim=1)
        peak = torch.where(valid.any(dim=1, keepdim=True), peak, torch.zeros_like(peak))
        return self.output(torch.cat((attended, peak), dim=1))


def build_torch_model(name: str, feature_dim: int, class_count: int, **parameters: object) -> nn.Module:
    if name == "tcn":
        return PoseTCN(feature_dim, class_count, **parameters)
    if name == "tcn_punch_head_hybrid":
        return PunchHeadHybridTCN(feature_dim, class_count, **parameters)
    if name == "hierarchical_tcn":
        return AttentivePoseTCN(feature_dim, class_count, **parameters)
    if name == "attentive_tcn":
        return AttentivePoseTCN(feature_dim, class_count, multiscale=True, **parameters)
    if name == "conformer":
        return PoseConformer(feature_dim, class_count, **parameters)
    if name == "stgcn_compact":
        return CompactSTGCN(feature_dim, class_count, **parameters)
    raise ValueError(f"Unsupported local pose model: {name}")
