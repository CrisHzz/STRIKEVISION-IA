"""Gated multimodal Pose + RGB fusion head for StrikeVision ML (Mission 4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class GatedPoseRGBFusion(nn.Module):
    """Fuse pose embeddings/logits with X3D-S interaction RGB embeddings via a learned gate.

    When ``rgb_present`` is 0 for a sample, the gate collapses cleanly to 1.0 so the
    network falls back to the pose branch without corrupting predictions.
    """

    def __init__(
        self,
        pose_dim: int,
        rgb_dim: int,
        num_classes: int = 6,
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.pose_proj = nn.Sequential(
            nn.LayerNorm(pose_dim),
            nn.Linear(pose_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.rgb_proj = nn.Sequential(
            nn.LayerNorm(rgb_dim),
            nn.Linear(rgb_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        pose_features: torch.Tensor,
        rgb_features: torch.Tensor,
        rgb_present: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_pose = self.pose_proj(pose_features)
        h_rgb = self.rgb_proj(rgb_features)
        g = self.gate(torch.cat((h_pose, h_rgb), dim=-1))
        if rgb_present is not None:
            present = rgb_present.to(dtype=g.dtype, device=g.device).view(-1, 1)
            g = torch.where(present > 0, g, torch.ones_like(g))
            h_rgb = h_rgb * present
        fused = g * h_pose + (1.0 - g) * h_rgb
        return self.head(fused)


def _asymmetric_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    gamma_pos: float = 0.0,
    gamma_neg: float = 2.0,
    clip: float = 0.05,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    xs_pos = probs
    xs_neg = (1.0 - probs + clip).clamp(max=1.0)
    los_pos = targets * torch.log(xs_pos.clamp(min=1e-8))
    los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=1e-8))
    if gamma_pos > 0 or gamma_neg > 0:
        pt0 = xs_pos * targets
        pt1 = xs_neg * (1.0 - targets)
        pt = pt0 + pt1
        one_sided_gamma = gamma_pos * targets + gamma_neg * (1.0 - targets)
        one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)
        loss = -(los_pos + los_neg) * one_sided_w
    else:
        loss = -(los_pos + los_neg)
    valid = mask.to(dtype=loss.dtype)
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def train_gated_fusion(
    pose_train: np.ndarray,
    rgb_train: np.ndarray,
    rgb_present_train: np.ndarray,
    y_train: np.ndarray,
    mask_train: np.ndarray,
    pose_val: np.ndarray,
    rgb_val: np.ndarray,
    rgb_present_val: np.ndarray,
    y_val: np.ndarray,
    mask_val: np.ndarray,
    *,
    hidden_dim: int = 128,
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    epochs: int = 30,
    seed: int = 20261021,
) -> tuple[GatedPoseRGBFusion, dict[str, Any]]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GatedPoseRGBFusion(
        pose_dim=int(pose_train.shape[1]),
        rgb_dim=int(rgb_train.shape[1]),
        num_classes=int(y_train.shape[1]),
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(pose_train.astype(np.float32)),
            torch.from_numpy(rgb_train.astype(np.float32)),
            torch.from_numpy(rgb_present_train.astype(np.float32)),
            torch.from_numpy(y_train.astype(np.float32)),
            torch.from_numpy(mask_train.astype(np.float32)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for p, r, rp, y, m in loader:
            p, r, rp, y, m = p.to(device), r.to(device), rp.to(device), y.to(device), m.to(device)
            optimizer.zero_grad()
            loss = _asymmetric_loss(model(p, r, rp), y, m)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(p)
        model.eval()
        with torch.no_grad():
            val_logits = model(
                torch.from_numpy(pose_val.astype(np.float32)).to(device),
                torch.from_numpy(rgb_val.astype(np.float32)).to(device),
                torch.from_numpy(rgb_present_val.astype(np.float32)).to(device),
            )
            val_loss = float(
                _asymmetric_loss(
                    val_logits,
                    torch.from_numpy(y_val.astype(np.float32)).to(device),
                    torch.from_numpy(mask_val.astype(np.float32)).to(device),
                ).item()
            )
        history.append({"epoch": float(epoch), "train_loss": total_loss / len(pose_train), "val_loss": val_loss})
    return model, {"device": str(device), "history": history}
