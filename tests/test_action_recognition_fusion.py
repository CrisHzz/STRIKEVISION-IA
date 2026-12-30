from __future__ import annotations

import numpy as np
import torch

from ufc_tracker.action_recognition.fusion import GatedPoseRGBFusion
from ufc_tracker.action_recognition.rgb import _interaction_bbox


def test_interaction_bbox_union_and_outlier_cap() -> None:
    attacker = [100.0, 100.0, 200.0, 300.0]
    opponent = [180.0, 110.0, 280.0, 310.0]
    assert _interaction_bbox(attacker, opponent) == (100.0, 100.0, 280.0, 310.0)
    # Far-away outlier (e.g., referee) should fall back to attacker bbox
    referee = [700.0, 100.0, 800.0, 300.0]
    assert _interaction_bbox(attacker, referee) == (100.0, 100.0, 200.0, 300.0)
    # Missing opponent falls back to attacker bbox
    assert _interaction_bbox(attacker, None) == (100.0, 100.0, 200.0, 300.0)


def test_gated_fusion_forward_backward_and_missing_rgb_fallback() -> None:
    torch.manual_seed(0)
    model = GatedPoseRGBFusion(pose_dim=32, rgb_dim=64, num_classes=6, hidden_dim=32, dropout=0.0)
    pose = torch.randn(4, 32)
    rgb = torch.randn(4, 64)
    present = torch.tensor([1.0, 1.0, 0.0, 0.0])

    logits = model(pose, rgb, present)
    assert logits.shape == (4, 6)
    assert torch.isfinite(logits).all()

    # For samples with rgb_present == 0, perturbing rgb must not change logits
    rgb_perturbed = rgb.clone()
    rgb_perturbed[2:] += 100.0
    logits_perturbed = model(pose, rgb_perturbed, present)
    assert torch.allclose(logits[2:], logits_perturbed[2:], atol=1e-6)

    loss = logits.pow(2).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
