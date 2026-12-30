from __future__ import annotations

import numpy as np
import torch

from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import (
    AttentivePoseTCN, CompactSTGCN, PoseConformer, PoseTCN, build_torch_model, masked_bce_with_logits,
)
from ufc_tracker.action_recognition.training import _binary_threshold, _evaluate_hierarchical, _hierarchical_loss


def test_masked_metrics_exclude_unknown_and_tune_only_known_labels():
    targets = np.zeros((4, 6)); probabilities = np.zeros((4, 6)); masks = np.zeros((4, 6), dtype=bool)
    targets[:2, 0] = [1, 0]; probabilities[:2, 0] = [.9, .1]; masks[:2, 0] = True
    thresholds = optimize_thresholds(targets, probabilities, masks)
    report = multilabel_metrics(targets, probabilities, masks, thresholds)
    assert report["classes"]["punch_head"]["f1"] == 1
    assert report["classes"]["kick_leg"]["support"] == 0


def test_pose_models_and_masked_loss_accept_sequence_features():
    features = torch.zeros((3, 8, 206))
    features[:, :, -2] = 1  # attacker frame availability in the shared feature layout
    mask = torch.ones((3, 8), dtype=torch.bool)
    for model in (PoseTCN(206, 6, channels=16, blocks=1), CompactSTGCN(206, 6, channels=16, blocks=1)):
        output = model(features, mask)
        assert output.shape == (3, 6)
    loss = masked_bce_with_logits(torch.zeros((2, 6)), torch.ones((2, 6)), torch.zeros((2, 6), dtype=torch.bool))
    assert loss.item() == 0


def test_attentive_tcn_handles_partial_and_empty_pose_masks():
    features = torch.randn((2, 8, 206))
    mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    output = AttentivePoseTCN(206, 7, channels=16, blocks=1)(features, mask)
    assert output.shape == (2, 7)
    assert torch.isfinite(output).all()


def test_hierarchical_loss_and_action_threshold_separate_action_from_technique():
    logits = torch.zeros((2, 7), requires_grad=True)
    targets = torch.tensor([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    masks = torch.ones_like(targets, dtype=torch.bool)
    loss = _hierarchical_loss(logits, targets, masks, torch.ones(6), torch.tensor(1.0))
    loss.backward()
    assert loss.item() > 0
    assert logits.grad is not None
    threshold, metrics = _binary_threshold(np.array([1, 0]), np.array([0.9, 0.1]))
    assert 0.1 < threshold <= 0.9
    assert metrics["f1"] == 1


def test_hierarchical_evaluation_scores_techniques_after_action_gate():
    targets = np.zeros((4, 6), dtype=np.float32)
    targets[:2, 0] = 1
    masks = np.ones_like(targets, dtype=bool)
    probabilities = np.zeros_like(targets)
    probabilities[:, 0] = [0.9, 0.8, 0.9, 0.8]
    action_probabilities = np.array([0.9, 0.8, 0.2, 0.1])
    _, threshold, _, gated, ungated = _evaluate_hierarchical(
        targets, probabilities, masks, action_probabilities,
    )
    assert 0.2 < threshold <= 0.8
    assert gated["classes"]["punch_head"]["f1"] == 1
    assert gated["primary_macro_f1"] >= ungated["primary_macro_f1"]


def test_conformer_handles_partial_empty_masks_and_variable_lengths():
    for steps in (8, 32, 48):
        features = torch.randn((3, steps, 206))
        mask = torch.ones((3, steps), dtype=torch.bool)
        mask[1, steps // 2:] = False
        mask[2, :] = False
        model = build_torch_model("conformer", 206, 6, channels=16, blocks=2, dropout=0.1)
        assert isinstance(model, PoseConformer)
        output = model(features, mask)
        assert output.shape == (3, 6)
        assert torch.isfinite(output).all()


def test_conformer_backward_and_3d_opponent_mask_invariance():
    torch.manual_seed(0)
    features = torch.randn((2, 12, 206))
    features[:, :, 205] = 0.0
    mask_3d = torch.ones((2, 12, 2), dtype=torch.bool)
    mask_3d[0, 6:, 0] = False
    mask_3d[0, 6:, 1] = False
    mask_3d[1, :, 1] = False

    model = PoseConformer(206, 6, channels=16, blocks=2, dropout=0.0)
    model.eval()
    baseline = model(features, mask_3d)
    perturbed = features.clone()
    perturbed[0, 6:, :] = 999.0
    after = model(perturbed, mask_3d)
    assert torch.allclose(baseline[0], after[0], atol=1e-5)

    model.train()
    out = model(features, mask_3d)
    loss = out.sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_conformer_rejects_invalid_hyperparameters():
    import pytest

    with pytest.raises(ValueError, match="divisible"):
        PoseConformer(206, 6, channels=18, num_heads=4)
    with pytest.raises(ValueError, match="odd"):
        PoseConformer(206, 6, channels=16, num_heads=4, conv_kernel=4)
