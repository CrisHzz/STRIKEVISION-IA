from __future__ import annotations

import numpy as np
import pytest
import torch

from ufc_tracker.action_recognition.features import LEGACY_POSE_DIM, POSE_COORDINATE_DIM, PoseFeatureSpec, extract_pose_sequence
from ufc_tracker.action_recognition.models import PoseLossSpec, build_torch_model
from ufc_tracker.action_recognition.training import PoseAugmentation, augment_pose_batch, pose_training_loader
from ufc_tracker.pose.estimator import KEYPOINT_NAMES


def _sequence(*, missing_rival_frame=None):
    records = []
    for frame in range(6):
        for fighter in (1, 2):
            points = {
                joint: [30 * fighter + index * 2, 10 + index, 0.9] for index, joint in enumerate(KEYPOINT_NAMES)
            }
            points["left_wrist"][0] += frame ** 2
            del points["right_ear"]
            records.append({
                "frame_index": frame, "fighter_id": str(fighter), "track_id": fighter, "visible": True,
                "pose_valid": True, "identity_verified": frame != missing_rival_frame, "keypoints": points,
            })
    sample = {"attacker": "1", "fps": 30, "start_frame": 0, "end_frame": 5}
    return extract_pose_sequence(sample, records, PoseFeatureSpec(6, 0, "biomechanics_v1"))


def _augment(sequence, config):
    return augment_pose_batch(
        *(sequence[field][None] for field in ("features", "frame_mask", "velocity_mask", "elapsed", "opponent_verified")),
        config, np.random.default_rng(2026),
    )


def test_biomechanics_require_verified_rival_and_continuous_pairs():
    verified = _sequence()
    gap = _sequence(missing_rival_frame=2)
    features = gap["features"]
    relation = LEGACY_POSE_DIM + 1
    assert features.shape == (6, LEGACY_POSE_DIM + 59)
    assert gap["frame_mask"][2, 1]
    assert not gap["opponent_verified"][2]
    np.testing.assert_array_equal(features[:, :LEGACY_POSE_DIM], verified["features"][:, :LEGACY_POSE_DIM])
    np.testing.assert_array_equal(features[2, relation:relation + 32], 0)
    np.testing.assert_array_equal(features[3, relation + 16:relation + 32], 0)
    assert features[1, relation + 16] > 0
    assert np.isfinite(features).all()


def test_anatomical_mirror_swaps_positions_velocity_and_relations():
    sequence = _sequence(missing_rival_frame=2)
    features, mask = _augment(sequence, PoseAugmentation(mirror_probability=1.0))
    np.testing.assert_array_equal(mask[0], sequence["frame_mask"])
    original = sequence["features"]
    joints = len(KEYPOINT_NAMES)
    left, right = (KEYPOINT_NAMES.index(name) for name in ("left_wrist", "right_wrist"))
    for start in (0, POSE_COORDINATE_DIM):
        before = original[:, start:start + POSE_COORDINATE_DIM].reshape(6, 2, joints, 2)
        after = features[0, :, start:start + POSE_COORDINATE_DIM].reshape(6, 2, joints, 2)
        np.testing.assert_allclose(after[..., left, :], before[..., right, :] * [-1, 1], atol=2e-5)
        np.testing.assert_allclose(after[..., right, :], before[..., left, :] * [-1, 1], atol=2e-5)
    relation = LEGACY_POSE_DIM + 1
    np.testing.assert_allclose(features[0, :, relation], original[:, relation + 1], atol=2e-5)
    np.testing.assert_allclose(features[0, :, relation + 16], original[:, relation + 17], atol=2e-5)
    np.testing.assert_array_equal(features[0, 2, relation:relation + 32], 0)


def test_training_dropout_keeps_padding_and_unknown_rival_zero():
    sequence = _sequence(missing_rival_frame=2)
    features, mask = _augment(sequence, PoseAugmentation(
        jitter_steps=2, speed_range=(0.85, 1.15), joint_dropout=0.4, frame_dropout=1, noise_std=0.005,
    ))
    assert mask[..., 0].sum() == 1
    assert np.isfinite(features).all()
    np.testing.assert_array_equal(features[~mask[..., 0]], 0)
    arrays = {key: sequence[key][None] for key in ("features", "frame_mask")}
    arrays.update(target=np.zeros((1, 6), dtype=np.float32), target_mask=np.zeros((1, 6), dtype=bool))
    cached_features, cached_mask, _, _ = next(iter(pose_training_loader(
        arrays, 1, 1, shuffle=False, include_opponent=True,
    )))
    np.testing.assert_array_equal(cached_features.numpy()[0], sequence["features"])
    np.testing.assert_array_equal(cached_mask.numpy()[0], sequence["frame_mask"])


def test_m3_legacy_input_preserves_the_same_augmented_pose_prefix():
    sequence = _sequence(missing_rival_frame=2)
    config = PoseAugmentation(
        mirror_probability=1, jitter_steps=2, speed_range=(0.85, 1.15),
        joint_dropout=0.04, frame_dropout=0.03, noise_std=0.005,
    )
    full_features, full_mask = _augment(sequence, config)
    legacy_features, legacy_mask = _augment({**sequence, "features": sequence["features"][..., :LEGACY_POSE_DIM]}, config)
    assert legacy_features.shape[-1] == LEGACY_POSE_DIM
    np.testing.assert_array_equal(legacy_features, full_features[..., :LEGACY_POSE_DIM])
    np.testing.assert_array_equal(legacy_mask, full_mask)


@pytest.mark.parametrize("loss_name", ["bce", "focal", "asl"])
def test_multiscale_forward_backward_ignores_unknown_labels(loss_name):
    sequence = _sequence()
    values = torch.tensor(sequence["features"]).repeat(2, 1, 1).requires_grad_()
    mask = torch.tensor(sequence["frame_mask"]).repeat(2, 1, 1)
    mask[0] = False
    mask[1, 2] = False
    model = build_torch_model(
        "attentive_tcn", values.shape[-1], 6, channels=8, dropout=0, compress_biomechanics=True,
    )
    assert [block.layers[0].dilation[0] for block in model.blocks] == [1, 2, 4]
    logits = model(values, mask)
    assert logits.shape == (2, 6) and logits.isfinite().all()
    modified = values.detach().masked_fill(~mask[..., :1], 10000)
    torch.testing.assert_close(logits.detach(), model(modified, mask))
    logits.retain_grad()
    target_mask = torch.tensor([[False] * 6, [True, True, False, False, False, False]])
    targets = torch.tensor([[0., 0., 0., 0., 0., 0.], [1., 0., 1., 0., 1., 0.]])
    spec = PoseLossSpec(name=loss_name, negative_clip=0.05 if loss_name == "asl" else 0.0)
    assert spec(logits.detach(), targets, torch.zeros_like(target_mask), torch.ones(6)) == 0
    loss = spec(logits, targets, target_mask, torch.ones(6))
    loss.backward()
    assert loss.isfinite()
    assert torch.all(logits.grad[~target_mask] == 0)
    assert torch.all(values.grad[~mask[..., 0]] == 0)
    assert all(parameter.grad.isfinite().all() for parameter in model.parameters())


def test_run_temporal_model_cosine_scheduler_validation(tmp_path):
    from ufc_tracker.action_recognition.training import run_temporal_model

    spec = PoseFeatureSpec(6, 0, "legacy")
    with pytest.raises(ValueError, match="Unsupported lr_scheduler"):
        run_temporal_model(tmp_path, [], tmp_path / "out", name="tcn", validation_fold=0, negative_ratio=1.0, seed=0, spec=spec, lr_scheduler="linear")
    with pytest.raises(ValueError, match="max_epochs"):
        run_temporal_model(tmp_path, [], tmp_path / "out", name="tcn", validation_fold=0, negative_ratio=1.0, seed=0, spec=spec, lr_scheduler="cosine", max_epochs=0)
    with pytest.raises(ValueError, match="negative"):
        run_temporal_model(tmp_path, [], tmp_path / "out", name="tcn", validation_fold=0, negative_ratio=1.0, seed=0, spec=spec, lr_scheduler="cosine", min_lr=-1e-5)
    with pytest.raises(ValueError, match="exceed learning_rate"):
        run_temporal_model(tmp_path, [], tmp_path / "out", name="tcn", validation_fold=0, negative_ratio=1.0, seed=0, spec=spec, lr_scheduler="cosine", learning_rate=1e-4, min_lr=1e-3)


def test_run_temporal_model_cosine_scheduler_decays_lr(tmp_path, monkeypatch):
    from ufc_tracker.action_recognition import training

    spec = PoseFeatureSpec(6, 0, "legacy")
    n_train, n_val = 4, 2
    samples = [
        {"sample_id": f"tr{i}", "split": "development", "development_fold": 1, "labels": ["punch_head"] if i % 2 == 0 else []}
        for i in range(n_train)
    ] + [
        {"sample_id": f"va{i}", "split": "development", "development_fold": 0, "labels": ["punch_head"] if i == 0 else []}
        for i in range(n_val)
    ]
    rng = np.random.default_rng(7)
    fake_arrays = {
        "features": rng.standard_normal((n_train + n_val, 6, LEGACY_POSE_DIM)).astype(np.float32),
        "frame_mask": np.ones((n_train + n_val, 6, 2), dtype=bool),
        "target": np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]] * 3, dtype=np.float32),
        "target_mask": np.ones((n_train + n_val, 6), dtype=bool),
    }
    monkeypatch.setattr(training, "select_pose_samples", lambda s, split, **kw: s[:n_train] if split == "train" else s[n_train:])
    monkeypatch.setattr(training, "_feature_cache", lambda *args, **kw: {k: v.copy() for k, v in fake_arrays.items()})

    rep = training.run_temporal_model(
        tmp_path, samples, tmp_path / "cos_out", name="tcn", validation_fold=0, negative_ratio=1.0, seed=0,
        spec=spec, learning_rate=1e-3, min_lr=1e-5, max_epochs=5, patience=10, channels=4, blocks=1, batch_size=2,
        lr_scheduler="cosine", device="cpu",
    )
    lrs = [row["lr"] for row in rep["history"]]
    assert len(lrs) == 5
    assert rep["lr_scheduler"] == "cosine"
    assert rep["min_lr"] == pytest.approx(1e-5)
    assert rep["max_epochs"] == 5
    assert rep["patience"] == 10
    assert lrs[0] == pytest.approx(1e-3)
    assert all(lrs[i] > lrs[i + 1] for i in range(len(lrs) - 1))
    assert lrs[-1] > 1e-5

    rep_const = training.run_temporal_model(
        tmp_path, samples, tmp_path / "const_out", name="tcn", validation_fold=0, negative_ratio=1.0, seed=0,
        spec=spec, learning_rate=1e-3, min_lr=1e-5, max_epochs=3, patience=10, channels=4, blocks=1, batch_size=2,
        lr_scheduler=None, device="cpu",
    )
    assert rep_const["lr_scheduler"] is None
    assert rep_const["min_lr"] is None
    assert [row["lr"] for row in rep_const["history"]] == [pytest.approx(1e-3)] * 3
