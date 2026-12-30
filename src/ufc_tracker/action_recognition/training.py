"""Manual training entry points for the action-recognition tournament.

Nothing in this module runs at import time.  Every training invocation receives
an explicit output directory and records its fold, sampled IDs and thresholds.
"""

from __future__ import annotations

import json
import pickle
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES, ACTION_SCHEMA_VERSION
from ufc_tracker.action_recognition.features import (
    LEGACY_POSE_DIM, POSE_COORDINATE_DIM, PoseFeatureSpec, build_pose_feature_cache, pack_pose_features, samples_sha256,
)
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import PoseLossSpec, build_torch_model, masked_bce_with_logits
from ufc_tracker.action_recognition.rgb import build_x3d_embeddings
from ufc_tracker.pose.estimator import KEYPOINT_NAMES


@dataclass(frozen=True)
class PoseAugmentation:
    mirror_probability: float = 0.0
    jitter_steps: int = 0
    speed_range: tuple[float, float] = (1.0, 1.0)
    joint_dropout: float = 0.0
    frame_dropout: float = 0.0
    noise_std: float = 0.0

    def __post_init__(self) -> None:
        if any(not 0 <= probability <= 1 for probability in (
            self.mirror_probability, self.joint_dropout, self.frame_dropout,
        )):
            raise ValueError("Augmentation probabilities must be between zero and one")
        if self.jitter_steps < 0 or self.noise_std < 0 or not 0 < self.speed_range[0] <= self.speed_range[1]:
            raise ValueError("Invalid pose jitter, speed range or noise")


_MIRROR_JOINTS = [
    KEYPOINT_NAMES.index("right_" + name[5:]) if name.startswith("left_") else
    KEYPOINT_NAMES.index("left_" + name[6:]) if name.startswith("right_") else index
    for index, name in enumerate(KEYPOINT_NAMES)
]


def augment_pose_batch(
    features: np.ndarray, frame_mask: np.ndarray, velocity_mask: np.ndarray, elapsed: np.ndarray,
    opponent_verified: np.ndarray, config: PoseAugmentation, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform observed joints and regenerate every dependent feature and mask."""
    batch, steps, _ = features.shape
    joints = len(KEYPOINT_NAMES)
    rows = np.arange(batch)[:, None]
    positions = features[..., :POSE_COORDINATE_DIM].reshape(batch, steps, 2, joints, 2)
    confidence_start = 2 * POSE_COORDINATE_DIM
    confidence = features[..., confidence_start:confidence_start + 2 * joints].reshape(batch, steps, 2, joints)
    center = (steps - 1) / 2
    speed = rng.uniform(*config.speed_range, size=(batch, 1)).astype(np.float32)
    offset = rng.integers(-config.jitter_steps, config.jitter_steps + 1, size=(batch, 1))
    indices = np.rint(center + (np.arange(steps) - center) * speed + offset).astype(int)
    in_bounds = (indices >= 0) & (indices < steps)
    indices = indices.clip(0, steps - 1)
    loses_attacker = ~(frame_mask[rows, indices, 0] & in_bounds).any(axis=1)
    indices[loses_attacker] = np.arange(steps)
    in_bounds[loses_attacker] = True
    speed[loses_attacker] = 1

    # A resampled edge is continuous only when every traversed source edge is valid.
    broken_edges = (~velocity_mask).cumsum(axis=1, dtype=np.int16)[rows, indices]
    continuous = np.diff(broken_edges, axis=1, prepend=broken_edges[:, :1]) == 0
    times = elapsed.cumsum(axis=1)[rows, indices]
    elapsed = np.diff(times, axis=1, prepend=times[:, :1]) / speed
    positions = positions[rows, indices]
    confidence = confidence[rows, indices]
    opponent_verified = opponent_verified[rows, indices]
    observed_frames = frame_mask[rows, indices] & in_bounds[..., None]
    frame_keep = rng.random((batch, steps)) >= config.frame_dropout
    # Retain at least one observed attacker frame whenever the input has one.
    missing = ~(observed_frames[..., 0] & frame_keep).any(axis=1)
    frame_keep[missing, observed_frames[missing, :, 0].argmax(axis=1)] = True
    joint_keep = rng.random((batch, 1, 2, joints)) >= config.joint_dropout
    point_mask = (confidence > 0) & joint_keep & observed_frames[..., None] & frame_keep[..., None, None]
    empty = observed_frames[..., 0].any(axis=1) & ~point_mask[..., 0, :].any(axis=(1, 2))
    point_mask[empty, :, 0, :] = (confidence[empty, :, 0] > 0) & (
        observed_frames[empty, :, 0] & frame_keep[empty]
    )[..., None]
    frame_mask = point_mask.any(axis=-1)
    frame_mask[..., 1] &= frame_mask[..., 0]
    point_mask &= frame_mask[..., None]
    opponent_verified &= frame_mask[..., 1]
    mirrored = rng.random(batch) < config.mirror_probability
    positions[mirrored] = positions[mirrored][..., _MIRROR_JOINTS, :]
    positions[mirrored, ..., 0] *= -1
    confidence[mirrored] = confidence[mirrored][..., _MIRROR_JOINTS]
    point_mask[mirrored] = point_mask[mirrored][..., _MIRROR_JOINTS]
    continuous[mirrored] = continuous[mirrored][..., _MIRROR_JOINTS]
    if config.noise_std:
        positions += rng.normal(0, config.noise_std, size=positions.shape).astype(positions.dtype)
    positions[~point_mask] = 0
    confidence[~point_mask] = 0
    velocity_mask = continuous & point_mask & (elapsed > 0)[..., None, None]
    velocity_mask[:, 1:] &= point_mask[:, :-1]
    velocity = np.zeros_like(positions)
    np.divide(positions[:, 1:] - positions[:, :-1], elapsed[:, 1:, None, None, None],
              out=velocity[:, 1:], where=velocity_mask[:, 1:, ..., None])
    return pack_pose_features(
        positions, velocity, confidence, point_mask, frame_mask, velocity_mask, elapsed,
        opponent_verified if features.shape[-1] > LEGACY_POSE_DIM else None,
    ), frame_mask


def read_samples(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def select_pose_samples(
    samples: list[dict[str, Any]], *, split: str, negative_ratio: float, seed: int,
    validation_fold: int | None = None,
) -> list[dict[str, Any]]:
    """Keep all positives and deterministically downsample only confirmed negatives."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation or test")
    filtered = [sample for sample in samples if sample.get("pose_usable", True)]
    if split == "test":
        filtered = [sample for sample in filtered if sample["split"] == "test"]
    elif validation_fold is None:
        raise ValueError("Development selections require validation_fold")
    elif split == "validation":
        filtered = [sample for sample in filtered if sample["split"] == "development" and sample["development_fold"] == validation_fold]
    else:
        filtered = [
            sample for sample in filtered
            if sample["split"] == "development"
            and (sample["development_fold"] is None or sample["development_fold"] != validation_fold)
        ]
    positives = [sample for sample in filtered if sample["sample_type"] == "positive_action"]
    negatives_by_fight: dict[str, list[dict[str, Any]]] = {}
    positives_by_fight: dict[str, int] = {}
    for sample in filtered:
        if sample["sample_type"] == "positive_action":
            positives_by_fight[sample["fight_id"]] = positives_by_fight.get(sample["fight_id"], 0) + 1
        elif sample["sample_type"] == "confirmed_no_strike":
            negatives_by_fight.setdefault(sample["fight_id"], []).append(sample)
    rng = random.Random(seed)
    selected_negatives = []
    for fight_id, candidates in sorted(negatives_by_fight.items()):
        count = min(len(candidates), int(np.ceil(positives_by_fight.get(fight_id, 0) * negative_ratio)))
        selected_negatives.extend(rng.sample(candidates, count))
    output = sorted(positives + selected_negatives, key=lambda sample: sample["sample_id"])
    if not output or not positives:
        raise ValueError(f"No positive pose samples selected for {split}")
    return output


def _load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def _pooled_batch(features: np.ndarray, attacker_mask: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    output = []
    for values, mask, score in zip(features, attacker_mask, coverage, strict=True):
        selected = values[mask.astype(bool)]
        if len(selected) == 0:
            output.append(np.zeros(values.shape[1] * 3 + 1, dtype=np.float32))
        else:
            output.append(np.concatenate((selected.mean(0), selected.std(0), selected.max(0), [score])))
    return np.asarray(output, dtype=np.float32)


def _feature_cache(
    root: Path, samples: list[dict[str, Any]], cache_path: Path, spec: PoseFeatureSpec,
) -> dict[str, np.ndarray]:
    metadata_path = cache_path.with_suffix(".json")
    expected_hash = samples_sha256(samples)
    if cache_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("samples_sha256") == expected_hash and metadata.get("spec") == spec.to_dict():
            return _load_cache(cache_path)
    build_pose_feature_cache(root, samples, cache_path, spec)
    return _load_cache(cache_path)


def pose_training_loader(arrays: dict[str, np.ndarray], count: int, batch_size: int, *, shuffle: bool,
                         include_opponent: bool = False, augmentation_inputs: bool = False) -> DataLoader:
    frame_mask = arrays["frame_mask"][:count]
    dataset = TensorDataset(
        torch.from_numpy(arrays["features"][:count]), torch.from_numpy(frame_mask if include_opponent else frame_mask[..., 0]),
        torch.from_numpy(arrays["target"][:count]), torch.from_numpy(arrays["target_mask"][:count]),
        *(torch.from_numpy(arrays[key][:count]) for key in ("velocity_mask", "elapsed", "opponent_verified")
          if augmentation_inputs),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _fit_classical(
    name: str, values: np.ndarray, targets: np.ndarray, masks: np.ndarray, seed: int, *,
    logistic_c: float = 1.0, logistic_class_weight: str | None = "balanced",
) -> list[Any]:
    models = []
    for class_index, label in enumerate(ACTION_CLASSES):
        known = masks[:, class_index].astype(bool)
        truth = targets[known, class_index].astype(int)
        if known.sum() == 0 or np.unique(truth).size < 2:
            raise ValueError(f"{name}: class {label} lacks both positive and negative training labels")
        if name == "logistic_regression":
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=logistic_c, class_weight=logistic_class_weight, max_iter=2000, random_state=seed,
            ))
        elif name == "extra_trees":
            model = ExtraTreesClassifier(
                n_estimators=400, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=seed,
            )
        else:
            raise ValueError(f"Unsupported classical baseline: {name}")
        model.fit(values[known], truth)
        models.append(model)
    return models


def _classical_probabilities(models: list[Any], values: np.ndarray) -> np.ndarray:
    return np.column_stack([model.predict_proba(values)[:, 1] for model in models])


def run_classical_baseline(
    root: Path, samples: list[dict[str, Any]], output_dir: Path, *, name: str,
    validation_fold: int, negative_ratio: float, seed: int, spec: PoseFeatureSpec,
) -> dict[str, Any]:
    """Train one auditable baseline on a held-out development fight pair."""
    root, output_dir = Path(root), Path(output_dir)
    train = select_pose_samples(samples, split="train", validation_fold=validation_fold, negative_ratio=negative_ratio, seed=seed)
    validation = select_pose_samples(samples, split="validation", validation_fold=validation_fold, negative_ratio=negative_ratio, seed=seed + 1)
    combined = train + validation
    arrays = _feature_cache(root, combined, output_dir / "pose_features.npz", spec)
    values = _pooled_batch(arrays["features"], arrays["frame_mask"][:, :, 0], arrays["pose_coverage"])
    split = len(train)
    models = _fit_classical(name, values[:split], arrays["target"][:split], arrays["target_mask"][:split], seed)
    probabilities = _classical_probabilities(models, values[split:])
    thresholds = optimize_thresholds(arrays["target"][split:], probabilities, arrays["target_mask"][split:])
    metrics = multilabel_metrics(arrays["target"][split:], probabilities, arrays["target_mask"][split:], thresholds)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "candidate.pkl").open("wb") as stream:
        pickle.dump({"schema": "action_classical_candidate_v1", "name": name, "classes": ACTION_CLASSES,
                     "models": models, "thresholds": thresholds.tolist(), "feature_spec": spec.to_dict()}, stream)
    report = {"schema_version": ACTION_SCHEMA_VERSION, "family": name, "validation_fold": validation_fold,
              "train_samples": len(train), "validation_samples": len(validation), "metrics": metrics,
              "sample_ids": {"train": [sample["sample_id"] for sample in train], "validation": [sample["sample_id"] for sample in validation]}}
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_x3d_linear_probe(
    root: Path, samples: list[dict[str, Any]], output_dir: Path, *, validation_fold: int,
    negative_ratio: float, seed: int, spec: PoseFeatureSpec, logistic_c: float = 1.0,
    logistic_class_weight: str | None = "balanced", embeddings_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit only six classical heads over frozen X3D-S attacker-crop embeddings."""
    root, output_dir = Path(root), Path(output_dir)
    train = select_pose_samples(samples, split="train", validation_fold=validation_fold, negative_ratio=negative_ratio, seed=seed)
    validation = select_pose_samples(samples, split="validation", validation_fold=validation_fold, negative_ratio=negative_ratio, seed=seed + 1)
    combined = train + validation
    cache_dir = Path(embeddings_cache_dir) if embeddings_cache_dir is not None else output_dir
    embeddings_path = cache_dir / "x3d_embeddings.npz"
    metadata_path = cache_dir / "x3d_embeddings.json"
    if not embeddings_path.is_file() or not metadata_path.is_file():
        metadata = build_x3d_embeddings(root, combined, embeddings_path, spec)
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if PoseFeatureSpec(**metadata["feature_spec"]) != spec:
            raise ValueError(f"X3D embedding cache uses a different feature specification: {cache_dir}")
    with np.load(embeddings_path, allow_pickle=False) as arrays:
        values, targets, masks = arrays["embeddings"], arrays["target"], arrays["target_mask"]
    ids = metadata["sample_ids"]; index = {sample_id: position for position, sample_id in enumerate(ids)}
    train_indices = [index[sample["sample_id"]] for sample in train if sample["sample_id"] in index]
    validation_indices = [index[sample["sample_id"]] for sample in validation if sample["sample_id"] in index]
    if not train_indices or not validation_indices:
        raise ValueError("X3D cache does not contain both training and validation samples")
    models = _fit_classical(
        "logistic_regression", values[train_indices], targets[train_indices], masks[train_indices], seed,
        logistic_c=logistic_c, logistic_class_weight=logistic_class_weight,
    )
    probabilities = _classical_probabilities(models, values[validation_indices])
    thresholds = optimize_thresholds(targets[validation_indices], probabilities, masks[validation_indices])
    metrics = multilabel_metrics(targets[validation_indices], probabilities, masks[validation_indices], thresholds)
    with (output_dir / "candidate.pkl").open("wb") as stream:
        pickle.dump({"schema": "action_x3d_linear_probe_v1", "classes": ACTION_CLASSES, "models": models,
                     "thresholds": thresholds.tolist(), "feature_spec": spec.to_dict(),
                     "parameters": {"logistic_c": logistic_c, "logistic_class_weight": logistic_class_weight}}, stream)
    report = {"schema_version": ACTION_SCHEMA_VERSION, "family": "x3d_linear_probe", "validation_fold": validation_fold,
              "train_samples": len(train_indices), "validation_samples": len(validation_indices),
              "rgb_crop_excluded": len(combined) - len(ids), "metrics": metrics, "sample_ids": {"train": [ids[i] for i in train_indices], "validation": [ids[i] for i in validation_indices]}}
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _pos_weight(targets: np.ndarray, masks: np.ndarray) -> torch.Tensor:
    weights = []
    for index in range(targets.shape[1]):
        known = masks[:, index].astype(bool)
        positives = float(targets[known, index].sum())
        negatives = float(known.sum() - positives)
        weights.append(min(20.0, negatives / max(positives, 1.0)))
    return torch.tensor(weights, dtype=torch.float32)


def _binary_threshold(targets: np.ndarray, probabilities: np.ndarray) -> tuple[float, dict[str, float]]:
    """Tune an action/no-action gate with deterministic threshold tie-breaking."""
    targets = np.asarray(targets, dtype=bool)
    probabilities = np.asarray(probabilities, dtype=float)
    best = (-1.0, -1.0, -1.0, 0.5)
    for threshold in np.arange(0.05, 0.951, 0.01):
        predicted = probabilities >= threshold
        tp = float(np.logical_and(targets, predicted).sum())
        fp = float(np.logical_and(~targets, predicted).sum())
        fn = float(np.logical_and(targets, ~predicted).sum())
        precision = tp / max(tp + fp, 1.0)
        recall = tp / max(tp + fn, 1.0)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        key = (f1, -abs(float(threshold) - 0.5), -float(threshold), float(threshold))
        if key > best:
            best = key
            selected = (float(threshold), {"precision": precision, "recall": recall, "f1": f1})
    return selected


def _evaluate_hierarchical(
    targets: np.ndarray, probabilities: np.ndarray, masks: np.ndarray,
    action_probabilities: np.ndarray,
) -> tuple[np.ndarray, float, dict[str, float], dict[str, Any], dict[str, Any]]:
    """Select the action gate using final gated technique performance."""
    thresholds = optimize_thresholds(targets, probabilities, masks)
    ungated_metrics = multilabel_metrics(targets, probabilities, masks, thresholds)
    action_targets = targets.max(axis=1).astype(bool)
    choices = []
    for action_threshold in np.arange(0.05, 0.951, 0.01):
        action_predictions = action_probabilities >= action_threshold
        gated = probabilities.copy()
        gated[~action_predictions] = 0.0
        metrics = multilabel_metrics(targets, gated, masks, thresholds)
        true_positive = float(np.logical_and(action_targets, action_predictions).sum())
        false_positive = float(np.logical_and(~action_targets, action_predictions).sum())
        false_negative = float(np.logical_and(action_targets, ~action_predictions).sum())
        precision = true_positive / max(true_positive + false_positive, 1.0)
        recall = true_positive / max(true_positive + false_negative, 1.0)
        action_f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        score = float(metrics["primary_macro_f1"] or 0.0)
        choices.append((score, precision, -abs(float(action_threshold) - 0.5), float(action_threshold),
                        {"precision": precision, "recall": recall, "f1": action_f1}, metrics))
    best = max(choices, key=lambda row: row[:3])
    return thresholds, best[3], best[4], best[5], ungated_metrics


def _hierarchical_loss(
    logits: torch.Tensor, targets: torch.Tensor, target_mask: torch.Tensor,
    technique_weights: torch.Tensor, action_pos_weight: torch.Tensor,
) -> torch.Tensor:
    action_targets = targets.amax(dim=1)
    action_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[:, 0], action_targets, pos_weight=action_pos_weight,
    )
    technique_loss = masked_bce_with_logits(
        logits[:, 1:], targets, target_mask, technique_weights,
    )
    return action_loss + technique_loss


def run_temporal_model(
    root: Path, samples: list[dict[str, Any]], output_dir: Path, *, name: str,
    validation_fold: int, negative_ratio: float, seed: int, spec: PoseFeatureSpec,
    learning_rate: float = 1e-3, weight_decay: float = 1e-4, channels: int = 64,
    blocks: int = 3, dropout: float = 0.2, batch_size: int = 32, max_epochs: int = 50,
    patience: int = 6, lr_scheduler: str | None = None, min_lr: float = 1e-5,
    epoch_callback: Callable[[int, float], None] | None = None,
    feature_cache_dir: Path | None = None,
    loss: dict[str, Any] | None = None, augmentation: dict[str, Any] | None = None,
    compress_biomechanics: bool = False, legacy_pose_input: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train a local temporal pose candidate. Invoked manually from the CLI."""
    if lr_scheduler not in {None, "cosine"}:
        raise ValueError(f"Unsupported lr_scheduler: {lr_scheduler}")
    if lr_scheduler == "cosine":
        if max_epochs < 1:
            raise ValueError("max_epochs must be at least 1 when using lr_scheduler='cosine'")
        if min_lr < 0:
            raise ValueError(f"min_lr cannot be negative: {min_lr}")
        if min_lr > learning_rate:
            raise ValueError(f"min_lr ({min_lr}) cannot exceed learning_rate ({learning_rate})")
    torch.manual_seed(seed); np.random.seed(seed)
    run_device = torch.device(device)
    loss_spec = PoseLossSpec(**(loss or {}))
    augment = PoseAugmentation(**augmentation) if augmentation is not None else None
    augmentation_rng = np.random.default_rng(seed)
    flat_temporal_models = {"tcn", "attentive_tcn", "conformer"}
    if augment is not None and (spec.version != "biomechanics_v1" or name not in flat_temporal_models):
        raise ValueError("Pose augmentation requires biomechanics_v1 and a flat temporal model")
    if name == "hierarchical_tcn" and loss is not None:
        raise ValueError("Use the default loss for hierarchical_tcn")
    # Both pose inputs can share one cache, including the timing used by augmentation.
    input_spec = replace(spec, version="legacy") if legacy_pose_input else spec
    if compress_biomechanics and (input_spec.version != "biomechanics_v1" or name not in flat_temporal_models):
        raise ValueError("Biomechanics compression requires biomechanics_v1 and a flat temporal model")
    root, output_dir = Path(root), Path(output_dir)
    train = select_pose_samples(samples, split="train", validation_fold=validation_fold, negative_ratio=negative_ratio, seed=seed)
    validation = select_pose_samples(samples, split="validation", validation_fold=validation_fold, negative_ratio=negative_ratio, seed=seed + 1)
    combined = train + validation
    cache_dir = output_dir if feature_cache_dir is None else Path(feature_cache_dir)
    arrays = _feature_cache(root, combined, cache_dir / "pose_features.npz", spec)
    if legacy_pose_input:
        arrays["features"] = arrays["features"][..., :LEGACY_POSE_DIM]
    split = len(train)
    feature_dim = int(arrays["features"].shape[-1])
    hierarchical = name == "hierarchical_tcn"
    parameters = {"channels": channels, "blocks": blocks, "dropout": dropout}
    if compress_biomechanics:
        parameters["compress_biomechanics"] = True
    model = build_torch_model(name, feature_dim, len(ACTION_CLASSES) + int(hierarchical), **parameters).to(run_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=min_lr)
        if lr_scheduler == "cosine" else None
    )
    weights = _pos_weight(arrays["target"][:split], arrays["target_mask"][:split]).to(run_device)
    action_targets = arrays["target"][:split].max(axis=1)
    action_positives = float(action_targets.sum())
    action_pos_weight = torch.tensor(
        min(20.0, float(len(action_targets) - action_positives) / max(action_positives, 1.0)),
        dtype=torch.float32, device=run_device,
    )
    include_opponent = spec.version == "biomechanics_v1" and name in flat_temporal_models
    loader = pose_training_loader(
        arrays, split, batch_size, shuffle=True, include_opponent=include_opponent,
        augmentation_inputs=augment is not None,
    )
    validation_mask = arrays["frame_mask"][split:]
    validation_features = torch.from_numpy(arrays["features"][split:]).to(run_device)
    validation_mask = torch.from_numpy(validation_mask if include_opponent else validation_mask[..., 0]).to(run_device)
    best, best_state, stale = -1.0, None, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for features, frame_mask, targets, target_mask, *augment_inputs in loader:
            if augment is not None:
                values, masks = augment_pose_batch(
                    features.numpy(), frame_mask.numpy(), *(value.numpy() for value in augment_inputs),
                    augment, augmentation_rng,
                )
                features, frame_mask = torch.from_numpy(values), torch.from_numpy(masks)
            features = features.to(run_device, non_blocking=True)
            frame_mask = frame_mask.to(run_device, non_blocking=True)
            targets = targets.to(run_device, non_blocking=True)
            target_mask = target_mask.to(run_device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(features, frame_mask)
            loss = (
                _hierarchical_loss(logits, targets, target_mask, weights, action_pos_weight)
                if hierarchical else loss_spec(logits, targets, target_mask, weights)
            )
            loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation_logits = model(validation_features, validation_mask)
            raw_probabilities = torch.sigmoid(validation_logits).cpu().numpy()
            action_probabilities = raw_probabilities[:, 0] if hierarchical else None
            probabilities = raw_probabilities[:, 1:] if hierarchical else raw_probabilities
        if hierarchical:
            thresholds, action_threshold, action_metrics, metrics, ungated_metrics = _evaluate_hierarchical(
                arrays["target"][split:], probabilities, arrays["target_mask"][split:], action_probabilities,
            )
            technique_score = metrics["primary_macro_f1"] if metrics["primary_macro_f1"] is not None else -1.0
            score = technique_score
        else:
            thresholds = optimize_thresholds(arrays["target"][split:], probabilities, arrays["target_mask"][split:])
            metrics = multilabel_metrics(arrays["target"][split:], probabilities, arrays["target_mask"][split:], thresholds)
            technique_score = metrics["primary_macro_f1"] if metrics["primary_macro_f1"] is not None else -1.0
            action_threshold, action_metrics, ungated_metrics, score = None, None, None, technique_score
        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "lr": current_lr,
                        "primary_macro_f1": technique_score,
                        "action_f1": None if action_metrics is None else action_metrics["f1"], "selection_score": score})
        if epoch_callback is not None:
            epoch_callback(epoch, score)
        if score > best:
            best, best_state, stale = score, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
        if scheduler is not None:
            scheduler.step()
    if best_state is None:
        raise RuntimeError("Temporal training did not produce a candidate")
    model.load_state_dict({key: value.to(run_device) for key, value in best_state.items()}); model.eval()
    with torch.no_grad():
        raw_probabilities = torch.sigmoid(model(validation_features, validation_mask)).cpu().numpy()
    action_probabilities = raw_probabilities[:, 0] if hierarchical else None
    probabilities = raw_probabilities[:, 1:] if hierarchical else raw_probabilities
    if hierarchical:
        thresholds, action_threshold, action_metrics, metrics, ungated_metrics = _evaluate_hierarchical(
            arrays["target"][split:], probabilities, arrays["target_mask"][split:], action_probabilities,
        )
        selection_score = float(metrics["primary_macro_f1"] or 0.0)
    else:
        thresholds = optimize_thresholds(arrays["target"][split:], probabilities, arrays["target_mask"][split:])
        metrics = multilabel_metrics(arrays["target"][split:], probabilities, arrays["target_mask"][split:], thresholds)
        action_threshold, action_metrics = None, None
        ungated_metrics = None
        selection_score = float(metrics["primary_macro_f1"] or 0.0)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": "action_temporal_candidate_v2" if hierarchical else "action_temporal_candidate_v1", "name": name, "classes": ACTION_CLASSES,
                "feature_dim": feature_dim, "feature_spec": input_spec.to_dict(), "parameters": parameters,
                "thresholds": thresholds.tolist(), "action_threshold": action_threshold,
                "state_dict": best_state}, output_dir / "candidate.pt")
    report = {"schema_version": ACTION_SCHEMA_VERSION, "family": name, "validation_fold": validation_fold, "seed": seed,
              "train_samples": len(train), "validation_samples": len(validation), "epochs_completed": len(history),
              "learning_rate": learning_rate, "weight_decay": weight_decay,
              "lr_scheduler": lr_scheduler, "min_lr": min_lr if lr_scheduler is not None else None,
              "max_epochs": max_epochs, "patience": patience,
              "history": history, "metrics": metrics, "ungated_metrics": ungated_metrics,
              "action_metrics": action_metrics,
              "action_threshold": action_threshold, "selection_score": selection_score,
              "feature_spec": input_spec.to_dict(), "model_parameters": parameters, "loss": asdict(loss_spec),
              "augmentation": asdict(augment) if augment is not None else None,
              "sample_ids": {"train": [sample["sample_id"] for sample in train], "validation": [sample["sample_id"] for sample in validation]}}
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_pose_experiment(config_path: Path, run: str, *, root: Path, fold: int = 0) -> dict[str, Any]:
    """Run one named pose ablation from its YAML without altering the tournament CLI."""
    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["schema_version"] != "pose_experiment_v1" or run not in config["runs"]:
        raise ValueError(f"Unknown pose experiment: {run}")
    output_root = root / config["output_root"]
    run_directory = run if fold == 0 else f"{run}_fold{fold}"
    return run_temporal_model(
        root, read_samples(root / config["dataset_root"] / "samples.jsonl"), output_root / run_directory,
        validation_fold=fold, negative_ratio=config["negative_to_positive_ratio"], seed=config["seed"],
        spec=PoseFeatureSpec(**config["feature_extraction"]), feature_cache_dir=output_root / f"fold{fold}_features",
        epoch_callback=lambda epoch, score: print(f"Epoch {epoch}: primary_macro_f1={score:.4f}", flush=True),
        **config["training"], **config["runs"][run],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a named pose experiment.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    result = run_pose_experiment(args.config, args.run, root=Path(__file__).resolve().parents[3], fold=args.fold)
    print(json.dumps(result["metrics"], indent=2))
