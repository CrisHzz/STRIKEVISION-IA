"""Pose-sequence features for action recognition without invented observations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ufc_tracker.action_recognition.contracts import canonical_fighter_id
from ufc_tracker.pose.estimator import KEYPOINT_NAMES


@dataclass(frozen=True)
class PoseFeatureSpec:
    """Temporal context is expressed in seconds so mixed source FPS remains valid."""

    steps: int = 32
    context_seconds: float = 0.8
    version: str = "legacy"

    def __post_init__(self) -> None:
        if self.steps < 2:
            raise ValueError("Pose feature extraction requires at least two steps")
        if self.context_seconds < 0:
            raise ValueError("Context seconds cannot be negative")
        if self.version not in {"legacy", "biomechanics_v1"}:
            raise ValueError(f"Unsupported pose feature version: {self.version}")

    def to_dict(self) -> dict[str, Any]:
        """Preserve the serialized layout used by legacy checkpoints and caches."""
        result = asdict(self)
        if self.version == "legacy":
            del result["version"]
        return result


_JOINT = {name: index for index, name in enumerate(KEYPOINT_NAMES)}
POSE_COORDINATE_DIM = len(KEYPOINT_NAMES) * 4
LEGACY_POSE_DIM = POSE_COORDINATE_DIM * 3 + 2
_EFFECTORS = [_JOINT[f"{side}_{joint}"] for joint in ("wrist", "ankle") for side in ("left", "right")]
_ZONES = tuple(
    [_JOINT[name] for name in zone] for zone in (
        ("nose", "left_ear", "right_ear"),
        ("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
        ("left_knee", "right_knee", "left_ankle", "right_ankle"),
        ("left_wrist", "right_wrist"),
    )
)


def pack_pose_features(
    positions: np.ndarray, velocity: np.ndarray, confidence: np.ndarray,
    point_mask: np.ndarray, frame_mask: np.ndarray, velocity_mask: np.ndarray,
    elapsed: np.ndarray, opponent_verified: np.ndarray | None = None,
) -> np.ndarray:
    """Pack pose data with optional biomechanics. Leading dimensions end in time."""
    shape = frame_mask.shape[:-1]
    columns = [positions, velocity, confidence, point_mask, frame_mask]
    if opponent_verified is not None:
        columns.extend(_biomechanics(positions, velocity, point_mask, velocity_mask, elapsed, opponent_verified))
    return np.concatenate([value.reshape(*shape, -1) for value in columns], axis=-1, dtype=np.float32)


def _biomechanics(
    positions: np.ndarray, velocity: np.ndarray, point_mask: np.ndarray,
    velocity_mask: np.ndarray, elapsed: np.ndarray, opponent_verified: np.ndarray,
) -> list[np.ndarray]:
    attacker, rival = positions[..., 0, :, :], positions[..., 1, :, :]
    present = point_mask[..., 0, :]
    effector = attacker[..., _EFFECTORS, :]
    effector_valid = present[..., _EFFECTORS]
    motion = velocity_mask[..., 0, _EFFECTORS]
    distances, closing = [], []
    for zone in _ZONES:
        visible = point_mask[..., 1, zone] & opponent_verified[..., None]
        centroid = (rival[..., zone, :] * visible[..., None]).sum(axis=-2) / visible.sum(axis=-1, keepdims=True).clip(1)
        valid = effector_valid & visible.any(axis=-1)[..., None]
        distance = np.linalg.norm(effector - centroid[..., None, :], axis=-1)
        consistent = (visible[..., 1:, :] == visible[..., :-1, :]).all(axis=-1)
        continuous = (velocity_mask[..., 1:, 1, zone] | ~visible[..., 1:, :]).all(axis=-1)
        edge = valid[..., 1:, :] & valid[..., :-1, :] & motion[..., 1:, :] & (consistent & continuous)[..., None]
        speed = np.zeros_like(distance)
        np.divide(distance[..., :-1, :] - distance[..., 1:, :], elapsed[..., 1:, None],
                  out=speed[..., 1:, :], where=edge)
        distances.append(np.where(valid, distance, 0))
        closing.append(speed)

    angles = []
    for chain in (("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle")):
        for side in ("left", "right"):
            first, middle, last = [_JOINT[f"{side}_{joint}"] for joint in chain]
            upper = attacker[..., first, :] - attacker[..., middle, :]
            lower = attacker[..., last, :] - attacker[..., middle, :]
            norm = np.linalg.norm(upper, axis=-1) * np.linalg.norm(lower, axis=-1)
            valid = present[..., [first, middle, last]].all(axis=-1) & (norm > 1e-6)
            cosine = np.divide((upper * lower).sum(axis=-1), norm, out=np.zeros_like(norm), where=valid)
            angles.append(np.where(valid, np.arccos(cosine.clip(-1, 1)) / np.pi, 0)[..., None])

    speeds = velocity[..., 0, _EFFECTORS, :]
    acceleration = np.zeros_like(speeds)
    mean_elapsed = (elapsed[..., 2:] + elapsed[..., 1:-1]) / 2
    np.divide(speeds[..., 2:, :, :] - speeds[..., 1:-1, :, :], mean_elapsed[..., None, None],
              out=acceleration[..., 2:, :, :], where=(motion[..., 2:, :] & motion[..., 1:-1, :])[..., None])
    heights, axes, widths, midpoints, paired = [], [], [], [], []
    for joint in ("shoulder", "hip"):
        left, right = _JOINT[f"left_{joint}"], _JOINT[f"right_{joint}"]
        valid = present[..., left] & present[..., right]
        midpoint = (attacker[..., left, :] + attacker[..., right, :]) / 2
        axis = attacker[..., right, :] - attacker[..., left, :]
        width = np.linalg.norm(axis, axis=-1)
        heights.append(np.where(valid[..., None] & effector_valid, midpoint[..., 1, None] - effector[..., 1], 0))
        axes.append(np.divide(axis, width[..., None], out=np.zeros_like(axis),
                              where=(valid & (width > 1e-6))[..., None]))
        widths.append(width)
        midpoints.append(midpoint)
        paired.append(valid)
    torso_length = np.linalg.norm(midpoints[0] - midpoints[1], axis=-1)
    valid_width = paired[0] & paired[1] & (torso_length > 1e-6)
    relative_widths = [
        np.divide(width, torso_length, out=np.zeros_like(width), where=valid_width)[..., None] for width in widths
    ]
    return [
        opponent_verified[..., None], *distances, *closing, *angles, acceleration,
        *heights, *axes, *relative_widths,
    ]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _point(record: dict[str, Any], joint: str) -> tuple[float, float, float] | None:
    point = record.get("keypoints", {}).get(joint)
    if point is None or len(point) != 3:
        return None
    x, y, confidence = (float(value) for value in point)
    if not np.isfinite((x, y, confidence)).all() or not 0 < confidence <= 1:
        return None
    return x, y, confidence


def _origin_and_scale(record: dict[str, Any]) -> tuple[np.ndarray, float] | None:
    """Use the attacker's own body frame; missing joints never receive substitutes."""
    pairs = (("left_hip", "right_hip"), ("left_shoulder", "right_shoulder"))
    for left_name, right_name in pairs:
        left, right = _point(record, left_name), _point(record, right_name)
        if left is not None and right is not None:
            left_xy, right_xy = np.asarray(left[:2]), np.asarray(right[:2])
            scale = float(np.linalg.norm(right_xy - left_xy))
            if scale > 1e-6:
                return (left_xy + right_xy) / 2, scale
    return None


def _record_index(records: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    indexed: dict[tuple[int, str], dict[str, Any]] = {}
    for record in records:
        fighter = canonical_fighter_id(record.get("fighter_id"))
        if fighter is None:
            continue
        key = int(record["frame_index"]), fighter
        if key in indexed:
            raise ValueError(f"Duplicate pose record after fighter-ID normalization: {key}")
        indexed[key] = record
    return indexed


def extract_pose_sequence(
    sample: dict[str, Any], records: list[dict[str, Any]], spec: PoseFeatureSpec = PoseFeatureSpec(),
    *, audited_velocity_edges: dict[int, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Create a fixed-length attacker-first sequence with explicit validity masks.

    No coordinates are interpolated.  A frame without a valid attacker body
    frame is represented with zero-valued features and zero masks, allowing
    the caller to abstain or use RGB instead.
    """
    return _extract_indexed_sequence(sample, _record_index(records), spec, audited_velocity_edges)


def _extract_indexed_sequence(
    sample: dict[str, Any], index: dict[tuple[int, str], dict[str, Any]], spec: PoseFeatureSpec,
    audited_velocity_edges: dict[int, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    fps = float(sample["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Sample FPS must be finite and positive")
    attacker = canonical_fighter_id(sample["attacker"])
    if attacker is None:
        raise ValueError("Pose sequence requires a known attacker ID")
    opponent = "2" if attacker == "1" else "1"
    start, end = int(sample["start_frame"]), int(sample["end_frame"])
    if start < 0 or end < start:
        raise ValueError("Invalid sample frame interval")
    margin = int(round(spec.context_seconds * fps / 2))
    window_start, window_end = max(0, start - margin), end + margin
    frame_indices = np.rint(np.linspace(window_start, window_end, spec.steps)).astype(np.int64)
    joints = len(KEYPOINT_NAMES)
    positions = np.zeros((spec.steps, 2, joints, 2), dtype=np.float32)
    confidence = np.zeros((spec.steps, 2, joints), dtype=np.float32)
    point_mask = np.zeros((spec.steps, 2, joints), dtype=bool)
    frame_mask = np.zeros((spec.steps, 2), dtype=bool)
    track_ids = np.full((spec.steps, 2), -1, dtype=np.int64)
    opponent_verified = np.zeros(spec.steps, dtype=bool)

    for index_position, frame_index in enumerate(frame_indices):
        attacker_record = index.get((int(frame_index), attacker))
        if not sample.get("pose_usable", True) or attacker_record is None:
            continue
        if not attacker_record.get("visible") or not attacker_record.get("pose_valid"):
            continue
        body_frame = _origin_and_scale(attacker_record)
        if body_frame is None:
            continue
        origin, scale = body_frame
        for fighter_position, fighter in enumerate((attacker, opponent)):
            record = index.get((int(frame_index), fighter))
            if record is None or not record.get("visible") or not record.get("pose_valid"):
                continue
            frame_mask[index_position, fighter_position] = True
            if fighter_position == 1:
                opponent_verified[index_position] = record.get("identity_verified") is True
            track_ids[index_position, fighter_position] = int(record.get("track_id", -1))
            for joint_position, joint in enumerate(KEYPOINT_NAMES):
                point = _point(record, joint)
                if point is None:
                    continue
                positions[index_position, fighter_position, joint_position] = (
                    np.asarray(point[:2], dtype=np.float32) - origin
                ) / scale
                confidence[index_position, fighter_position, joint_position] = point[2]
                point_mask[index_position, fighter_position, joint_position] = True

    velocity = np.zeros_like(positions)
    velocity_mask = np.zeros_like(point_mask)
    for time_index in range(1, spec.steps):
        elapsed_frames = int(frame_indices[time_index] - frame_indices[time_index - 1])
        if elapsed_frames <= 0:
            continue
        continuous = track_ids[time_index] == track_ids[time_index - 1]
        valid = point_mask[time_index] & point_mask[time_index - 1] & continuous[:, None]
        if audited_velocity_edges is not None:
            for frame in range(int(frame_indices[time_index - 1]) + 1, int(frame_indices[time_index]) + 1):
                edge = audited_velocity_edges.get(frame)
                body = index.get((frame, attacker))
                if edge is None or body is None or _origin_and_scale(body) is None:
                    valid[:] = False
                    break
                valid &= edge
        velocity[time_index][valid] = (
            positions[time_index][valid] - positions[time_index - 1][valid]
        ) / (elapsed_frames / fps)
        velocity_mask[time_index] = valid

    elapsed = np.diff(frame_indices, prepend=frame_indices[0]).astype(np.float32) / fps
    biomechanics = spec.version == "biomechanics_v1"
    values = pack_pose_features(positions, velocity, confidence, point_mask, frame_mask, velocity_mask,
                                elapsed, opponent_verified if biomechanics else None)
    return {
        "features": values,
        "frame_indices": frame_indices,
        "point_mask": point_mask,
        "velocity_mask": velocity_mask,
        "frame_mask": frame_mask,
        "pose_coverage": np.asarray(point_mask[:, 0].mean(), dtype=np.float32),
        "attacker_id": np.asarray(int(attacker), dtype=np.int8),
        **({"elapsed": elapsed, "opponent_verified": opponent_verified} if biomechanics else {}),
    }


def pooled_pose_features(sequence: dict[str, np.ndarray]) -> np.ndarray:
    """A compact deterministic baseline representation from a pose sequence."""
    values = sequence["features"].astype(np.float32)
    valid = sequence["frame_mask"][:, 0]
    if not valid.any():
        return np.zeros(values.shape[1] * 3 + 1, dtype=np.float32)
    selected = values[valid]
    return np.concatenate((selected.mean(axis=0), selected.std(axis=0), selected.max(axis=0), sequence["pose_coverage"].reshape(1)))


def samples_sha256(samples: list[dict[str, Any]]) -> str:
    payload = "\n".join(json.dumps(sample, sort_keys=True, separators=(",", ":")) for sample in samples)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _checked_source(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Audited pose source changed: {path}")


class AuditedPose:
    """Read one round of attacker-first masks with physical fighter IDs."""

    def __init__(self, root: Path, sample: dict[str, Any]):
        pose = root / sample["pose_path"]
        masks = root / sample["pose_masks_path"]
        _checked_source(pose, sample["pose_sha256"])
        _checked_source(masks, sample["pose_masks_sha256"])
        self.rows = {
            number: json.loads(line)
            for number, line in enumerate(pose.read_text(encoding="utf-8-sig").splitlines(), 1)
            if line.strip()
        }
        with np.load(masks, allow_pickle=False) as archive:
            self.frames = archive["frame_indices"]
            self.references = archive["pose_line_1based"]
            self.identity_verified = archive["identity_verified_mask"] if "identity_verified_mask" in archive else self.references >= 0
            self.coordinates = archive["coordinates_px"]
            self.confidence = archive["confidence"]
            self.edges = archive["velocity_mask"]
            action_ids = archive["action_ids"].tolist()
            if (not np.array_equal(archive["point_mask"], self.confidence > 0)
                    or not np.isfinite(self.coordinates).all() or not np.isfinite(self.confidence).all()
                    or len(set(action_ids)) != len(action_ids)):
                raise ValueError(f"Invalid audited pose masks: {masks}")
        self.by_action = {action_id: index for index, action_id in enumerate(action_ids)}

    def sequence(self, sample: dict[str, Any], spec: PoseFeatureSpec) -> dict[str, np.ndarray]:
        index = self.by_action[sample["pose_action_id"]]
        frames = self.frames[index]
        start, end = sample["pose_review_window"]
        if frames[frames >= 0].tolist() != list(range(start, end + 1)):
            raise ValueError(f"Audited pose window mismatch: {sample['sample_id']}")
        attacker = sample["attacker"]
        fighters = (attacker, "2" if attacker == "1" else "1")
        records = []
        edges = {}
        for offset, frame in enumerate(frames[:end - start + 1]):
            frame = int(frame)
            edges[frame] = self.edges[index, offset]
            for slot, fighter in enumerate(fighters):
                line = self.references[index, offset, slot]
                scores = self.confidence[index, offset, slot]
                if line < 0:
                    if scores.any():
                        raise ValueError(f"Masked pose without source row at frame {frame}")
                    continue
                row = self.rows[line]
                if row["frame_index"] != frame or not row["visible"] or row["track_id"] < 0:
                    raise ValueError(f"Invalid pose source row {line} for frame {frame}")
                joints = {
                    name: [*self.coordinates[index, offset, slot, joint].tolist(), float(scores[joint])]
                    for joint, name in enumerate(KEYPOINT_NAMES) if scores[joint] > 0
                }
                records.append({
                    **row, "fighter_id": fighter, "keypoints": joints, "pose_valid": bool(joints),
                    "identity_verified": bool(self.identity_verified[index, offset, slot]),
                })
        return extract_pose_sequence(sample, records, spec, audited_velocity_edges=edges)


def has_active_attacker(sample: dict[str, Any], sequence: dict[str, np.ndarray]) -> bool:
    frames = sequence["frame_indices"]
    active = (frames >= sample["start_frame"]) & (frames <= sample["end_frame"])
    return bool(sequence["frame_mask"][active, 0].any())


def build_pose_feature_cache(
    root: Path,
    samples: list[dict[str, Any]],
    destination: Path,
    spec: PoseFeatureSpec = PoseFeatureSpec(),
) -> dict[str, Any]:
    """Extract a selected sample set once and save its hashes and masks beside it."""
    root, destination = Path(root), Path(destination)
    by_pose: dict[tuple, list[tuple[int, dict[str, Any]]]] = {}
    for position, sample in enumerate(samples):
        key = tuple(sample.get(field, "") for field in (
            "pose_path", "pose_sha256", "pose_masks_path", "pose_masks_sha256",
        ))
        by_pose.setdefault(key, []).append((position, sample))
    sequences: list[tuple[dict[str, Any], dict[str, np.ndarray]] | None] = [None] * len(samples)
    for (pose_path, _, masks_path, _), grouped_samples in sorted(by_pose.items()):
        if masks_path:
            audited = AuditedPose(root, grouped_samples[0][1])
            for position, sample in grouped_samples:
                sequence = audited.sequence(sample, spec)
                if not has_active_attacker(sample, sequence):
                    raise ValueError(f"No usable attacker pose during {sample['sample_id']}")
                sequences[position] = (sample, sequence)
            continue
        index = _record_index(_jsonl(root / pose_path))
        for position, sample in grouped_samples:
            sequences[position] = (sample, _extract_indexed_sequence(sample, index, spec))
    if not sequences:
        raise ValueError("No samples selected for pose feature cache")
    if any(sequence is None for sequence in sequences):
        raise RuntimeError("Pose feature cache did not preserve every requested sample")
    ordered_sequences = [sequence for sequence in sequences if sequence is not None]
    arrays = {
        "features": np.stack([sequence["features"] for _, sequence in ordered_sequences]),
        "frame_indices": np.stack([sequence["frame_indices"] for _, sequence in ordered_sequences]),
        "frame_mask": np.stack([sequence["frame_mask"] for _, sequence in ordered_sequences]),
        "point_mask": np.stack([sequence["point_mask"] for _, sequence in ordered_sequences]),
        "velocity_mask": np.stack([sequence["velocity_mask"] for _, sequence in ordered_sequences]),
        "pose_coverage": np.asarray([sequence["pose_coverage"] for _, sequence in ordered_sequences]),
        "target": np.asarray([sample["target"] for sample, _ in ordered_sequences], dtype=np.float32),
        "target_mask": np.asarray([sample["target_mask"] for sample, _ in ordered_sequences], dtype=bool),
    }
    if spec.version == "biomechanics_v1":
        for field in ("elapsed", "opponent_verified"):
            arrays[field] = np.stack([sequence[field] for _, sequence in ordered_sequences])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    metadata = {
        "schema_version": "pose_feature_cache_v1", "samples_sha256": samples_sha256(samples),
        "sample_ids": [sample["sample_id"] for sample, _ in ordered_sequences], "spec": spec.to_dict(),
        "shape": list(arrays["features"].shape), "feature_dim": int(arrays["features"].shape[-1]),
        "pose_coverage_mean": float(arrays["pose_coverage"].mean()),
    }
    metadata_path = destination.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
