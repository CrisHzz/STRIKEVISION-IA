"""Unit tests for artifact-filtering helpers in scripts/annotation/mine_hard_negatives.py."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts/annotation/mine_hard_negatives.py"
_SPEC = importlib.util.spec_from_file_location("mine_hard_negatives", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
mhn = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mhn)


def _pose_row(fi: int, fid: str = "1", cx: float = 200.0, cy: float = 200.0, scale: float = 100.0, lw_dx: float = 0.0) -> dict:
    half_w = scale * 0.5
    half_h = scale * 0.5
    return {
        "frame_index": fi,
        "fighter_id": fid,
        "visible": True,
        "keypoints": {
            "left_shoulder": {"x": cx - half_w, "y": cy - half_h, "visibility": 0.99},
            "right_shoulder": {"x": cx + half_w, "y": cy - half_h, "visibility": 0.99},
            "left_hip": {"x": cx - half_w, "y": cy + half_h, "visibility": 0.99},
            "right_hip": {"x": cx + half_w, "y": cy + half_h, "visibility": 0.99},
            "left_wrist": {"x": cx - half_w + lw_dx, "y": cy, "visibility": 0.99},
            "right_wrist": {"x": cx + half_w, "y": cy, "visibility": 0.99},
            "left_ankle": {"x": cx - half_w, "y": cy + scale, "visibility": 0.99},
            "right_ankle": {"x": cx + half_w, "y": cy + scale, "visibility": 0.99},
        },
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_torso_scale_and_center() -> None:
    scale, center = mhn._torso_scale_and_center({})
    assert scale == 0.0
    assert center is None

    pts = {
        "left_shoulder": (100.0, 100.0),
        "right_shoulder": (200.0, 100.0),
        "left_hip": (100.0, 200.0),
        "right_hip": (200.0, 200.0),
    }
    scale, center = mhn._torso_scale_and_center(pts)
    assert scale == 100.0
    assert center == (150.0, 150.0)


def test_robust_window_score_resists_single_spike() -> None:
    assert mhn._robust_window_score([]) == 0.0
    vals = [0.1] * 19 + [1.5]
    score = mhn._robust_window_score(vals)
    # p90 index is 17 -> value 0.1; mean is 0.17 -> score is 0.55*0.1 + 0.45*0.17 = 0.1315
    assert abs(score - (0.55 * 0.1 + 0.45 * (sum(vals) / len(vals)))) < 1e-6
    assert score < 0.2


def test_load_frame_speeds_and_cuts_detects_artifacts(tmp_path: Path) -> None:
    rows = [
        _pose_row(0, scale=100.0, cx=200.0, lw_dx=0.0),
        _pose_row(1, scale=100.0, cx=200.0, lw_dx=20.0),   # normal speed 0.2
        _pose_row(2, scale=10.0, cx=200.0, lw_dx=20.0),    # collapsed torso scale -> cut
        _pose_row(3, scale=100.0, cx=200.0, lw_dx=20.0),   # reset prev_state
        _pose_row(4, scale=220.0, cx=200.0, lw_dx=20.0),   # scale ratio 2.2 > 1.8 -> cut
        _pose_row(5, scale=220.0, cx=600.0, lw_dx=20.0),   # torso jump 400/220=1.81 > 0.65 -> cut
        _pose_row(6, scale=100.0, cx=200.0, lw_dx=0.0),    # scale ratio 2.2 -> cut
        _pose_row(7, scale=100.0, cx=200.0, lw_dx=200.0),  # limb step 2.0 > 1.6 -> cut
    ]
    pose_path = tmp_path / "pose.jsonl"
    _write_jsonl(pose_path, rows)

    speeds, cuts, max_frame = mhn._load_frame_speeds_and_cuts(pose_path)
    assert max_frame == 7
    assert {2, 4, 5, 6, 7}.issubset(cuts)
    assert 1 in speeds["1"]
    assert abs(speeds["1"][1] - 0.2) < 1e-6
    for fi in (2, 4, 5, 6, 7):
        assert fi not in speeds["1"]


def test_load_wrong_person_frames(tmp_path: Path) -> None:
    assert mhn._load_wrong_person_frames(None) == set()
    assert mhn._load_wrong_person_frames(tmp_path / "missing.json") == set()

    id_path = tmp_path / "identity_decisions.json"
    id_path.write_text(json.dumps({
        "frames": [
            {"frame_index": 10, "fighters": {"1": {"status": "ok"}, "2": {"status": "ok"}}},
            {"frame_index": 20, "fighters": {"1": {"status": "wrong_person"}, "2": {"status": "ok"}}},
            {"frame_index": 30, "fighters": {"1": {"status": "ok"}, "2": {"status": "wrong_person"}}},
        ]
    }), encoding="utf-8")
    assert mhn._load_wrong_person_frames(id_path) == {20, 30}


def test_mine_round_candidates_blocks_cuts_edges_and_wrong_person(tmp_path: Path) -> None:
    frame_count = 400
    rows = []
    for fi in range(frame_count):
        # Oscillating left wrist motion so normal frames have steady speed ~0.3
        dx = 30.0 if (fi % 2 == 1) else 0.0
        rows.append(_pose_row(fi, fid="1", scale=100.0, cx=200.0, lw_dx=dx))
    # Inject a teleport cut at frame 200
    rows[200] = _pose_row(200, fid="1", scale=100.0, cx=500.0, lw_dx=0.0)

    pose_path = tmp_path / "pose.jsonl"
    _write_jsonl(pose_path, rows)

    ann_path = tmp_path / "sample_round.json"
    ann_path.write_text(json.dumps({
        "frame_count": frame_count,
        "actions": [{"start_frame": 100, "end_frame": 110}],
        "ambiguous": [{"start_frame": 280, "end_frame": 290}],
    }), encoding="utf-8")

    id_path = tmp_path / "identity_decisions.json"
    id_path.write_text(json.dumps({
        "frames": [{"frame_index": 240, "fighters": {"1": {"status": "wrong_person"}}}]
    }), encoding="utf-8")

    records, stats = mhn.mine_round_candidates(
        ann_path=ann_path,
        pose_path=pose_path,
        fight_id="test_fight",
        category="test",
        budget=50,
        identity_decisions_path=id_path,
        start_skip_frames=40,
        end_skip_frames=40,
        margin_frames=10,
    )
    assert stats["cut_frames_detected"] >= 1
    assert stats["wrong_person_frames_blocked"] == 1
    assert records
    for r in records:
        sf, ef = r["start_frame"], r["end_frame"]
        assert sf >= 40 and ef < frame_count - 40
        # Must not overlap action+margin [90,120], cut+guard [198,202], wrong_person [240], ambiguous+margin [270,300]
        assert ef < 90 or sf > 120
        assert ef < 198 or sf > 202
        assert not (sf <= 240 <= ef)
        assert ef < 270 or sf > 300
        assert r["motion_score"] <= mhn.MAX_WINDOW_MOTION_SCORE
