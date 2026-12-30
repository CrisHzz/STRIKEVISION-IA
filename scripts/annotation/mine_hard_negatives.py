"""Mine high-velocity hard no_strike intervals outside annotated actions/ambiguous ranges.

Writes:
  - data/annotations/hard_negatives_v6/hard_no_strike_candidates.jsonl
  - data/processed/datasets/action_recognition_v6/{samples.jsonl,manifest.json,audit_records.jsonl}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
ALPHA_DS = ROOT / "data/processed/datasets/action_recognition_v6_alpha"
V6_DS = ROOT / "data/processed/datasets/action_recognition_v6"
OUT_NEG_DIR = ROOT / "data/annotations/hard_negatives_v6"
V6_CONFIG = ROOT / "configs/models/action_recognition_v6.yaml"
ALPHA_CONFIG = ROOT / "configs/models/action_recognition_v6_alpha.yaml"

LIMB_KEYS = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
TORSO_KEYS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
MARGIN_FRAMES = 15
WINDOW_HALF = 12  # ~24 frames (~0.8s @ 30fps)
MAX_PER_FIGHT_RATIO = 1.5
MIN_WINDOW_GAP = 24
MIN_VISIBLE_FRAMES = 16
ROUND_START_SKIP_FRAMES = 150  # ~5s @ 30fps: skip intros, camera cuts, cornermen
ROUND_END_SKIP_FRAMES = 90  # ~3s @ 30fps: skip bell, celebration, cornermen
MIN_TORSO_SCALE_PX = 25.0
MAX_LIMB_STEP_SPEED = 1.6  # normalized by torso scale per frame
MAX_TORSO_CENTER_JUMP = 0.65  # normalized by torso scale per frame
MAX_SCALE_CHANGE_RATIO = 1.8
MAX_WINDOW_MOTION_SCORE = 1.6
CUT_GUARD_FRAMES = 2


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _point_xy(kp: dict | list) -> tuple[float, float] | None:
    if isinstance(kp, dict):
        x, y = kp.get("x"), kp.get("y")
        vis = kp.get("visibility", kp.get("score", 1.0))
        if x is None or y is None or vis is None or float(vis) < 0.35:
            return None
        return float(x), float(y)
    if isinstance(kp, (list, tuple)) and len(kp) >= 2:
        vis = float(kp[2]) if len(kp) >= 3 else 1.0
        if vis < 0.35:
            return None
        return float(kp[0]), float(kp[1])
    return None


def _torso_scale_and_center(pts: dict[str, tuple[float, float]]) -> tuple[float, tuple[float, float] | None]:
    ls, rs = pts.get("left_shoulder"), pts.get("right_shoulder")
    lh, rh = pts.get("left_hip"), pts.get("right_hip")
    scale = 0.0
    if ls and lh:
        scale = max(scale, math.hypot(ls[0] - lh[0], ls[1] - lh[1]))
    if rs and rh:
        scale = max(scale, math.hypot(rs[0] - rh[0], rs[1] - rh[1]))
    if ls and rs:
        scale = max(scale, math.hypot(ls[0] - rs[0], ls[1] - rs[1]))
    torso_pts = [p for p in (ls, rs, lh, rh) if p is not None]
    if not torso_pts:
        return scale, None
    cx = sum(p[0] for p in torso_pts) / len(torso_pts)
    cy = sum(p[1] for p in torso_pts) / len(torso_pts)
    return scale, (cx, cy)


def _load_frame_speeds_and_cuts(pose_path: Path) -> tuple[dict[str, dict[int, float]], set[int], int]:
    """Return (per-fighter frame speeds, cut/teleport frame indices, max_frame).

    Flags frames as cut/teleport artifacts when:
      - torso scale collapses below MIN_TORSO_SCALE_PX
      - torso scale jumps by > MAX_SCALE_CHANGE_RATIO across 1..3 frames
      - torso center jumps by > MAX_TORSO_CENTER_JUMP * max_scale per frame
      - any limb jumps by > MAX_LIMB_STEP_SPEED * scale per frame
    """
    prev_state: dict[str, tuple[int, dict[str, tuple[float, float]], float, tuple[float, float] | None]] = {}
    speeds: dict[str, dict[int, float]] = {}
    cut_frames: set[int] = set()
    max_frame = 0
    with pose_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("visible", True):
                continue
            fi = int(row["frame_index"])
            if fi > max_frame:
                max_frame = fi
            fid = str(row.get("fighter_id", "1"))
            kps = row.get("keypoints") or {}
            if not isinstance(kps, dict):
                continue
            pts: dict[str, tuple[float, float]] = {}
            for key in LIMB_KEYS + TORSO_KEYS:
                if key in kps:
                    p = _point_xy(kps[key])
                    if p is not None:
                        pts[key] = p
            scale, center = _torso_scale_and_center(pts)
            if scale < MIN_TORSO_SCALE_PX:
                # Collapsed/degenerate torso keypoints: cannot normalize reliably.
                cut_frames.add(fi)
                prev_state.pop(fid, None)
                continue
            if fid in prev_state:
                pfi, ppts, pscale, pcenter = prev_state[fid]
                dt = fi - pfi
                if 1 <= dt <= 3:
                    is_cut = False
                    ratio = max(scale, pscale) / max(min(scale, pscale), 1e-6)
                    if ratio > MAX_SCALE_CHANGE_RATIO:
                        is_cut = True
                    if not is_cut and center is not None and pcenter is not None:
                        ref_scale = max(scale, pscale)
                        torso_v = math.hypot(center[0] - pcenter[0], center[1] - pcenter[1]) / (ref_scale * dt)
                        if torso_v > MAX_TORSO_CENTER_JUMP:
                            is_cut = True
                    best = 0.0
                    for key in LIMB_KEYS:
                        if key in pts and key in ppts:
                            d = math.hypot(pts[key][0] - ppts[key][0], pts[key][1] - ppts[key][1]) / (scale * dt)
                            if d > MAX_LIMB_STEP_SPEED:
                                is_cut = True
                                break
                            if d > best:
                                best = d
                    if is_cut:
                        cut_frames.add(fi)
                    elif best > 0.0:
                        speeds.setdefault(fid, {})[fi] = best
            prev_state[fid] = (fi, pts, scale, center)
    return speeds, cut_frames, max_frame


def _load_frame_speeds(pose_path: Path) -> tuple[dict[str, dict[int, float]], int]:
    """Return per-fighter dict mapping frame_index -> normalized peak wrist/ankle speed."""
    speeds, _, max_frame = _load_frame_speeds_and_cuts(pose_path)
    return speeds, max_frame


def _robust_window_score(vals: list[float]) -> float:
    """Compute a spike-resistant motion score combining 90th percentile and mean speed."""
    if not vals:
        return 0.0
    svals = sorted(vals)
    p90_idx = max(0, int(0.9 * len(svals)) - 1)
    p90 = svals[p90_idx]
    mean_v = sum(svals) / len(svals)
    return 0.55 * p90 + 0.45 * mean_v


def _load_wrong_person_frames(identity_decisions_path: Path | None) -> set[int]:
    if identity_decisions_path is None or not identity_decisions_path.is_file():
        return set()
    data = json.loads(identity_decisions_path.read_text(encoding="utf-8"))
    bad: set[int] = set()
    for row in data.get("frames", []):
        fi = int(row["frame_index"])
        for fdata in (row.get("fighters") or {}).values():
            if fdata.get("status") == "wrong_person":
                bad.add(fi)
                break
    return bad


def mine_round_candidates(
    *,
    ann_path: Path,
    pose_path: Path,
    fight_id: str,
    category: str,
    budget: int,
    identity_decisions_path: Path | None = None,
    margin_frames: int = MARGIN_FRAMES,
    start_skip_frames: int = ROUND_START_SKIP_FRAMES,
    end_skip_frames: int = ROUND_END_SKIP_FRAMES,
    max_motion_score: float = MAX_WINDOW_MOTION_SCORE,
) -> tuple[list[dict], dict]:
    """Mine clean high-velocity hard no_strike candidates for a single round."""
    payload = json.loads(ann_path.read_text(encoding="utf-8"))
    round_id = ann_path.stem
    frame_count = int(payload["frame_count"])

    blocked = bytearray(frame_count)
    # Block round start / end (camera cuts, cornermen, celebrations)
    for fi in range(0, min(frame_count, start_skip_frames)):
        blocked[fi] = 1
    for fi in range(max(0, frame_count - end_skip_frames), frame_count):
        blocked[fi] = 1
    # Block annotated actions and ambiguous spans +/- margin_frames
    for act in payload.get("actions", []):
        sf = max(0, int(act["start_frame"]) - margin_frames)
        ef = min(frame_count - 1, int(act["end_frame"]) + margin_frames)
        for fi in range(sf, ef + 1):
            blocked[fi] = 1
    for amb in payload.get("ambiguous", []):
        sf = max(0, int(amb.get("start_frame", 0)) - margin_frames)
        ef = min(frame_count - 1, int(amb.get("end_frame", 0)) + margin_frames)
        for fi in range(sf, ef + 1):
            blocked[fi] = 1

    wrong_person_frames = _load_wrong_person_frames(identity_decisions_path)
    for fi in wrong_person_frames:
        if 0 <= fi < frame_count:
            blocked[fi] = 1

    speeds, cut_frames, _ = _load_frame_speeds_and_cuts(pose_path)
    for fi in cut_frames:
        sf = max(0, fi - CUT_GUARD_FRAMES)
        ef = min(frame_count - 1, fi + CUT_GUARD_FRAMES)
        for idx in range(sf, ef + 1):
            blocked[idx] = 1

    cands: list[tuple[float, str, int, int, int]] = []
    skipped_high_score = 0
    for fid in ("1", "2"):
        fspd = speeds.get(fid, {})
        if not fspd:
            continue
        scan_start = max(WINDOW_HALF, start_skip_frames)
        scan_end = min(frame_count - WINDOW_HALF, frame_count - end_skip_frames)
        for center in range(scan_start, scan_end, 8):
            sf, ef = center - WINDOW_HALF, center + WINDOW_HALF
            if sf < 0 or ef >= frame_count:
                continue
            if any(blocked[fi] for fi in range(sf, ef + 1)):
                continue
            vals = [fspd[fi] for fi in range(sf, ef + 1) if fi in fspd]
            if len(vals) < MIN_VISIBLE_FRAMES:
                continue
            score = _robust_window_score(vals)
            if score > max_motion_score:
                skipped_high_score += 1
                continue
            cands.append((score, fid, sf, ef, len(vals)))

    cands.sort(key=lambda t: -t[0])
    chosen: list[tuple[float, str, int, int, int]] = []
    for cand in cands:
        score, fid, sf, ef, nvis = cand
        if any(c[1] == fid and not (ef < c[2] - MIN_WINDOW_GAP or sf > c[3] + MIN_WINDOW_GAP) for c in chosen):
            continue
        chosen.append(cand)
        if len(chosen) >= budget:
            break

    records = [
        {
            "hard_negative_id": f"hard_neg:{round_id}:{fid}:{sf}-{ef}",
            "round_id": round_id,
            "fight_id": fight_id,
            "category": category,
            "attacker": fid,
            "start_frame": sf,
            "end_frame": ef,
            "visible_frames": nvis,
            "motion_score": round(score, 4),
            "source": "mined_outside_actions_ambiguous_margin15_cut_filtered",
        }
        for score, fid, sf, ef, nvis in chosen
    ]
    stats = {
        "round_id": round_id,
        "frame_count": frame_count,
        "cut_frames_detected": len(cut_frames),
        "wrong_person_frames_blocked": len(wrong_person_frames),
        "candidates_before_nms": len(cands),
        "skipped_high_score": skipped_high_score,
        "chosen": len(records),
    }
    return records, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine clean high-velocity hard no_strike intervals.")
    parser.add_argument("--round-annotation", type=Path, default=None, help="Single-round annotation JSON (safe mode: never touches v6 dataset).")
    parser.add_argument("--pose", type=Path, default=None, help="Pose JSONL path for --round-annotation mode.")
    parser.add_argument("--identity-decisions", type=Path, default=None, help="Optional identity_decisions.json to block wrong_person frames.")
    parser.add_argument("--fight-id", type=str, default=None, help="Fight ID for --round-annotation mode.")
    parser.add_argument("--category", type=str, default="unknown", help="Category for --round-annotation mode.")
    parser.add_argument("--budget", type=int, default=120, help="Max candidates to keep in --round-annotation mode.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSONL path for --round-annotation mode.")
    parser.add_argument("--dry-run", action="store_true", help="Print stats without writing output files.")
    parser.add_argument("--dataset-out", type=Path, default=None, help="Output dataset directory (defaults to action_recognition_v6).")
    parser.add_argument("--neg-out", type=Path, default=None, help="Output hard negatives JSONL path (defaults to hard_no_strike_candidates.jsonl).")
    parser.add_argument("--config-out", type=Path, default=None, help="Output dataset config YAML path (defaults to action_recognition_v6.yaml).")
    args = parser.parse_args()

    if args.round_annotation is not None:
        if args.pose is None:
            raise SystemExit("--pose is required when --round-annotation is set")
        fight_id = args.fight_id or args.round_annotation.stem.split("__", 1)[0]
        records, stats = mine_round_candidates(
            ann_path=args.round_annotation,
            pose_path=args.pose,
            fight_id=fight_id,
            category=args.category,
            budget=args.budget,
            identity_decisions_path=args.identity_decisions,
        )
        if not args.dry_run and args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text("\n".join(json.dumps(r) for r in records) + ("\n" if records else ""), encoding="utf-8")
        scores = sorted(r["motion_score"] for r in records)
        summary = dict(stats)
        if scores:
            summary["score_min"] = scores[0]
            summary["score_p50"] = scores[len(scores) // 2]
            summary["score_p90"] = scores[int(len(scores) * 0.9)]
            summary["score_max"] = scores[-1]
            summary["top5"] = [(r["start_frame"], r["end_frame"], r["attacker"], r["motion_score"]) for r in records[:5]]
        print(json.dumps(summary, indent=2))
        return

    alpha_cfg = yaml.safe_load(ALPHA_CONFIG.read_text(encoding="utf-8"))
    ns2_r1_ann = ROOT / "data/annotations/action_strikes_direct_v1/nunes_shevchenko_2__nunes_vs_shevchenko_2__passive_women_round1.json"
    ns2_r1_ref = ROOT / "output/annotation_audits/nunes_shevchenko_2/round1_refinement"
    ns2_r1_man = ROOT / "output/annotation_audits/nunes_shevchenko_2/round1_all_frames/manifest.json"
    ns2_r1_pose = ROOT / "data/processed/poses_direct_actions/nunes_shevchenko_2__nunes_vs_shevchenko_2__passive_women_round1/pose.jsonl"

    direct_rounds = list(alpha_cfg.get("direct_rounds", []))
    # Add nunes_shevchenko_2 R1 to v6 config if complete
    has_ns2_r1 = ns2_r1_ann.is_file() and (ns2_r1_ref / "v4_validation.json").is_file() and ns2_r1_pose.is_file()

    # Load alpha samples so we keep exact schema & existing samples
    alpha_samples = [
        json.loads(line)
        for line in (ALPHA_DS / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    alpha_manifest = json.loads((ALPHA_DS / "report.json").read_text(encoding="utf-8"))
    classes = list(alpha_manifest["classes"])

    mined_records: list[dict] = []
    mined_samples: list[dict] = []
    per_fight_mined: Counter[str] = Counter()
    per_round_mined: Counter[str] = Counter()

    # Count positives per direct round in alpha
    pos_by_round: Counter[str] = Counter()
    for s in alpha_samples:
        if s["sample_type"] == "positive_action":
            pos_by_round[s["round_id"]] += 1

    # Also build nunes_shevchenko_2 R1 positive samples (for v6 dataset)
    extra_pos_samples: list[dict] = []
    if has_ns2_r1:
        ns2_payload = json.loads(ns2_r1_ann.read_text(encoding="utf-8"))
        ns2_val = json.loads((ns2_r1_ref / "v4_validation_masked_context.json").read_text(encoding="utf-8"))
        ns2_masks_path = ns2_r1_ref / "pose_masks.jsonl"
        ns2_masks_sha = sha256_file(ns2_masks_path) if ns2_masks_path.is_file() else ""
        ns2_pose_sha = sha256_file(ns2_r1_pose)
        ns2_fps = float(ns2_payload["fps"])
        ns2_round_id = ns2_r1_ann.stem
        ns2_video_rel = ns2_payload["video"]
        ns2_pose_rel = ns2_r1_pose.relative_to(ROOT).as_posix()
        ns2_masks_rel = ns2_masks_path.relative_to(ROOT).as_posix() if ns2_masks_path.is_file() else ""
        fighter_map = {"amanda_nunes": "1", "valentina_shevchenko": "2"}
        # Determine usable action ids from masked validation
        action_status = {}
        for row in ns2_val.get("actions", []):
            action_status[row["action_id"]] = row.get("status", "")
        for act in ns2_payload["actions"]:
            aid = act["action_id"]
            st = action_status.get(aid, "")
            if st and st not in {"model_smoke_pass", "masked_context_model_smoke_pass"}:
                continue
            label = act["label"]
            if label not in classes:
                continue
            sf, ef = int(act["start_frame"]), int(act["end_frame"])
            target = [1 if c == label else 0 for c in classes]
            extra_pos_samples.append({
                "sample_id": f"action:{aid}",
                "sample_type": "positive_action",
                "round_id": ns2_round_id,
                "fight_id": "nunes_shevchenko_2",
                "category": "passive_women",
                "video_path": ns2_video_rel,
                "pose_path": ns2_pose_rel,
                "pose_usable": True,
                "fps": ns2_fps,
                "start_frame": sf,
                "end_frame": ef,
                "start_seconds": sf / ns2_fps,
                "end_seconds": ef / ns2_fps,
                "attacker": fighter_map.get(act["fighter"], "1"),
                "pose_masks_path": ns2_masks_rel,
                "pose_masks_sha256": ns2_masks_sha,
                "pose_sha256": ns2_pose_sha,
                "pose_action_id": aid,
                "pose_review_window": [max(0, sf - 8), min(int(ns2_payload["frame_count"]) - 1, ef + 8)],
                "fighter": act["fighter"],
                "target_labels": [label],
                "target": target,
                "target_mask": target,
                "action_supervision": "positive_only",
                "uncertain_overlap": False,
                "source_action_ids": [aid],
                "split": "development",
                "development_fold": None,
            })
        pos_by_round[ns2_round_id] = len(extra_pos_samples)
        direct_rounds.append({
            "annotation": ns2_r1_ann.relative_to(ROOT).as_posix(),
            "review_manifest": ns2_r1_man.relative_to(ROOT).as_posix(),
            "refinement": ns2_r1_ref.relative_to(ROOT).as_posix(),
            "supervised_classes": classes,
            "fight_id": "nunes_shevchenko_2",
            "category": "passive_women",
            "fighters": ["amanda_nunes", "valentina_shevchenko"],
        })

    # Mine hard negatives across all direct rounds
    for spec in direct_rounds:
        ann_path = ROOT / spec["annotation"]
        ref_dir = ROOT / spec["refinement"]
        payload = json.loads(ann_path.read_text(encoding="utf-8"))
        round_id = ann_path.stem
        fight_id = spec["fight_id"]
        fps = float(payload["fps"])
        frame_count = int(payload["frame_count"])
        video_rel = payload.get("video") or ""
        if not video_rel:
            # Find matching video_path from alpha_samples
            for s in alpha_samples:
                if s["round_id"] == round_id:
                    video_rel = s["video_path"]
                    break
        geom_path = ref_dir / "geometry_report.json"
        if geom_path.is_file():
            geom = json.loads(geom_path.read_text(encoding="utf-8"))
            pose_rel = geom["pose_path"]
        else:
            pose_rel = f"data/processed/poses_direct_actions/{round_id}/pose.jsonl"
        pose_path = ROOT / pose_rel
        if not pose_path.is_file():
            continue

        n_pos = max(10, pos_by_round.get(round_id, 0))
        budget = min(int(n_pos * MAX_PER_FIGHT_RATIO), 120)
        id_path = ref_dir / "identity_decisions.json"
        recs, _ = mine_round_candidates(
            ann_path=ann_path,
            pose_path=pose_path,
            fight_id=fight_id,
            category=spec["category"],
            budget=budget,
            identity_decisions_path=id_path if id_path.is_file() else None,
        )
        for idx, rec in enumerate(recs, 1):
            sf, ef = rec["start_frame"], rec["end_frame"]
            fid = rec["attacker"]
            score = rec["motion_score"]
            mined_records.append(rec)
            mined_samples.append({
                "sample_id": f"no_strike:{round_id}:{sf}-{ef}:{fid}:hard_neg_{idx:03d}",
                "sample_type": "confirmed_no_strike",
                "round_id": round_id,
                "fight_id": fight_id,
                "category": spec["category"],
                "video_path": video_rel,
                "pose_path": pose_rel,
                "pose_usable": True,
                "fps": fps,
                "start_frame": sf,
                "end_frame": ef,
                "start_seconds": sf / fps,
                "end_seconds": ef / fps,
                "attacker": fid,
                "target_labels": [],
                "target": [0] * len(classes),
                "target_mask": [1] * len(classes),
                "source_action_ids": [],
                "split": "development",
                "development_fold": None,
                "hard_negative_score": score,
            })
            per_fight_mined[fight_id] += 1
            per_round_mined[round_id] += 1

    # Resolve output paths (default to v6 unless explicitly overridden, e.g. for v6.1)
    def _resolve_out(p: Path | None, default: Path) -> Path:
        if p is None:
            return default
        return p if p.is_absolute() else (ROOT / p)

    ds_out = _resolve_out(args.dataset_out, V6_DS)
    neg_jsonl = _resolve_out(args.neg_out, OUT_NEG_DIR / "hard_no_strike_candidates.jsonl")
    cfg_out = _resolve_out(args.config_out, V6_CONFIG)

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "dataset_out": ds_out.relative_to(ROOT).as_posix() if ds_out.is_relative_to(ROOT) else str(ds_out),
            "neg_out": neg_jsonl.relative_to(ROOT).as_posix() if neg_jsonl.is_relative_to(ROOT) else str(neg_jsonl),
            "config_out": cfg_out.relative_to(ROOT).as_posix() if cfg_out.is_relative_to(ROOT) else str(cfg_out),
            "alpha_no_strike": alpha_manifest["confirmed_no_strike_samples"],
            "mined_hard_no_strike": len(mined_samples),
            "extra_ns2_r1_positives": len(extra_pos_samples),
            "total_samples": len(alpha_samples) + len(extra_pos_samples) + len(mined_samples),
            "per_fight_mined": dict(sorted(per_fight_mined.items())),
        }, indent=2))
        return

    # Write hard negatives audit JSONL
    neg_jsonl.parent.mkdir(parents=True, exist_ok=True)
    neg_jsonl.write_text("\n".join(json.dumps(r) for r in mined_records) + ("\n" if mined_records else ""), encoding="utf-8")

    # Write dataset
    ds_out.mkdir(parents=True, exist_ok=True)
    all_samples = alpha_samples + extra_pos_samples + mined_samples
    (ds_out / "samples.jsonl").write_text("\n".join(json.dumps(s) for s in all_samples) + "\n", encoding="utf-8")
    if (ALPHA_DS / "audit_records.jsonl").is_file():
        (ds_out / "audit_records.jsonl").write_bytes((ALPHA_DS / "audit_records.jsonl").read_bytes())

    # Class distribution across positive_action samples
    cls_counts = Counter()
    for s in all_samples:
        if s["sample_type"] == "positive_action":
            for lbl in s["target_labels"]:
                cls_counts[lbl] += 1

    neg_rel = neg_jsonl.relative_to(ROOT).as_posix() if neg_jsonl.is_relative_to(ROOT) else str(neg_jsonl)
    v6_manifest = dict(alpha_manifest)
    v6_manifest["generated_at"] = datetime.now(timezone.utc).isoformat()
    v6_manifest["rounds"] = int(alpha_manifest["rounds"]) + (1 if has_ns2_r1 else 0)
    v6_manifest["fights"] = int(alpha_manifest["fights"]) + (1 if has_ns2_r1 else 0)
    v6_manifest["supervised_samples"] = len(all_samples)
    v6_manifest["positive_samples"] = sum(1 for s in all_samples if s["sample_type"] == "positive_action")
    v6_manifest["confirmed_no_strike_samples"] = sum(1 for s in all_samples if s["sample_type"] == "confirmed_no_strike")
    v6_manifest["mined_hard_no_strike_samples"] = len(mined_samples)
    v6_manifest["extra_ns2_r1_positive_samples"] = len(extra_pos_samples)
    v6_manifest["class_counts"] = {c: cls_counts[c] for c in classes}
    v6_manifest["hard_negatives_audit"] = neg_rel
    v6_manifest["samples_sha256"] = sha256_file(ds_out / "samples.jsonl")
    if has_ns2_r1 and "nunes_shevchenko_2" not in v6_manifest.get("train_only_fights", []):
        v6_manifest["train_only_fights"] = sorted(set(v6_manifest.get("train_only_fights", [])) | {"nunes_shevchenko_2"})
    (ds_out / "report.json").write_text(json.dumps(v6_manifest, indent=2), encoding="utf-8")

    # Write dataset config YAML
    v6_cfg = dict(alpha_cfg)
    v6_cfg["direct_rounds"] = direct_rounds
    v6_cfg["hard_negatives_manifest"] = neg_rel
    if has_ns2_r1:
        fs = dict(v6_cfg.get("fixed_splits", {}))
        fs["train_only_fights"] = sorted(set(fs.get("train_only_fights", [])) | {"nunes_shevchenko_2"})
        v6_cfg["fixed_splits"] = fs
    cfg_out.parent.mkdir(parents=True, exist_ok=True)
    cfg_out.write_text(yaml.safe_dump(v6_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print(json.dumps({
        "rounds": v6_manifest["rounds"],
        "fights": v6_manifest["fights"],
        "alpha_no_strike": alpha_manifest["confirmed_no_strike_samples"],
        "mined_hard_no_strike": len(mined_samples),
        "total_no_strike": v6_manifest["confirmed_no_strike_samples"],
        "extra_ns2_r1_positives": len(extra_pos_samples),
        "total_positives": v6_manifest["positive_samples"],
        "supervised_samples": len(all_samples),
        "class_counts": v6_manifest["class_counts"],
        "per_fight_mined": dict(sorted(per_fight_mined.items())),
    }, indent=2))


if __name__ == "__main__":
    main()
