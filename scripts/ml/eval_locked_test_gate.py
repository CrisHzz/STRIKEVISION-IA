"""Locked test-set gate evaluation (adesanya_pereira_1 + topuria_holloway).

Compares strictly with ZERO tuning on the test set:
  1. Pose-only: 3-fold mean of v6-alpha-night (folds 0, 1, 2)
  2. FT Fusion (strict F0 alphas): Pose 3F mean + X3D-S blocks.4 FT 3F mean
  3. FT Fusion (OOF-clean, kick_leg=0.00): same, disabling kick_leg RGB per OOF

Reports:
  - Threshold-independent primary_macro_AP and per-class AP (main gate metric)
  - Locked-test F1/P/R using mean OOF thresholds (no test peeking)
  - Diagnostic oracle-threshold F1 (labeled clearly as non-gating reference)
  - Per-fight breakdown (adesanya_pereira_1 vs topuria_holloway)
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES, canonical_fighter_id
from ufc_tracker.action_recognition.features import PoseFeatureSpec, build_pose_feature_cache
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.rgb import _crop, _interaction_bbox, _opponent_id, _sampled_indices
from ufc_tracker.action_recognition.training import read_samples
from ufc_tracker.strike.dataset import letterbox
from ufc_tracker.strike.model import build_model

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
OUT_DIR = ROOT / "outputs/action-recognition-v6-test-gate"
CROP_CACHE_DIR = OUT_DIR / "crop_cache"
POSE_CACHE_NPZ = OUT_DIR / "pose_features.npz"
POSE_BASE_DIR = ROOT / "outputs/action-recognition-v6-m3-hardneg"
FT_BASE_DIR = ROOT / "outputs/action-recognition-v6-x3d-ft-fast"
OOF_REPORT_PATH = FT_BASE_DIR / "oof_validation_report.json"

POSE_DIRS = {
    0: POSE_BASE_DIR / "v6_m3_attentive_tcn",
    1: POSE_BASE_DIR / "v6_m3_attentive_tcn_fold1",
    2: POSE_BASE_DIR / "v6_m3_attentive_tcn_fold2",
}

ALPHAS_STRICT_F0 = {
    "punch_head": 0.25,
    "punch_body": 0.0,
    "kick_leg": 0.15,
    "kick_body": 0.1,
    "kick_head": 0.4,
    "other_strike": 0.6,
}

ALPHAS_OOF_CLEAN = {
    "punch_head": 0.25,
    "punch_body": 0.0,
    "kick_leg": 0.0,
    "kick_body": 0.1,
    "kick_head": 0.4,
    "other_strike": 0.6,
}


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def _rel_video_path(vid_path: str) -> str:
    p = Path(vid_path)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        norm = vid_path.replace("\\", "/")
        idx = norm.lower().find("data/")
        return norm[idx:] if idx >= 0 else norm


def _short_cache_name(rel_vid: str) -> str:
    h = hashlib.sha1(rel_vid.encode("utf-8")).hexdigest()[:12]
    stem = Path(rel_vid).stem[:40]
    return f"{h}__{stem}.npz"


def _pose_index(path: Path) -> dict[tuple[int, str], dict]:
    out = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        fid = canonical_fighter_id(r.get("fighter_id"))
        if fid is not None:
            out[(int(r["frame_index"]), fid)] = r
    return out


def _decode_one_video(rel_vid: str, tasks: list[dict], spec: PoseFeatureSpec) -> tuple[str, np.ndarray, list[str]]:
    cache_file = CROP_CACHE_DIR / _short_cache_name(rel_vid)
    if cache_file.is_file():
        with np.load(cache_file, allow_pickle=False) as arr:
            return rel_vid, arr["clips"], [str(x) for x in arr["sample_ids"].tolist()]

    pidx = _pose_index(ROOT / tasks[0]["pose_path"])
    cap = cv2.VideoCapture(str(ROOT / rel_vid))
    vid_clips: list[np.ndarray] = []
    vid_ids: list[str] = []
    if cap.isOpened():
        try:
            fcount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            max_fi = fcount - 1 if fcount > 0 else None
            bounded = [(s, _sampled_indices(s, spec, steps=13, max_frame_index=max_fi)) for s in tasks]
            by_frame: dict[int, list[tuple[int, int]]] = {}
            bufs: list[list[np.ndarray | None]] = [[None] * len(idx) for _, idx in bounded]
            for ti, (_, idx) in enumerate(bounded):
                for pos, fi in enumerate(idx):
                    by_frame.setdefault(int(fi), []).append((ti, pos))
            max_req = max(by_frame)
            for fi in range(max_req + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                hits_f = by_frame.get(fi)
                if not hits_f:
                    continue
                for ti, pos in hits_f:
                    s, _ = bounded[ti]
                    aid = str(s["attacker"])
                    pose = pidx.get((fi, aid))
                    if pose is None or not pose.get("visible"):
                        continue
                    opp = pidx.get((fi, _opponent_id(aid)))
                    opp_bb = opp.get("bbox_xyxy") if opp is not None and opp.get("visible") else None
                    bb = _interaction_bbox(pose.get("bbox_xyxy"), opp_bb)
                    cr = _crop(frame, bb)
                    if cr is not None:
                        bufs[ti][pos] = letterbox(cv2.cvtColor(cr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        for (s, _), frames in zip(bounded, bufs):
            if any(fr is None for fr in frames):
                continue
            vid_clips.append(np.stack(frames, axis=0).astype(np.uint8))
            vid_ids.append(s["sample_id"])

    clips_arr = (
        np.stack(vid_clips, axis=0)
        if vid_clips
        else np.zeros((0, 13, 182, 182, 3), dtype=np.uint8)
    )
    tmp_file = cache_file.with_suffix(".npz.tmp")
    with tmp_file.open("wb") as fh:
        np.savez(fh, clips=clips_arr, sample_ids=np.asarray(vid_ids, dtype=str))
    tmp_file.replace(cache_file)
    return rel_vid, clips_arr, vid_ids


def to_model_tensor(batch_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = batch_u8.to(device=device, dtype=torch.float32).permute(0, 4, 1, 2, 3) / 255.0
    mean = torch.tensor([0.45, 0.45, 0.45], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def blend_probs(pose_p: np.ndarray, rgb_p: np.ndarray, pres: np.ndarray, alphas: dict[str, float]) -> np.ndarray:
    out = pose_p.copy()
    for ci, cls in enumerate(ACTION_CLASSES):
        a = float(alphas[cls])
        if a > 0.0:
            out[:, ci] = np.where(pres, (1.0 - a) * pose_p[:, ci] + a * rgb_p[:, ci], pose_p[:, ci])
    return out


def mean_oof_thresholds(oof_report: dict, block: str) -> np.ndarray:
    thrs = []
    for f in oof_report["folds"]:
        t = f[block]["thresholds"]
        thrs.append([float(t[c]) for c in ACTION_CLASSES])
    return np.mean(np.asarray(thrs, dtype=np.float32), axis=0)


def eval_suite(name: str, y: np.ndarray, p: np.ndarray, m: np.ndarray, thr_oof: np.ndarray, fights: np.ndarray) -> dict:
    met_oof = multilabel_metrics(y, p, m, thr_oof)
    thr_oracle = optimize_thresholds(y, p, m)
    met_oracle = multilabel_metrics(y, p, m, thr_oracle)
    per_fight = {}
    for fid in sorted(set(fights.tolist())):
        sel = fights == fid
        per_fight[fid] = {
            "samples": int(sel.sum()),
            "oof_threshold_metrics": multilabel_metrics(y[sel], p[sel], m[sel], thr_oof),
            "oracle_threshold_diagnostic": multilabel_metrics(y[sel], p[sel], m[sel], optimize_thresholds(y[sel], p[sel], m[sel])),
        }
    return {
        "name": name,
        "oof_thresholds_used": {c: round(float(thr_oof[i]), 4) for i, c in enumerate(ACTION_CLASSES)},
        "locked_test_oof_thr": met_oof,
        "oracle_thresholds_diagnostic": met_oracle,
        "per_fight": per_fight,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CROP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Test Gate] device={device}", flush=True)

    all_samples = read_samples(ROOT / "data/processed/datasets/action_recognition_v6/samples.jsonl")
    test_samples = [s for s in all_samples if s.get("split") == "test"]
    test_ids = [s["sample_id"] for s in test_samples]
    fights = np.asarray([s["fight_id"] for s in test_samples], dtype=str)
    print(f"[Test Gate] Loaded {len(test_samples)} locked test samples across {len({ _rel_video_path(s['video_path']) for s in test_samples })} videos", flush=True)

    # 1) Build or load legacy 206-ch pose features
    spec_pose = PoseFeatureSpec(steps=32, context_seconds=0.8, version="legacy")
    if not POSE_CACHE_NPZ.is_file():
        print("[Test Gate] Building legacy 206-ch pose feature cache...", flush=True)
        build_pose_feature_cache(ROOT, test_samples, POSE_CACHE_NPZ, spec_pose)
    with np.load(POSE_CACHE_NPZ, allow_pickle=False) as arr:
        px_all = arr["features"]
        pfm_all = arr["frame_mask"][:, :, 0]
        y_test = arr["target"].astype(np.float32)
        m_test = arr["target_mask"].astype(bool)
    print(f"[Test Gate] Pose cache ready: features={px_all.shape} ({time.time()-t0:.1f}s)", flush=True)

    # 2) Run 3-fold Pose-only inference (v6-alpha-night)
    pose_fold_probs = []
    for f in (0, 1, 2):
        pckpt = torch.load(POSE_DIRS[f] / "candidate.pt", map_location="cpu", weights_only=False)
        fdim = int(pckpt["feature_dim"])
        pmodel = build_torch_model(pckpt["name"], fdim, len(pckpt["classes"]), **pckpt["parameters"])
        pmodel.load_state_dict(pckpt["state_dict"])
        pmodel.eval()
        with torch.no_grad():
            probs_f = torch.sigmoid(pmodel(torch.from_numpy(px_all[:, :, :fdim]), torch.from_numpy(pfm_all))).numpy()
        pose_fold_probs.append(probs_f)
    pose_p = np.mean(np.stack(pose_fold_probs, axis=0), axis=0)
    print(f"[Test Gate] Pose 3-fold mean inference done ({time.time()-t0:.1f}s)", flush=True)

    # 3) Decode the 8 test videos once in parallel (resumable crop cache)
    grouped: dict[str, list[dict]] = {}
    for s in test_samples:
        grouped.setdefault(_rel_video_path(s["video_path"]), []).append(s)

    spec_rgb = PoseFeatureSpec(steps=32, context_seconds=0.8)
    t_dec = time.time()
    all_clips_list, all_clip_ids = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_decode_one_video, rel_vid, tasks, spec_rgb) for rel_vid, tasks in sorted(grouped.items())]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rel_vid, clips_arr, vid_ids = fut.result()
            if len(vid_ids):
                all_clips_list.append(clips_arr)
                all_clip_ids.extend(vid_ids)
            done += 1
            print(f"  [Crop] {done}/{len(grouped)} {Path(rel_vid).name} ({len(vid_ids)} clips) | total={len(all_clip_ids)} | {time.time()-t_dec:.0f}s", flush=True)

    all_clips_u8 = np.concatenate(all_clips_list, axis=0)
    print(f"[Test Gate] Decoded/loaded {len(all_clip_ids)}/{len(test_samples)} RGB clips ({time.time()-t_dec:.1f}s)", flush=True)

    # 4) Run GPU inference for all 3 X3D-S blocks.4 FT checkpoints
    cfg = yaml.safe_load((ROOT / "configs/models/strike_x3d_s.yaml").read_text(encoding="utf-8"))
    ext = cfg["extractor"]
    loader = DataLoader(TensorDataset(torch.from_numpy(all_clips_u8)), batch_size=24, shuffle=False)
    rgb_fold_preds = []
    for f in (0, 1, 2):
        t_inf = time.time()
        base = build_model(ROOT / ext["weights_path"], ext["weights_sha256"])
        state = torch.load(FT_BASE_DIR / f"fold{f}/x3d_ft_best.pt", map_location="cpu", weights_only=False)
        bb_sd = base.backbone.state_dict()
        bb_sd.update(state["backbone_block4"])
        base.backbone.load_state_dict(bb_sd)
        emb_dim = int(base.embedding_dim) if hasattr(base, "embedding_dim") else 2048
        head = nn.Sequential(nn.Dropout(0.4), nn.Linear(emb_dim, len(ACTION_CLASSES)))
        head.load_state_dict(state["head"])
        base = base.to(device).eval()
        head = head.to(device).eval()

        preds = []
        with torch.no_grad():
            for (bc,) in loader:
                x = to_model_tensor(bc, device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = head(base.embeddings(x))
                preds.append(torch.sigmoid(logits.float()).cpu().numpy())
        p_f = np.concatenate(preds, axis=0)
        rgb_fold_preds.append(p_f)
        print(f"  [GPU Inf] X3D-S FT fold{f} done in {time.time()-t_inf:.1f}s", flush=True)
        del base, head
        torch.cuda.empty_cache()

    rgb_mean_covered = np.mean(np.stack(rgb_fold_preds, axis=0), axis=0)
    rgb_by_id = {all_clip_ids[i]: rgb_mean_covered[i] for i in range(len(all_clip_ids))}
    rgb_p = np.zeros_like(pose_p)
    pres = np.zeros(len(test_samples), dtype=bool)
    for i, sid in enumerate(test_ids):
        v = rgb_by_id.get(sid)
        if v is not None:
            rgb_p[i] = v
            pres[i] = True

    np.savez(
        OUT_DIR / "test_predictions.npz",
        sample_ids=np.asarray(test_ids, dtype=str),
        fights=fights,
        y_test=y_test,
        m_test=m_test,
        pose_p=pose_p,
        rgb_p=rgb_p,
        rgb_present=pres,
    )

    oof_report = json.loads(OOF_REPORT_PATH.read_text(encoding="utf-8"))
    thr_pose_oof = mean_oof_thresholds(oof_report, "pose_only")
    thr_ft_oof = mean_oof_thresholds(oof_report, "ft_fusion")

    fused_strict = blend_probs(pose_p, rgb_p, pres, ALPHAS_STRICT_F0)
    fused_clean = blend_probs(pose_p, rgb_p, pres, ALPHAS_OOF_CLEAN)

    res_pose = eval_suite("v6-alpha-night (Pose 3F mean)", y_test, pose_p, m_test, thr_pose_oof, fights)
    res_strict = eval_suite("v6-x3d-ft-fast-oof (strict F0 alphas)", y_test, fused_strict, m_test, thr_ft_oof, fights)
    res_clean = eval_suite("v6-x3d-ft-fast-oof-clean (kick_leg=0.00)", y_test, fused_clean, m_test, thr_ft_oof, fights)

    report = {
        "schema_version": "strikevision_locked_test_gate_v1",
        "test_samples": len(test_samples),
        "rgb_covered_samples": int(pres.sum()),
        "rgb_coverage_pct": round(100.0 * float(pres.mean()), 2),
        "elapsed_seconds": round(time.time() - t0, 1),
        "alphas_strict_f0": ALPHAS_STRICT_F0,
        "alphas_oof_clean": ALPHAS_OOF_CLEAN,
        "models": {
            "pose_only_3f": res_pose,
            "ft_fusion_strict_3f": res_strict,
            "ft_fusion_clean_3f": res_clean,
        },
    }
    report_path = OUT_DIR / "test_gate_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n========== LOCKED TEST GATE SUMMARY (OOF THRESHOLDS — ZERO TEST TUNING) ==========", flush=True)
    print(f"Samples: {len(test_samples)} | RGB covered: {int(pres.sum())} ({100.0*pres.mean():.1f}%)", flush=True)
    for key, r in report["models"].items():
        m = r["locked_test_oof_thr"]
        mo = r["oracle_thresholds_diagnostic"]
        print(
            f"  {r['name']:45s} | AP={m['primary_macro_average_precision']:.4f} | "
            f"F1(OOF thr)={m['primary_macro_f1']:.4f} (all={m['all_class_macro_f1']:.4f}) | "
            f"F1(oracle diag)={mo['primary_macro_f1']:.4f}",
            flush=True,
        )
    print("\n--- Per-class AP & F1 (OOF thr): Pose-only -> FT Fusion Clean (kick_leg=0.00) ---", flush=True)
    mp = res_pose["locked_test_oof_thr"]["classes"]
    mc = res_clean["locked_test_oof_thr"]["classes"]
    for c in ACTION_CLASSES:
        print(
            f"  {c:13s} (sup={mp[c]['support']:4d}) | AP {mp[c]['average_precision']:.4f}->{mc[c]['average_precision']:.4f} "
            f"({mc[c]['average_precision']-mp[c]['average_precision']:+.4f}) | "
            f"F1 {mp[c]['f1']:.4f}->{mc[c]['f1']:.4f} ({mc[c]['f1']-mp[c]['f1']:+.4f})",
            flush=True,
        )
    print(f"\nSaved {report_path} (sha12={sha12(report_path)}) in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
