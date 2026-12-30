"""Strict out-of-fold (OOF) validation for v6-x3d-ft-fast across Folds 1 and 2.

Reuses Fold 0's read-only crop_cache/ and maintains a shared atomic extra cache
(shared_extra_crop_cache/) so missing clips are decoded only once across folds
using parallel ThreadPoolExecutor workers. Trains X3D-S (blocks.4 + head) with
FP16 AMP on RTX 3060 using the exact same setup as Fold 0, then evaluates
strictly OOF using Fold 0's frozen per-class alphas:
  punch_head=0.25, punch_body=0.00, kick_leg=0.15,
  kick_body=0.10, kick_head=0.40, other_strike=0.60
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES, canonical_fighter_id
from ufc_tracker.action_recognition.features import PoseFeatureSpec
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.rgb import _crop, _interaction_bbox, _opponent_id, _sampled_indices
from ufc_tracker.action_recognition.training import read_samples, select_pose_samples
from ufc_tracker.strike.dataset import letterbox
from ufc_tracker.strike.model import build_model

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
BASE_OUT = ROOT / "outputs/action-recognition-v6-x3d-ft-fast"
F0_CACHE_DIR = BASE_OUT / "fold0/crop_cache"
EXTRA_CACHE_DIR = BASE_OUT / "shared_extra_crop_cache"
POSE_BASE_DIR = ROOT / "outputs/action-recognition-v6-m3-hardneg"
REG_PATH = ROOT / "configs/models/model_registry.json"

STRICT_F0_ALPHAS: dict[str, float] = {
    "punch_head": 0.25,
    "punch_body": 0.0,
    "kick_leg": 0.15,
    "kick_body": 0.1,
    "kick_head": 0.4,
    "other_strike": 0.6,
}

POSE_MODEL_DIRS = {
    0: POSE_BASE_DIR / "v6_m3_attentive_tcn",
    1: POSE_BASE_DIR / "v6_m3_attentive_tcn_fold1",
    2: POSE_BASE_DIR / "v6_m3_attentive_tcn_fold2",
}


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def _rel_video_path(vid_path: str) -> str:
    p = Path(vid_path)
    try:
        rel = p.resolve().relative_to(ROOT.resolve())
        return rel.as_posix()
    except ValueError:
        norm = vid_path.replace("\\", "/")
        marker = "data/"
        idx = norm.lower().find(marker)
        if idx >= 0:
            return norm[idx:]
        return norm


def _safe_cache_name(vid_path: str) -> str:
    rel = _rel_video_path(vid_path)
    return rel.replace("/", "__").replace("\\", "__").replace(".mp4", "") + ".npz"


def _extra_cache_name(vid_path: str) -> str:
    rel = _rel_video_path(vid_path)
    long_name = rel.replace("/", "__").replace("\\", "__").replace(".mp4", "") + ".npz"
    if len(str(EXTRA_CACHE_DIR / long_name)) < 235:
        return long_name
    h = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]
    stem = Path(rel).stem[:40]
    return f"{h}__{stem}.npz"


def select_balanced_train(train: list[dict], seed: int = 20261021) -> list[dict]:
    rng = random.Random(seed)
    minority, punch_head_only, hard_negs, easy_negs = [], [], [], []
    for s in train:
        if s["sample_type"] == "confirmed_no_strike":
            if "hard_neg" in s["sample_id"]:
                hard_negs.append(s)
            else:
                easy_negs.append(s)
        else:
            lbls = set(s.get("target_labels", []))
            if lbls and lbls != {"punch_head"}:
                minority.append(s)
            else:
                punch_head_only.append(s)
    selected = list(minority)
    selected.extend(rng.sample(punch_head_only, min(1100, len(punch_head_only))))
    selected.extend(rng.sample(hard_negs, min(1000, len(hard_negs))))
    selected.extend(rng.sample(easy_negs, min(500, len(easy_negs))))
    return selected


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


def _decode_video_missing(
    rel_vid: str,
    missing_tasks: list[dict],
    spec: PoseFeatureSpec,
    existing_clips: list[np.ndarray],
    existing_ids: list[str],
    existing_attempted: list[str],
) -> tuple[str, list[np.ndarray], list[str], int]:
    """Decode only missing_tasks for one video and merge into EXTRA_CACHE_DIR atomically."""
    pidx = _pose_index(ROOT / missing_tasks[0]["pose_path"])
    cap = cv2.VideoCapture(str(ROOT / rel_vid))
    new_clips: list[np.ndarray] = []
    new_ids: list[str] = []
    if cap.isOpened():
        try:
            fcount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            max_fi = fcount - 1 if fcount > 0 else None
            bounded = [(s, _sampled_indices(s, spec, steps=13, max_frame_index=max_fi)) for s in missing_tasks]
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
            new_clips.append(np.stack(frames, axis=0).astype(np.uint8))
            new_ids.append(s["sample_id"])

    merged_clips = existing_clips + new_clips
    merged_ids = existing_ids + new_ids
    merged_attempted = sorted(set(existing_attempted) | {s["sample_id"] for s in missing_tasks})

    extra_file = EXTRA_CACHE_DIR / _extra_cache_name(rel_vid)
    tmp_file = extra_file.with_suffix(".npz.tmp")
    clips_arr = (
        np.stack(merged_clips, axis=0)
        if merged_clips
        else np.zeros((0, 13, 182, 182, 3), dtype=np.uint8)
    )
    with tmp_file.open("wb") as fh:
        np.savez(
            fh,
            clips=clips_arr,
            sample_ids=np.asarray(merged_ids, dtype=str),
            attempted_ids=np.asarray(merged_attempted, dtype=str),
        )
    tmp_file.replace(extra_file)
    return rel_vid, new_clips, new_ids, len(missing_tasks)


def load_or_decode_crops(samples: list[dict], spec: PoseFeatureSpec, max_workers: int = 4) -> tuple[np.ndarray, list[str]]:
    EXTRA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict]] = {}
    for s in samples:
        grouped.setdefault(_rel_video_path(s["video_path"]), []).append(s)

    kept_clips: list[np.ndarray] = []
    kept_ids: list[str] = []
    to_decode = []
    t0 = time.time()
    cache_hits = 0

    for rel_vid, tasks in sorted(grouped.items()):
        req_set = {s["sample_id"] for s in tasks}
        found_ids: set[str] = set()
        attempted_ids: set[str] = set()
        extra_clips: list[np.ndarray] = []
        extra_ids: list[str] = []
        extra_attempted: list[str] = []

        # 1) Check Fold 0 read-only cache
        f0_file = F0_CACHE_DIR / _safe_cache_name(rel_vid)
        if f0_file.is_file():
            with np.load(f0_file, allow_pickle=False) as arr:
                c_clips = arr["clips"]
                c_ids = [str(x) for x in arr["sample_ids"].tolist()]
            for clip, sid in zip(c_clips, c_ids):
                found_ids.add(sid)
                if sid in req_set:
                    kept_clips.append(clip)
                    kept_ids.append(sid)
                    cache_hits += 1

        # 2) Check shared extra cache
        ex_file = EXTRA_CACHE_DIR / _extra_cache_name(rel_vid)
        if not ex_file.is_file():
            alt = EXTRA_CACHE_DIR / _safe_cache_name(rel_vid)
            if alt.is_file():
                ex_file = alt
        if ex_file.is_file():
            with np.load(ex_file, allow_pickle=False) as arr:
                ex_clips_arr = arr["clips"]
                extra_ids = [str(x) for x in arr["sample_ids"].tolist()]
                extra_clips = [ex_clips_arr[i] for i in range(len(extra_ids))]
                if "attempted_ids" in arr.files:
                    extra_attempted = [str(x) for x in arr["attempted_ids"].tolist()]
                else:
                    extra_attempted = list(extra_ids)
            attempted_ids.update(extra_attempted)
            for clip, sid in zip(extra_clips, extra_ids):
                if sid not in found_ids and sid in req_set:
                    kept_clips.append(clip)
                    kept_ids.append(sid)
                    cache_hits += 1
                found_ids.add(sid)

        missing = [s for s in tasks if s["sample_id"] not in found_ids and s["sample_id"] not in attempted_ids]
        if missing:
            to_decode.append((rel_vid, missing, extra_clips, extra_ids, extra_attempted))

    print(
        f"  [Crop] Cache scan done in {time.time()-t0:.1f}s | hits={cache_hits} | videos_to_decode={len(to_decode)} "
        f"(missing_clips={sum(len(x[1]) for x in to_decode)})",
        flush=True,
    )

    if to_decode:
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(_decode_video_missing, rel_vid, missing, spec, ex_c, ex_i, ex_a)
                for rel_vid, missing, ex_c, ex_i, ex_a in to_decode
            ]
            for fut in concurrent.futures.as_completed(futs):
                rel_vid, new_clips, new_ids, n_req = fut.result()
                kept_clips.extend(new_clips)
                kept_ids.extend(new_ids)
                done += 1
                print(
                    f"  [Crop] {done}/{len(to_decode)} DECODED {Path(rel_vid).name} ({len(new_ids)}/{n_req} clips) | "
                    f"total={len(kept_ids)} | {time.time()-t0:.0f}s",
                    flush=True,
                )

    return np.stack(kept_clips, axis=0), kept_ids


def to_model_tensor(batch_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = batch_u8.to(device=device, dtype=torch.float32).permute(0, 4, 1, 2, 3) / 255.0
    mean = torch.tensor([0.45, 0.45, 0.45], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def run_fold(fold: int, samples: list[dict], device: torch.device) -> dict:
    t_fold = time.time()
    out_dir = BASE_OUT / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261021 + fold)

    train_full = select_pose_samples(samples, split="train", validation_fold=fold, negative_ratio=2.0, seed=20261021)
    val_full = select_pose_samples(samples, split="validation", validation_fold=fold, negative_ratio=2.0, seed=20261022)
    train_sub = select_balanced_train(train_full, seed=20261021)
    split = len(train_full)

    print(f"\n========== FOLD {fold} ==========", flush=True)
    print(f"[OOF F{fold}] train_sub={len(train_sub)}/{len(train_full)}, val={len(val_full)}", flush=True)

    spec = PoseFeatureSpec(steps=32, context_seconds=0.8)
    by_sid = {s["sample_id"]: s for s in train_sub + val_full}
    tr_ids_set = {s["sample_id"] for s in train_sub}
    all_clips_u8, kept_ids = load_or_decode_crops(train_sub + val_full, spec, max_workers=4)

    tr_idx = [i for i, sid in enumerate(kept_ids) if sid in tr_ids_set]
    va_idx = [i for i, sid in enumerate(kept_ids) if sid not in tr_ids_set]
    print(f"[OOF F{fold}] Usable clips: train={len(tr_idx)}, val={len(va_idx)}", flush=True)

    y_tr = np.asarray([by_sid[kept_ids[i]]["target"] for i in tr_idx], dtype=np.float32)
    m_tr = np.asarray([by_sid[kept_ids[i]]["target_mask"] for i in tr_idx], dtype=np.float32)
    y_va = np.asarray([by_sid[kept_ids[i]]["target"] for i in va_idx], dtype=np.float32)
    m_va = np.asarray([by_sid[kept_ids[i]]["target_mask"] for i in va_idx], dtype=bool)

    cfg = yaml.safe_load((ROOT / "configs/models/strike_x3d_s.yaml").read_text(encoding="utf-8"))
    ext = cfg["extractor"]
    base = build_model(ROOT / ext["weights_path"], ext["weights_sha256"])
    backbone = base.backbone
    for p in backbone.parameters():
        p.requires_grad = False
    for name, p in backbone.named_parameters():
        if name.startswith("blocks.4"):
            p.requires_grad = True
    emb_dim = int(base.embedding_dim) if hasattr(base, "embedding_dim") else 2048
    head = nn.Sequential(nn.Dropout(0.4), nn.Linear(emb_dim, len(ACTION_CLASSES))).to(device)
    base = base.to(device)

    pos_w = []
    for c in range(len(ACTION_CLASSES)):
        known = m_tr[:, c] > 0
        pos = y_tr[known, c].sum()
        neg = known.sum() - pos
        pos_w.append(min(15.0, float(neg / max(pos, 1.0))))
    pos_w_t = torch.tensor(pos_w, device=device, dtype=torch.float32)

    bb_params = [p for p in backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.5e-4, "weight_decay": 0.05},
        {"params": head.parameters(), "lr": 1e-3, "weight_decay": 0.05},
    ])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(all_clips_u8[tr_idx]), torch.from_numpy(y_tr), torch.from_numpy(m_tr)),
        batch_size=12,
        shuffle=True,
    )
    va_loader = DataLoader(TensorDataset(torch.from_numpy(all_clips_u8[va_idx])), batch_size=16, shuffle=False)

    best_f1 = -1.0
    best_probs = None
    best_met = None
    best_state = None
    stale = 0
    history = []

    for ep in range(1, 13):
        t_ep = time.time()
        base.train()
        head.train()
        losses = []
        for bc, by, bm in tr_loader:
            x = to_model_tensor(bc, device)
            by, bm = by.to(device), bm.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = head(base.embeddings(x))
                bce = nn.functional.binary_cross_entropy_with_logits(logits, by, pos_weight=pos_w_t, reduction="none")
                loss = (bce * bm).sum() / bm.sum().clamp(min=1.0)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))

        base.eval()
        head.eval()
        preds = []
        with torch.no_grad():
            for (bc,) in va_loader:
                x = to_model_tensor(bc, device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = head(base.embeddings(x))
                preds.append(torch.sigmoid(logits.float()).cpu().numpy())
        va_probs = np.concatenate(preds, axis=0)
        thr = optimize_thresholds(y_va, va_probs, m_va)
        met = multilabel_metrics(y_va, va_probs, m_va, thr)
        f1 = float(met["primary_macro_f1"] or 0.0)
        ap = float(met["primary_macro_average_precision"] or 0.0)
        print(
            f"  [F{fold} FT] Ep {ep:02d} ({time.time()-t_ep:.1f}s) | loss={np.mean(losses):.4f} | "
            f"RGB F1={f1:.4f} | all={met['all_class_macro_f1']:.4f} | AP={ap:.4f}",
            flush=True,
        )
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "primary_macro_f1": f1, "all_class_macro_f1": met["all_class_macro_f1"], "primary_AP": ap})
        if f1 > best_f1:
            best_f1 = f1
            best_probs = va_probs.copy()
            best_met = met
            best_state = {
                "backbone_block4": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items() if k.startswith("blocks.4")},
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            }
            stale = 0
        else:
            stale += 1
            if stale >= 4:
                break

    ckpt_path = out_dir / "x3d_ft_best.pt"
    torch.save(best_state, ckpt_path)
    va_ids_list = [kept_ids[i] for i in va_idx]
    np.savez(out_dir / "val_probs.npz", probs=best_probs, sample_ids=np.asarray(va_ids_list, dtype=str))

    # Strict OOF fusion evaluation on FULL fold validation set using Pose checkpoint for this fold
    pose_dir = POSE_MODEL_DIRS[fold]
    pose_npz = POSE_BASE_DIR / f"fold{fold}_features/pose_features.npz"
    pckpt = torch.load(pose_dir / "candidate.pt", map_location="cpu", weights_only=False)
    pmodel = build_torch_model(pckpt["name"], int(pckpt["feature_dim"]), len(pckpt["classes"]), **pckpt["parameters"])
    pmodel.load_state_dict(pckpt["state_dict"])
    pmodel.eval()
    with np.load(pose_npz, allow_pickle=False) as arr:
        px = torch.from_numpy(arr["features"][split:, :, :int(pckpt["feature_dim"])])
        pfm = torch.from_numpy(arr["frame_mask"][split:, :, 0])
        py_va = arr["target"][split:].astype(np.float32)
        pm_va = arr["target_mask"][split:].astype(bool)
    with torch.no_grad():
        pose_p = torch.sigmoid(pmodel(px, pfm)).numpy()

    ft_by_id = {va_ids_list[i]: best_probs[i] for i in range(len(va_ids_list))}
    rgb_full_p = np.zeros_like(pose_p)
    pres_full = np.zeros(len(val_full), dtype=bool)
    for i, s in enumerate(val_full):
        v = ft_by_id.get(s["sample_id"])
        if v is not None:
            rgb_full_p[i] = v
            pres_full[i] = True

    pose_thr = optimize_thresholds(py_va, pose_p, pm_va)
    pose_met = multilabel_metrics(py_va, pose_p, pm_va, pose_thr)

    fused_p = pose_p.copy()
    for ci, cls in enumerate(ACTION_CLASSES):
        a = STRICT_F0_ALPHAS[cls]
        if a > 0.0:
            fused_p[:, ci] = np.where(pres_full, (1.0 - a) * pose_p[:, ci] + a * rgb_full_p[:, ci], pose_p[:, ci])
    fused_thr = optimize_thresholds(py_va, fused_p, pm_va)
    fused_met = multilabel_metrics(py_va, fused_p, pm_va, fused_thr)

    elapsed = time.time() - t_fold
    print(f"\n=== FOLD {fold} STRICT OOF SUMMARY ({elapsed/60:.1f} min) ===", flush=True)
    print(f"  Pose-only : primary={pose_met['primary_macro_f1']:.4f} | all={pose_met['all_class_macro_f1']:.4f} | AP={pose_met['primary_macro_average_precision']:.4f}", flush=True)
    print(f"  FT Fusion : primary={fused_met['primary_macro_f1']:.4f} | all={fused_met['all_class_macro_f1']:.4f} | AP={fused_met['primary_macro_average_precision']:.4f}", flush=True)
    for cls in ACTION_CLASSES:
        p_c = pose_met["classes"][cls]
        f_c = fused_met["classes"][cls]
        print(
            f"    {cls:13s} a={STRICT_F0_ALPHAS[cls]:.2f} | F1 {p_c['f1']:.4f}->{f_c['f1']:.4f} ({f_c['f1']-p_c['f1']:+.4f}) | "
            f"AP {p_c['average_precision']:.4f}->{f_c['average_precision']:.4f} ({f_c['average_precision']-p_c['average_precision']:+.4f})",
            flush=True,
        )

    fold_report = {
        "schema_version": "x3d_ft_fast_oof_fold_v1",
        "fold": fold,
        "elapsed_seconds": round(elapsed, 1),
        "train_clips_used": len(tr_idx),
        "val_clips_covered_rgb": len(va_idx),
        "val_total": len(val_full),
        "per_class_alpha_strict_f0": STRICT_F0_ALPHAS,
        "rgb_only_ft_metrics": best_met,
        "pose_only_metrics": pose_met,
        "ft_fusion_strict_metrics": fused_met,
        "history": history,
        "checkpoint_sha256_prefix": sha12(ckpt_path),
    }
    (out_dir / "report.json").write_text(json.dumps(fold_report, indent=2), encoding="utf-8")
    return fold_report


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[X3D-FT Fast OOF] device={device}", flush=True)
    samples = read_samples(ROOT / "data/processed/datasets/action_recognition_v6/samples.jsonl")

    f0_report = json.loads((BASE_OUT / "fold0/report.json").read_text(encoding="utf-8"))
    f1_report = run_fold(1, samples, device)
    f2_report = run_fold(2, samples, device)

    fold_entries = [
        {
            "fold": 0,
            "train_clips_used": 3660,
            "val_clips_covered_rgb": f0_report["val_covered_rgb"],
            "val_total": f0_report["val_total"],
            "pose_only": f0_report["pose_only_metrics"],
            "ft_fusion": f0_report["ft_fusion_metrics"],
            "checkpoint_sha256_prefix": f0_report["checkpoint_sha256_prefix"],
        },
        {
            "fold": 1,
            "train_clips_used": f1_report["train_clips_used"],
            "val_clips_covered_rgb": f1_report["val_clips_covered_rgb"],
            "val_total": f1_report["val_total"],
            "pose_only": f1_report["pose_only_metrics"],
            "ft_fusion": f1_report["ft_fusion_strict_metrics"],
            "checkpoint_sha256_prefix": f1_report["checkpoint_sha256_prefix"],
        },
        {
            "fold": 2,
            "train_clips_used": f2_report["train_clips_used"],
            "val_clips_covered_rgb": f2_report["val_clips_covered_rgb"],
            "val_total": f2_report["val_total"],
            "pose_only": f2_report["pose_only_metrics"],
            "ft_fusion": f2_report["ft_fusion_strict_metrics"],
            "checkpoint_sha256_prefix": f2_report["checkpoint_sha256_prefix"],
        },
    ]

    def mean_metric(key: str, block: str) -> float:
        return float(np.mean([float(e[block][key]) for e in fold_entries]))

    def mean_cls(cls: str, metric: str, block: str) -> float:
        return float(np.mean([float(e[block]["classes"][cls][metric]) for e in fold_entries]))

    mean_pose = {
        "primary_macro_f1": round(mean_metric("primary_macro_f1", "pose_only"), 4),
        "all_class_macro_f1": round(mean_metric("all_class_macro_f1", "pose_only"), 4),
        "primary_macro_average_precision": round(mean_metric("primary_macro_average_precision", "pose_only"), 4),
        "per_class_f1": {c: round(mean_cls(c, "f1", "pose_only"), 4) for c in ACTION_CLASSES},
        "per_class_ap": {c: round(mean_cls(c, "average_precision", "pose_only"), 4) for c in ACTION_CLASSES},
    }
    mean_ft = {
        "primary_macro_f1": round(mean_metric("primary_macro_f1", "ft_fusion"), 4),
        "all_class_macro_f1": round(mean_metric("all_class_macro_f1", "ft_fusion"), 4),
        "primary_macro_average_precision": round(mean_metric("primary_macro_average_precision", "ft_fusion"), 4),
        "per_class_f1": {c: round(mean_cls(c, "f1", "ft_fusion"), 4) for c in ACTION_CLASSES},
        "per_class_ap": {c: round(mean_cls(c, "average_precision", "ft_fusion"), 4) for c in ACTION_CLASSES},
    }

    oof_report = {
        "schema_version": "x3d_ft_fast_oof_v1",
        "per_class_alpha_strict_f0": STRICT_F0_ALPHAS,
        "folds": fold_entries,
        "mean_3_folds_pose_only": mean_pose,
        "mean_3_folds_ft_fusion": mean_ft,
    }
    oof_path = BASE_OUT / "oof_validation_report.json"
    oof_path.write_text(json.dumps(oof_report, indent=2), encoding="utf-8")

    print("\n========== 3-FOLD STRICT OOF MEAN ==========", flush=True)
    print(f"  Pose-only (v6-alpha-night) : primary={mean_pose['primary_macro_f1']:.4f} | all={mean_pose['all_class_macro_f1']:.4f} | AP={mean_pose['primary_macro_average_precision']:.4f}", flush=True)
    print(f"  FT Fusion (v6-x3d-ft-fast) : primary={mean_ft['primary_macro_f1']:.4f} | all={mean_ft['all_class_macro_f1']:.4f} | AP={mean_ft['primary_macro_average_precision']:.4f}", flush=True)
    for c in ACTION_CLASSES:
        print(
            f"    {c:13s} | F1 {mean_pose['per_class_f1'][c]:.4f}->{mean_ft['per_class_f1'][c]:.4f} "
            f"({mean_ft['per_class_f1'][c]-mean_pose['per_class_f1'][c]:+.4f}) | "
            f"AP {mean_pose['per_class_ap'][c]:.4f}->{mean_ft['per_class_ap'][c]:.4f} "
            f"({mean_ft['per_class_ap'][c]-mean_pose['per_class_ap'][c]:+.4f})",
            flush=True,
        )

    # Register v6-x3d-ft-fast-oof without touching any prior version
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    reg["versions"] = [v for v in reg["versions"] if v.get("version") != "v6-x3d-ft-fast-oof"]
    reg["versions"].append({
        "version": "v6-x3d-ft-fast-oof",
        "run_id": "v6_x3d_ft_fast_strict_oof_fold0..2",
        "stage": "staging",
        "annotation_methodology": "v6_alpha_night_pose_plus_x3ds_block4_finetuned_fp16_strict_oof_fold0_alphas",
        "dataset_config": "configs/models/action_recognition_v6.yaml",
        "pose_base_version": "v6-alpha-night",
        "per_class_alpha": STRICT_F0_ALPHAS,
        "metrics_mean_3_folds": mean_ft,
        "folds": {
            f"fold{e['fold']}": {
                "val_clips_covered_rgb": e["val_clips_covered_rgb"],
                "val_total": e["val_total"],
                "primary_macro_f1": round(float(e["ft_fusion"]["primary_macro_f1"]), 4),
                "all_class_macro_f1": round(float(e["ft_fusion"]["all_class_macro_f1"]), 4),
                "primary_macro_average_precision": round(float(e["ft_fusion"]["primary_macro_average_precision"]), 4),
                "checkpoint_sha256_prefix": e["checkpoint_sha256_prefix"],
            }
            for e in fold_entries
        },
        "oof_validation_report": "outputs/action-recognition-v6-x3d-ft-fast/oof_validation_report.json",
        "oof_validation_report_sha256_prefix": sha12(oof_path),
        "notes": "Validación OOF estricta en Folds 0, 1 y 2 re-entrenando X3D-S blocks.4 en cada fold y aplicando los alphas congelados de Fold 0.",
    })
    REG_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    print(f"\nSaved {oof_path} and registered v6-x3d-ft-fast-oof in model_registry.json", flush=True)


if __name__ == "__main__":
    main()
