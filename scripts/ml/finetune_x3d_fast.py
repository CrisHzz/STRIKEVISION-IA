"""Fast partial fine-tuning of X3D-S (blocks.4 + head) on RTX 3060 with FP16 AMP.

Builds a balanced Fold-0 subset (~4,000 train keeping all minority-class positives +
all 1,149 val clips), decodes each source video once to cache uint8 interaction crops
in RAM/disk, fine-tunes the last blocks of X3D-S with ASL/weighted BCE, and evaluates:
  1. Standalone fine-tuned X3D-S RGB
  2. Pose (v6-alpha-night) + fine-tuned X3D-S RGB blend vs v6-alpha-night-fusion
"""

from __future__ import annotations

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
OUT_DIR = ROOT / "outputs/action-recognition-v6-x3d-ft-fast/fold0"
POSE_DIR = ROOT / "outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn"
POSE_NPZ = ROOT / "outputs/action-recognition-v6-m3-hardneg/fold0_features/pose_features.npz"

MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32).reshape(1, 3, 1, 1, 1)
STD = np.array([0.225, 0.225, 0.225], dtype=np.float32).reshape(1, 3, 1, 1, 1)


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
    n_hard = min(1000, len(hard_negs))
    n_easy = min(500, len(easy_negs))
    selected.extend(rng.sample(hard_negs, n_hard))
    selected.extend(rng.sample(easy_negs, n_easy))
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


CROP_CACHE_DIR = OUT_DIR / "crop_cache"


def _safe_cache_name(rel_vid: str) -> str:
    return rel_vid.replace("/", "__").replace("\\", "__").replace(".mp4", "") + ".npz"


def extract_crops_uint8(samples: list[dict], spec: PoseFeatureSpec) -> tuple[np.ndarray, list[str]]:
    """Decode each source video once with resumable per-video uint8 cache on disk."""
    CROP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict]] = {}
    for s in samples:
        grouped.setdefault(s["video_path"], []).append(s)

    total_vids = len(grouped)
    kept_clips: list[np.ndarray] = []
    kept_ids: list[str] = []
    t0 = time.time()

    for vi, (rel_vid, tasks) in enumerate(sorted(grouped.items()), 1):
        cache_file = CROP_CACHE_DIR / _safe_cache_name(rel_vid)
        req_ids = [s["sample_id"] for s in tasks]
        req_set = set(req_ids)

        if cache_file.is_file():
            with np.load(cache_file, allow_pickle=False) as arr:
                c_clips = arr["clips"]
                c_ids = [str(x) for x in arr["sample_ids"].tolist()]
            # Verify all requested IDs were processed in this cache (empty video also cached)
            hits = 0
            for clip, sid in zip(c_clips, c_ids):
                if sid in req_set:
                    kept_clips.append(clip)
                    kept_ids.append(sid)
                    hits += 1
            print(f"  [Crop] {vi}/{total_vids} CACHED ({hits}/{len(tasks)} clips) | total={len(kept_ids)} | {time.time()-t0:.0f}s", flush=True)
            continue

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

        # Atomic per-video cache write so restarts never lose work
        tmp_file = cache_file.with_suffix(".npz.tmp")
        clips_arr = (
            np.stack(vid_clips, axis=0)
            if vid_clips
            else np.zeros((0, 13, 182, 182, 3), dtype=np.uint8)
        )
        ids_arr = np.asarray(vid_ids, dtype=str)
        with tmp_file.open("wb") as fh:
            np.savez(fh, clips=clips_arr, sample_ids=ids_arr)
        tmp_file.replace(cache_file)

        kept_clips.extend(vid_clips)
        kept_ids.extend(vid_ids)
        print(f"  [Crop] {vi}/{total_vids} DECODED ({len(vid_ids)}/{len(tasks)} clips) | total={len(kept_ids)} | {time.time()-t0:.0f}s", flush=True)

    return np.stack(kept_clips, axis=0), kept_ids


def to_model_tensor(batch_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    # (B, T, H, W, C) uint8 -> (B, C, T, H, W) float32 normalized
    x = batch_u8.to(device=device, dtype=torch.float32).permute(0, 4, 1, 2, 3) / 255.0
    mean = torch.tensor([0.45, 0.45, 0.45], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[X3D-FT Fast] device={device}", flush=True)

    samples = read_samples(ROOT / "data/processed/datasets/action_recognition_v6/samples.jsonl")
    train_full = select_pose_samples(samples, split="train", validation_fold=0, negative_ratio=2.0, seed=20261021)
    val_full = select_pose_samples(samples, split="validation", validation_fold=0, negative_ratio=2.0, seed=20261022)
    train_sub = select_balanced_train(train_full, seed=20261021)
    print(f"[X3D-FT Fast] Selected balanced train={len(train_sub)}/{len(train_full)}, val={len(val_full)}", flush=True)

    spec = PoseFeatureSpec(steps=32, context_seconds=0.8)
    print("[X3D-FT Fast] Decoding train + val interaction crops (single pass per video)...", flush=True)
    by_sid = {s["sample_id"]: s for s in train_sub + val_full}
    tr_ids_set = {s["sample_id"] for s in train_sub}
    all_clips_u8, kept_ids = extract_crops_uint8(train_sub + val_full, spec)

    tr_idx = [i for i, sid in enumerate(kept_ids) if sid in tr_ids_set]
    va_idx = [i for i, sid in enumerate(kept_ids) if sid not in tr_ids_set]
    print(f"[X3D-FT Fast] Usable clips: train={len(tr_idx)} val={len(va_idx)}", flush=True)

    y_tr = np.asarray([by_sid[kept_ids[i]]["target"] for i in tr_idx], dtype=np.float32)
    m_tr = np.asarray([by_sid[kept_ids[i]]["target_mask"] for i in tr_idx], dtype=np.float32)
    y_va = np.asarray([by_sid[kept_ids[i]]["target"] for i in va_idx], dtype=np.float32)
    m_va = np.asarray([by_sid[kept_ids[i]]["target_mask"] for i in va_idx], dtype=bool)

    # Load X3D-S backbone, unfreeze only last block (blocks.4) + replace head for 6 UFC classes
    cfg = yaml.safe_load((ROOT / "configs/models/strike_x3d_s.yaml").read_text(encoding="utf-8"))
    ext = cfg["extractor"]
    base = build_model(ROOT / ext["weights_path"], ext["weights_sha256"])
    backbone = base.backbone
    for p in backbone.parameters():
        p.requires_grad = False
    # Unfreeze blocks.4 (last residual stage)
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
    print(f"[X3D-FT Fast] Trainable backbone params={sum(p.numel() for p in bb_params):,}, head params={sum(p.numel() for p in head.parameters()):,}", flush=True)
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.5e-4, "weight_decay": 0.05},
        {"params": head.parameters(), "lr": 1e-3, "weight_decay": 0.05},
    ])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(all_clips_u8[tr_idx]), torch.from_numpy(y_tr), torch.from_numpy(m_tr)), batch_size=12, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(all_clips_u8[va_idx])), batch_size=16, shuffle=False)

    best_f1 = -1.0
    best_probs = None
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
                emb = base.embeddings(x)
                logits = head(emb)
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
        print(f"  [FT] Epoch {ep:02d} ({time.time()-t_ep:.1f}s) | loss={np.mean(losses):.4f} | RGB primary_F1={f1:.4f} | all_F1={met['all_class_macro_f1']:.4f} | AP={ap:.4f}", flush=True)
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "primary_macro_f1": f1, "all_class_macro_f1": met["all_class_macro_f1"], "primary_AP": ap})
        if f1 > best_f1:
            best_f1 = f1
            best_probs = va_probs.copy()
            best_met = met
            best_state = {"backbone_block4": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items() if k.startswith("blocks.4")}, "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= 4:
                break

    torch.save(best_state, OUT_DIR / "x3d_ft_best.pt")

    # Align fine-tuned RGB probs onto the FULL 1,149 val set (fallback to pose where RGB missing)
    ckpt = torch.load(POSE_DIR / "candidate.pt", map_location="cpu", weights_only=False)
    pmodel = build_torch_model(ckpt["name"], int(ckpt["feature_dim"]), len(ckpt["classes"]), **ckpt["parameters"])
    pmodel.load_state_dict(ckpt["state_dict"])
    pmodel.eval()
    split = len(train_full)
    with np.load(POSE_NPZ, allow_pickle=False) as arr:
        px = torch.from_numpy(arr["features"][split:, :int(ckpt["feature_dim"])])
        pfm = torch.from_numpy(arr["frame_mask"][split:, :, 0])
        py_va = arr["target"][split:].astype(np.float32)
        pm_va = arr["target_mask"][split:].astype(bool)
    with torch.no_grad():
        pose_val_p = torch.sigmoid(pmodel(px, pfm)).numpy()

    ft_by_id = {kept_ids[va_idx[k]]: best_probs[k] for k in range(len(va_idx))}
    rgb_full_p = np.zeros_like(pose_val_p)
    pres_full = np.zeros(len(val_full), dtype=bool)
    for i, s in enumerate(val_full):
        v = ft_by_id.get(s["sample_id"])
        if v is not None:
            rgb_full_p[i] = v
            pres_full[i] = True

    pose_thr = optimize_thresholds(py_va, pose_val_p, pm_va)
    pose_met = multilabel_metrics(py_va, pose_val_p, pm_va, pose_thr)

    print("\n=== Pose + Fine-tuned X3D-S RGB blend sweep (Fold 0 full 1,149 val) ===")
    print(f"  Pose-only (v6-alpha-night): primary={pose_met['primary_macro_f1']:.4f} all={pose_met['all_class_macro_f1']:.4f} AP={pose_met['primary_macro_average_precision']:.4f}")
    best_blend_f1 = -1.0
    best_blend_met = None
    best_alpha = 0.0
    for a in (0.15, 0.25, 0.35, 0.45, 0.55):
        bl = np.where(pres_full[:, None], (1.0 - a) * pose_val_p + a * rgb_full_p, pose_val_p)
        thr = optimize_thresholds(py_va, bl, pm_va)
        met = multilabel_metrics(py_va, bl, pm_va, thr)
        print(f"  alpha={a:.2f} | primary={met['primary_macro_f1']:.4f} | all={met['all_class_macro_f1']:.4f} | AP={met['primary_macro_average_precision']:.4f} | ph={met['classes']['punch_head']['f1']:.4f} pb={met['classes']['punch_body']['f1']:.4f} kl={met['classes']['kick_leg']['f1']:.4f} kb={met['classes']['kick_body']['f1']:.4f} kh={met['classes']['kick_head']['f1']:.4f}")
        if float(met["primary_macro_f1"] or 0.0) > best_blend_f1:
            best_blend_f1 = float(met["primary_macro_f1"] or 0.0)
            best_blend_met = met
            best_alpha = a

    report = {
        "schema_version": "x3d_ft_fast_v1",
        "train_clips_used": len(tr_idx),
        "val_clips_used": len(va_idx),
        "rgb_only_ft_metrics_covered_val": best_met,
        "pose_only_metrics_full_val": pose_met,
        "best_blend_alpha": best_alpha,
        "best_blend_metrics_full_val": best_blend_met,
        "history": history,
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
