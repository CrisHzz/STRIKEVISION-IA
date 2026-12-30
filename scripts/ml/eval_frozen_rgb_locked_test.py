"""Evaluate frozen X3D-S RGB (v6-alpha-night-fusion) on the locked test set.

Reuses all 4,397 cached uint8 interaction crops in
outputs/action-recognition-v6-test-gate/crop_cache/ (ZERO video decoding) and
test_predictions.npz (~2 minutes total on RTX 3060).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.strike.model import build_model

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
GATE_DIR = ROOT / "outputs/action-recognition-v6-test-gate"
CROP_CACHE_DIR = GATE_DIR / "crop_cache"
EMB_CACHE = GATE_DIR / "x3d_frozen_test_embeddings.npz"
PROBE_PT = ROOT / "outputs/action-recognition-v6-fusion/v6_alpha_night_fusion_fold0/rgb_probe.pt"
OOF_FROZEN_REPORT = ROOT / "outputs/action-recognition-v6-fusion/oof_validation_report.json"

STRICT_ALPHAS = {
    "punch_head": 0.35,
    "punch_body": 0.0,
    "kick_leg": 0.0,
    "kick_body": 0.0,
    "kick_head": 0.5,
    "other_strike": 0.5,
}


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def to_model_tensor(batch_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = batch_u8.to(device=device, dtype=torch.float32).permute(0, 4, 1, 2, 3) / 255.0
    mean = torch.tensor([0.45, 0.45, 0.45], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Frozen RGB Test] device={device}", flush=True)

    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        sample_ids = [str(x) for x in arr["sample_ids"].tolist()]
        fights = arr["fights"]
        y = arr["y_test"].astype(np.float32)
        m = arr["m_test"].astype(bool)
        pose_p = arr["pose_p"].astype(np.float32)
        pres = arr["rgb_present"].astype(bool)

    if EMB_CACHE.is_file():
        with np.load(EMB_CACHE, allow_pickle=False) as arr:
            embs = arr["embeddings"].astype(np.float32)
            emb_ids = [str(x) for x in arr["sample_ids"].tolist()]
        print(f"[Frozen RGB Test] Loaded cached embeddings: {embs.shape} ({time.time()-t0:.1f}s)", flush=True)
    else:
        clips_list, emb_ids = [], []
        for npz in sorted(CROP_CACHE_DIR.glob("*.npz")):
            with np.load(npz, allow_pickle=False) as arr:
                sids = [str(x) for x in arr["sample_ids"].tolist()]
                if sids:
                    clips_list.append(arr["clips"])
                    emb_ids.extend(sids)
        all_u8 = np.concatenate(clips_list, axis=0)
        print(f"[Frozen RGB Test] Loaded {len(emb_ids)} cached crops in {time.time()-t0:.1f}s", flush=True)

        cfg = yaml.safe_load((ROOT / "configs/models/strike_x3d_s.yaml").read_text(encoding="utf-8"))
        ext = cfg["extractor"]
        base = build_model(ROOT / ext["weights_path"], ext["weights_sha256"]).to(device).eval()
        loader = DataLoader(TensorDataset(torch.from_numpy(all_u8)), batch_size=24, shuffle=False)
        out = []
        t_inf = time.time()
        with torch.no_grad():
            for (bc,) in loader:
                x = to_model_tensor(bc, device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out.append(base.embeddings(x).float().cpu().numpy())
        embs = np.concatenate(out, axis=0).astype(np.float32)
        np.savez(EMB_CACHE, embeddings=embs, sample_ids=np.asarray(emb_ids, dtype=str))
        print(f"[Frozen RGB Test] Extracted & cached frozen X3D-S embeddings {embs.shape} in {time.time()-t_inf:.1f}s", flush=True)

    # Apply frozen linear probe saved from Fold 0
    ckpt = torch.load(PROBE_PT, map_location="cpu", weights_only=False)
    mean = np.asarray(ckpt["mean"], dtype=np.float32)
    std = np.asarray(ckpt["std"], dtype=np.float32)
    z = (embs - mean) / np.maximum(std, 1e-6)
    probe = nn.Sequential(nn.Identity(), nn.Linear(embs.shape[1], len(ACTION_CLASSES)))
    probe.load_state_dict(ckpt["state_dict"])
    probe.eval()
    with torch.no_grad():
        rgb_cov_p = torch.sigmoid(probe(torch.from_numpy(z))).numpy()

    by_id = {emb_ids[i]: rgb_cov_p[i] for i in range(len(emb_ids))}
    rgb_p = np.zeros_like(pose_p)
    pres_f = np.zeros(len(sample_ids), dtype=bool)
    for i, sid in enumerate(sample_ids):
        v = by_id.get(sid)
        if v is not None:
            rgb_p[i] = v
            pres_f[i] = True

    fused_p = pose_p.copy()
    for ci, cls in enumerate(ACTION_CLASSES):
        a = STRICT_ALPHAS[cls]
        if a > 0.0:
            fused_p[:, ci] = np.where(pres_f, (1.0 - a) * pose_p[:, ci] + a * rgb_p[:, ci], pose_p[:, ci])

    # Load frozen fusion OOF thresholds (zero test peeking)
    oof_pose = json.loads((ROOT / "outputs/action-recognition-v6-x3d-ft-fast/oof_validation_report.json").read_text(encoding="utf-8"))
    thr_pose_oof = np.mean(np.asarray([[float(f["pose_only"]["thresholds"][c]) for c in ACTION_CLASSES] for f in oof_pose["folds"]], dtype=np.float32), axis=0)
    thr_probe_f0 = np.asarray(ckpt["thresholds"], dtype=np.float32)

    met_pose = multilabel_metrics(y, pose_p, m, thr_pose_oof)
    met_frozen = multilabel_metrics(y, fused_p, m, thr_probe_f0)
    met_frozen_oracle = multilabel_metrics(y, fused_p, m, optimize_thresholds(y, fused_p, m))
    met_rgb_cov = multilabel_metrics(y[pres_f], rgb_p[pres_f], m[pres_f], optimize_thresholds(y[pres_f], rgb_p[pres_f], m[pres_f]))
    met_pose_cov = multilabel_metrics(y[pres_f], pose_p[pres_f], m[pres_f], optimize_thresholds(y[pres_f], pose_p[pres_f], m[pres_f]))

    per_fight = {}
    for fid in sorted(set(fights.tolist())):
        sel = fights == fid
        per_fight[fid] = {
            "samples": int(sel.sum()),
            "pose_only_ap": round(float(multilabel_metrics(y[sel], pose_p[sel], m[sel], thr_pose_oof)["primary_macro_average_precision"]), 4),
            "frozen_fusion_ap": round(float(multilabel_metrics(y[sel], fused_p[sel], m[sel], thr_probe_f0)["primary_macro_average_precision"]), 4),
        }

    report = {
        "schema_version": "frozen_rgb_locked_test_v1",
        "test_samples": len(sample_ids),
        "rgb_covered_samples": int(pres_f.sum()),
        "alphas_strict": STRICT_ALPHAS,
        "pose_only_oof_thr": met_pose,
        "frozen_fusion_f0_thr": met_frozen,
        "frozen_fusion_oracle_diag": met_frozen_oracle,
        "covered_only_pose_vs_frozen_rgb": {
            "pose_only": met_pose_cov,
            "frozen_rgb_only": met_rgb_cov,
        },
        "per_fight_ap": per_fight,
    }
    out_path = GATE_DIR / "frozen_rgb_locked_test.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== LOCKED TEST: v6-alpha-night (Pose) vs v6-alpha-night-fusion (Frozen X3D-S) ===", flush=True)
    print(f"  Pose-only (3F mean)         | AP={met_pose['primary_macro_average_precision']:.4f} | F1(OOF thr)={met_pose['primary_macro_f1']:.4f}", flush=True)
    print(f"  Frozen RGB Fusion (strict)  | AP={met_frozen['primary_macro_average_precision']:.4f} | F1(F0 thr)={met_frozen['primary_macro_f1']:.4f} | F1(oracle diag)={met_frozen_oracle['primary_macro_f1']:.4f}", flush=True)
    print(f"\n--- Covered subset only (n={int(pres_f.sum())}) ---", flush=True)
    print(f"  Pose-only AP={met_pose_cov['primary_macro_average_precision']:.4f} | Frozen RGB-only AP={met_rgb_cov['primary_macro_average_precision']:.4f}", flush=True)
    for ci, c in enumerate(ACTION_CLASSES):
        pa = met_pose["classes"][c]["average_precision"]
        fa = met_frozen["classes"][c]["average_precision"]
        pf1 = met_pose["classes"][c]["f1"]
        ff1 = met_frozen["classes"][c]["f1"]
        cov_rp = met_rgb_cov["classes"][c]["average_precision"]
        print(f"  {c:13s} a={STRICT_ALPHAS[c]:.2f} | AP {pa:.4f}->{fa:.4f} ({fa-pa:+.4f}) | F1 {pf1:.4f}->{ff1:.4f} ({ff1-pf1:+.4f}) | RGB-only AP(cov)={cov_rp:.4f}", flush=True)
    print("\n--- Per-fight AP ---")
    for fid, d in per_fight.items():
        print(f"  {fid:20s} | Pose AP={d['pose_only_ap']:.4f} -> Frozen Fusion AP={d['frozen_fusion_ap']:.4f}", flush=True)
    print(f"\nSaved {out_path} (sha12={sha12(out_path)}) in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
