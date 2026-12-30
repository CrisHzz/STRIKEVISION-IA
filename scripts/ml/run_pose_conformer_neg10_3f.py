"""Train PoseConformer (steps=32, context_seconds=0.8, neg=10.0) on Folds 1 & 2
and evaluate the 3-fold ensemble (+ 6-ckpt AttentivePoseTCN + PoseConformer ensemble)
against v6-neg10 (production_candidate) on the fixed locked test set (n=6,951).

Zero test peeking: strictly uses OOF validation thresholds.
Registers new models ONLY as `staging` in configs/models/model_registry.json.
Does NOT modify `v6-neg10` or any earlier registry entry.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.features import PoseFeatureSpec
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.training import read_samples, run_temporal_model

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
DATASET_ROOT = ROOT / "data/processed/datasets/action_recognition_v6"
GATE_DIR = ROOT / "outputs/action-recognition-v6-test-gate"
NEG10_BASE = ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10"
CONFORMER_BASE = ROOT / "outputs/action-recognition-v6-m3-conformer-neg10"
REG_PATH = ROOT / "configs/models/model_registry.json"

SEED = 20261021
NEG_RATIO = 10.0
ASL_LOSS = {
    "name": "asl",
    "gamma_positive": 0.0,
    "gamma_negative": 2.0,
    "negative_clip": 0.05,
    "use_pos_weight": True,
}
AUG_32 = {
    "mirror_probability": 0.5,
    "jitter_steps": 2,
    "speed_range": [0.85, 1.15],
    "joint_dropout": 0.04,
    "frame_dropout": 0.03,
    "noise_std": 0.005,
}


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def predict_ckpt(ckpt_path: Path, px: np.ndarray, pfm: np.ndarray, batch_size: int = 512) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fdim = int(ckpt["feature_dim"])
    model = build_torch_model(ckpt["name"], fdim, len(ckpt["classes"]), **ckpt["parameters"])
    model.load_state_dict(ckpt["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(px), batch_size):
            bx = torch.from_numpy(px[start:start + batch_size, :, :fdim]).to(device)
            bm = torch.from_numpy(pfm[start:start + batch_size]).to(device)
            preds.append(torch.sigmoid(model(bx, bm)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def load_val_thr(report_path: Path) -> np.ndarray:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    t = rep.get("metrics", {}).get("thresholds") or rep.get("thresholds")
    return np.asarray([float(t[c]) for c in ACTION_CLASSES], dtype=np.float32)


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)

    samples = read_samples(DATASET_ROOT / "samples.jsonl")
    spec_32 = PoseFeatureSpec(steps=32, context_seconds=0.8, version="biomechanics_v1")

    conformer_dirs = [
        CONFORMER_BASE / "v6_m3_conformer_neg10",
        CONFORMER_BASE / "v6_m3_conformer_neg10_fold1_fold1",
        CONFORMER_BASE / "v6_m3_conformer_neg10_fold2_fold2",
    ]
    neg10_dirs = [
        NEG10_BASE / "v6_m3_attentive_tcn_neg10",
        NEG10_BASE / "v6_m3_attentive_tcn_neg10_fold1_fold1",
        NEG10_BASE / "v6_m3_attentive_tcn_neg10_fold2_fold2",
    ]

    for fold in (1, 2):
        out_dir = conformer_dirs[fold]
        cache_dir = NEG10_BASE / f"fold{fold}_features"
        if not (out_dir / "candidate.pt").is_file():
            t_f = time.time()
            print(f"\n========== TRAINING conformer_32 FOLD {fold} ==========", flush=True)
            rep = run_temporal_model(
                ROOT, samples, out_dir,
                name="conformer",
                validation_fold=fold,
                negative_ratio=NEG_RATIO,
                seed=SEED,
                spec=spec_32,
                max_epochs=50,
                patience=12,
                feature_cache_dir=cache_dir,
                loss=ASL_LOSS,
                augmentation=AUG_32,
                compress_biomechanics=False,
                legacy_pose_input=True,
                device=device,
                epoch_callback=lambda epoch, score: print(f"  Epoch {epoch:2d}: primary_macro_f1={score:.4f}", flush=True),
            )
            print(
                f"[conformer_32 F{fold}] Done in {(time.time()-t_f)/60:.1f} min | val F1={rep['metrics']['primary_macro_f1']:.4f} | "
                f"all={rep['metrics']['all_class_macro_f1']:.4f} | AP={rep['metrics']['primary_macro_average_precision']:.4f}",
                flush=True,
            )
        else:
            print(f"[conformer_32 F{fold}] Already exists, skipping.", flush=True)

    # Evaluate on fixed locked test set (n=6,951)
    with np.load(GATE_DIR / "pose_features.npz", allow_pickle=False) as arr:
        px = arr["features"]
        pfm = arr["frame_mask"][:, :, 0]
    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        y = arr["y_test"].astype(np.float32)
        m = arr["m_test"].astype(bool)
        fights = arr["fights"]

    tcn_p = np.mean(np.stack([predict_ckpt(d / "candidate.pt", px, pfm) for d in neg10_dirs], axis=0), axis=0)
    conf_p = np.mean(np.stack([predict_ckpt(d / "candidate.pt", px, pfm) for d in conformer_dirs], axis=0), axis=0)
    combo_p = 0.5 * tcn_p + 0.5 * conf_p

    thr_tcn = np.mean(np.stack([load_val_thr(d / "report.json") for d in neg10_dirs], axis=0), axis=0)
    thr_conf = np.mean(np.stack([load_val_thr(d / "report.json") for d in conformer_dirs], axis=0), axis=0)
    thr_combo = 0.5 * thr_tcn + 0.5 * thr_conf

    met_tcn = multilabel_metrics(y, tcn_p, m, thr_tcn)
    met_conf = multilabel_metrics(y, conf_p, m, thr_conf)
    met_conf_orc = multilabel_metrics(y, conf_p, m, optimize_thresholds(y, conf_p, m))
    met_combo = multilabel_metrics(y, combo_p, m, thr_combo)
    met_combo_orc = multilabel_metrics(y, combo_p, m, optimize_thresholds(y, combo_p, m))

    per_fight = {}
    for fid in sorted(set(fights.tolist())):
        sel = fights == fid
        per_fight[fid] = {
            "samples": int(sel.sum()),
            "v6_neg10_3f_ap": round(float(multilabel_metrics(y[sel], tcn_p[sel], m[sel], thr_tcn)["primary_macro_average_precision"]), 4),
            "v6_conformer_neg10_3f_ap": round(float(multilabel_metrics(y[sel], conf_p[sel], m[sel], thr_conf)["primary_macro_average_precision"]), 4),
            "combo_tcn_conf_6ckpt_ap": round(float(multilabel_metrics(y[sel], combo_p[sel], m[sel], thr_combo)["primary_macro_average_precision"]), 4),
        }

    conf_folds_info = {}
    for i, d in enumerate(conformer_dirs):
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        conf_folds_info[f"fold{i}"] = {
            "checkpoint_sha256_prefix": sha12(d / "candidate.pt"),
            "val_primary_macro_f1": round(float(rep["metrics"]["primary_macro_f1"]), 4),
            "val_all_class_macro_f1": round(float(rep["metrics"]["all_class_macro_f1"]), 4),
            "val_primary_macro_average_precision": round(float(rep["metrics"]["primary_macro_average_precision"]), 4),
        }
    mean_oof_conf = {
        "primary_macro_f1": round(float(np.mean([v["val_primary_macro_f1"] for v in conf_folds_info.values()])), 4),
        "all_class_macro_f1": round(float(np.mean([v["val_all_class_macro_f1"] for v in conf_folds_info.values()])), 4),
        "primary_macro_average_precision": round(float(np.mean([v["val_primary_macro_average_precision"] for v in conf_folds_info.values()])), 4),
    }

    report = {
        "schema_version": "v6_conformer_neg10_3f_report_v1",
        "elapsed_seconds": round(time.time() - t0, 1),
        "test_samples": int(len(y)),
        "v6_neg10_3f_oof_thr": met_tcn,
        "v6_conformer_neg10_3f_oof_thr": met_conf,
        "v6_conformer_neg10_3f_oracle_diag": met_conf_orc,
        "combo_tcn_conformer_6ckpt_oof_thr": met_combo,
        "combo_tcn_conformer_6ckpt_oracle_diag": met_combo_orc,
        "v6_conformer_neg10_folds_oof": conf_folds_info,
        "v6_conformer_neg10_mean_3f_oof": mean_oof_conf,
        "per_fight_ap": per_fight,
    }
    out_path = GATE_DIR / "v6_conformer_neg10_3f_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Register as staging ONLY — do NOT modify v6-neg10 or any earlier version.
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    new_versions = {"v6-conformer-neg10", "v6-tcn-conformer-neg10"}
    reg["versions"] = [v for v in reg["versions"] if v.get("version") not in new_versions]
    reg["versions"].append({
        "version": "v6-conformer-neg10",
        "run_id": "v6_m3_conformer_neg10_fold0..2",
        "stage": "staging",
        "annotation_methodology": "direct_v1_plus_ns2_r1_plus_mined_hard_no_strike_3872_pose_conformer_asl_neg10",
        "dataset_config": "configs/models/action_recognition_v6.yaml",
        "training_config": "configs/models/action_training_v6_m3_conformer_neg10.yaml",
        "metrics_mean_3_folds": mean_oof_conf,
        "metrics_locked_test": {
            "test_samples": int(len(y)),
            "primary_macro_average_precision": round(float(met_conf["primary_macro_average_precision"]), 4),
            "primary_macro_f1_oof_thr": round(float(met_conf["primary_macro_f1"]), 4),
            "all_class_macro_f1_oof_thr": round(float(met_conf["all_class_macro_f1"]), 4),
            "primary_macro_f1_oracle_diag": round(float(met_conf_orc["primary_macro_f1"]), 4),
            "per_fight_ap": {k: v["v6_conformer_neg10_3f_ap"] for k, v in per_fight.items()},
            "report_path": "outputs/action-recognition-v6-test-gate/v6_conformer_neg10_3f_report.json",
            "report_sha256_prefix": sha12(out_path),
        },
        "folds": conf_folds_info,
        "notes": "PoseConformer ligero (3 bloques Macaron Conformer + depthwise conv k=7 + MHA 4 cabezas + pooling atencion/pico) con steps=32, context_seconds=0.8, legacy_pose_input=true, augmentation y ASL (neg=10.0) en 3 folds. Staging pendiente de revision vs v6-neg10.",
    })
    reg["versions"].append({
        "version": "v6-tcn-conformer-neg10",
        "run_id": "v6_m3_tcn_plus_conformer_neg10_6ckpt",
        "stage": "staging",
        "annotation_methodology": "ensemble_mean_3f_attentive_pose_tcn_plus_3f_pose_conformer_asl_neg10",
        "dataset_config": "configs/models/action_recognition_v6.yaml",
        "training_config": "configs/models/action_training_v6_m3_conformer_neg10.yaml",
        "metrics_locked_test": {
            "test_samples": int(len(y)),
            "primary_macro_average_precision": round(float(met_combo["primary_macro_average_precision"]), 4),
            "primary_macro_f1_oof_thr": round(float(met_combo["primary_macro_f1"]), 4),
            "all_class_macro_f1_oof_thr": round(float(met_combo["all_class_macro_f1"]), 4),
            "primary_macro_f1_oracle_diag": round(float(met_combo_orc["primary_macro_f1"]), 4),
            "per_fight_ap": {k: v["combo_tcn_conf_6ckpt_ap"] for k, v in per_fight.items()},
            "report_path": "outputs/action-recognition-v6-test-gate/v6_conformer_neg10_3f_report.json",
            "report_sha256_prefix": sha12(out_path),
        },
        "notes": "Ensamble de 6 checkpoints (promedio simple de probabilidades y umbrales OOF): 3 folds v6-neg10 (AttentivePoseTCN) + 3 folds v6-conformer-neg10 (PoseConformer), cero test peeking. Staging pendiente de revision vs v6-neg10.",
    })
    REG_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    print("\n========== LOCKED TEST GATE 3-FOLD (n=6,951, ZERO TEST PEEKING) ==========", flush=True)
    print(f"  v6-neg10               (3F)    | AP={met_tcn['primary_macro_average_precision']:.4f} | F1(OOF)={met_tcn['primary_macro_f1']:.4f}", flush=True)
    print(f"  v6-conformer-neg10     (3F)    | AP={met_conf['primary_macro_average_precision']:.4f} | F1(OOF)={met_conf['primary_macro_f1']:.4f} (all={met_conf['all_class_macro_f1']:.4f}) | F1(oracle)={met_conf_orc['primary_macro_f1']:.4f}", flush=True)
    print(f"  v6-tcn-conformer-neg10 (6ckpt) | AP={met_combo['primary_macro_average_precision']:.4f} | F1(OOF)={met_combo['primary_macro_f1']:.4f} (all={met_combo['all_class_macro_f1']:.4f}) | F1(oracle)={met_combo_orc['primary_macro_f1']:.4f}", flush=True)
    print("\n--- Per-class AP & F1 (OOF thr): v6-neg10 3F -> v6-tcn-conformer 6ckpt ---", flush=True)
    for c in ACTION_CLASSES:
        p10 = met_tcn["classes"][c]
        pc = met_combo["classes"][c]
        print(
            f"  {c:13s} | AP {p10['average_precision']:.4f}->{pc['average_precision']:.4f} ({pc['average_precision']-p10['average_precision']:+.4f}) | "
            f"F1 {p10['f1']:.4f}->{pc['f1']:.4f} ({pc['f1']-p10['f1']:+.4f}) [P={pc['precision']:.3f} R={pc['recall']:.3f}]",
            flush=True,
        )
    print("\n--- Per-fight AP ---", flush=True)
    for fid, d in per_fight.items():
        print(f"  {fid:20s} | neg10_3F={d['v6_neg10_3f_ap']:.4f} | conf_3F={d['v6_conformer_neg10_3f_ap']:.4f} | combo_6ckpt={d['combo_tcn_conf_6ckpt_ap']:.4f}", flush=True)
    print(f"\nSaved {out_path} and registered staging entries ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
