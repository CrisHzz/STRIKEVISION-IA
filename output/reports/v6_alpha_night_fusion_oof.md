# Evidencia de Validación OOF — `v6-alpha-night-fusion`

**Fecha:** 2026-12-24  
**Modelo base de pose:** `v6-alpha-night` (`outputs/action-recognition-v6-m3-hardneg/`)  
**Rama RGB:** `X3D-S` (*interaction crop* atacante + rival, `12,550` embeddings cacheados en `outputs/action-recognition-v6-fusion/fold0/x3d_interaction_embeddings.npz`)  
**Regla de fusión (`fusion_strict`):** `punch_head = 0.35`, `kick_head = 0.50`, `other_strike = 0.50`, `punch_body = 0.00`, `kick_leg = 0.00`, `kick_body = 0.00` (fallback automático a Pose donde falta RGB).

---

## 1. Media de 3 Folds *Out-of-Fold*

| Variante | `primary_macro_f1` | `all_class_macro_f1` | `primary_AP` |
| --- | ---: | ---: | ---: |
| `v5` *(referencia previa)* | `0.3634` | `0.3064` | `0.2816` |
| `v6-alpha-night` *(pose solo)* | `0.4513` | `0.3890` | `0.3545` |
| `fusion_frozen_f0` (`kick_leg=0.10`) | `0.4576` | `0.3987` | `0.3584` |
| **`v6-alpha-night-fusion` (`strict`)** | **`0.4584`** | **`0.3994`** | **`0.3645`** |

---

## 2. Resultado por Fold (`pose_only` vs. `fusion_strict`)

| Fold | Cobertura RGB (val) | `pose_only` F1 | **`fusion_strict` F1** | Cambio F1 | `pose_only` AP | **`fusion_strict` AP** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fold 0** | `849 / 1,149` (`73.9%`) | `0.4659` | **`0.4865`** | **`+0.0206`** | `0.3781` | **`0.3966`** |
| **Fold 1** | `598 / 1,710` (`35.0%`) | `0.4435` | **`0.4472`** | **`+0.0037`** | `0.3390` | **`0.3535`** |
| **Fold 2** | `370 / 1,119` (`33.1%`) | `0.4444` | `0.4416` | `-0.0028` | `0.3464` | `0.3435` |

---

## 3. Rendimiento por Clase — Media 3 Folds (`pose_only` vs. `fusion_strict`)

| Clase | `alpha` | F1 `pose_only` | **F1 `fusion_strict`** | Cambio F1 | AP `pose_only` | **AP `fusion_strict`** | Cambio AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`punch_head`** | `0.35` | `0.6124` | **`0.6299`** | **`+0.0175`** | `0.5921` | **`0.5983`** | **`+0.0062`** |
| **`kick_head`** | `0.50` | `0.4418` | **`0.4602`** | **`+0.0184`** | `0.3045` | **`0.3484`** | **`+0.0439`** |
| **`other_strike`** | `0.50` | `0.0775` | **`0.1043`** | **`+0.0267`** | `0.0324` | **`0.0354`** | **`+0.0030`** |
| `kick_leg` | `0.00` | `0.5118` | `0.5118` | `0.0000` | `0.3822` | `0.3822` | `0.0000` |
| `kick_body` | `0.00` | `0.4362` | `0.4362` | `0.0000` | `0.3431` | `0.3431` | `0.0000` |
| `punch_body` | `0.00` | `0.2541` | `0.2541` | `0.0000` | `0.1507` | `0.1507` | `0.0000` |

---

## 4. Artefactos y Trazabilidad

- Registro de modelos: `configs/models/model_registry.json` (`version: "v6-alpha-night-fusion"`)
- Checkpoints de pose (`v6-alpha-night`):
  - `outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn/candidate.pt` (`446c4c45ec5c`)
  - `outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn_fold1/candidate.pt` (`3caf6cc2a72f`)
  - `outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn_fold2/candidate.pt` (`6acb36e79808`)
- Sonda RGB Fold 0: `outputs/action-recognition-v6-fusion/v6_alpha_night_fusion_fold0/rgb_probe.pt`
- Caché RGB `X3D-S` (*interaction crop*): `outputs/action-recognition-v6-fusion/fold0/x3d_interaction_embeddings.npz`
- Reporte OOF JSON: `outputs/action-recognition-v6-fusion/oof_validation_report.json`
- Scripts reproducibles:
  - `scripts/ml/run_v6_alpha_night_fusion.py`
  - `scripts/ml/validate_v6_fusion_oof.py`

## 5. Próximo Gate antes de Producción
1. Evaluar `v6-alpha-night` vs. `v6-alpha-night-fusion` en el test fijo (`adesanya_pereira_1` + `topuria_holloway`).
2. Cuando se complete el catálogo o fine-tuning parcial de `X3D-S` en GPU, repetir este mismo protocolo OOF.
