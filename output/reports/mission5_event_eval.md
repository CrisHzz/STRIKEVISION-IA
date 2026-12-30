# Misión 5 — Calibración OOF y Evaluación Continua por Eventos (NMS 1D Temporal)

- **Fecha / duración ejecución:** `229.5 s` (`device=cuda`)
- **Test fijo:** `adesanya_pereira_1` (R1–R5) + `topuria_holloway` (R1–R3), `n=6951` ventanas, `33.90` min continuos (`20278` ventanas deslizantes, `window=0.8s`, `stride=0.2s`).
- **Política anti-leakage:** Calibración (Temperature / Platt) y umbrales ajustados **estrictamente en OOF** (folds 0, 1, 2). *Oracle* se incluye solo como referencia diagnóstica.

## 1. Calibración OOF en Test Fijo (`n=6,951`)

| Modelo / Método | Primary AP | Primary F1 | All-Class F1 | NLL (test) | Brier (test) | ECE (test) |
|---|---:|---:|---:|---:|---:|---:|
| `v6_conformer_neg10_3f` raw mean prob (mean fold OOF thr) | 0.2873 | **0.3303** | 0.2752 | 0.1850 | 0.0377 | 0.1429 |
| `v6_conformer_neg10_3f` raw mean logit (exact pooled OOF thr) | 0.2759 | **0.3338** | 0.2782 | 0.1812 | 0.0368 | 0.1364 |
| `v6_conformer_neg10_3f` Temp scaling (mean logit, exact OOF thr) | 0.2759 | **0.3338** | 0.2782 | 0.1170 | 0.0245 | 0.0658 |
| `v6_conformer_neg10_3f` **Temp scaling (per-fold prob avg, exact OOF thr)** | 0.2906 | **0.3091** | 0.2576 | 0.1150 | 0.0244 | 0.0729 |
| `v6_conformer_neg10_3f` Platt scaling (mean logit, exact OOF thr) | 0.2759 | **0.3338** | 0.2782 | 0.0366 | 0.0085 | 0.0063 |
| `v6_conformer_neg10_3f` **Platt scaling (per-fold prob avg, exact OOF thr)** | 0.2676 | **0.3331** | 0.2776 | 0.0364 | 0.0084 | 0.0063 |
| `v6_conformer_neg10_3f` *(oracle diag, no gating)* | 0.2873 | **0.4123** | 0.3436 | 0.1850 | 0.0377 | 0.1429 |
| `v6_tcn_conformer_neg10_6ckpt` raw mean prob (mean fold OOF thr) | 0.2855 | **0.3357** | 0.2798 | 0.2174 | 0.0481 | 0.1699 |
| `v6_tcn_conformer_neg10_6ckpt` raw mean logit (exact pooled OOF thr) | 0.2812 | **0.3419** | 0.2849 | 0.2104 | 0.0462 | 0.1611 |
| `v6_tcn_conformer_neg10_6ckpt` Temp scaling (mean logit, exact OOF thr) | 0.2812 | **0.3481** | 0.2901 | 0.1327 | 0.0298 | 0.0780 |
| `v6_tcn_conformer_neg10_6ckpt` **Temp scaling (per-fold prob avg, exact OOF thr)** | 0.2855 | **0.3268** | 0.2723 | 0.1450 | 0.0326 | 0.1022 |
| `v6_tcn_conformer_neg10_6ckpt` Platt scaling (mean logit, exact OOF thr) | 0.2812 | **0.3477** | 0.2897 | 0.0362 | 0.0086 | 0.0050 |
| `v6_tcn_conformer_neg10_6ckpt` **Platt scaling (per-fold prob avg, exact OOF thr)** | 0.2711 | **0.3301** | 0.2751 | 0.0366 | 0.0085 | 0.0062 |
| `v6_tcn_conformer_neg10_6ckpt` *(oracle diag, no gating)* | 0.2855 | **0.3987** | 0.3329 | 0.2174 | 0.0481 | 0.1699 |

### Shift de Prior OOF vs Test (`v6-conformer-neg10`) y Umbrales Exactos (sin clipping `[0.05, 0.95]`)

| Clase | Tasa pos. OOF | Tasa pos. Test | Ratio OOF/Test | Temp `T` | `thr_temp` | Platt `(a, b)` | `thr_platt` |
|---|---:|---:|---:|---:|---:|---|---:|
| `punch_head` | 0.0616 | 0.0439 | 1.40x | 0.649 | 0.9053 | `(0.992, -2.636)` | 0.2345 |
| `punch_body` | 0.0122 | 0.0056 | 2.17x | 0.628 | 0.6654 | `(0.724, -3.218)` | 0.0519 |
| `kick_leg` | 0.0137 | 0.0107 | 1.29x | 0.688 | 0.9577 | `(0.667, -3.702)` | 0.0936 |
| `kick_body` | 0.0071 | 0.0035 | 2.05x | 0.659 | 0.9783 | `(0.706, -4.224)` | 0.0793 |
| `kick_head` | 0.0045 | 0.0037 | 1.21x | 0.593 | 0.9743 | `(0.816, -3.912)` | 0.1040 |
| `other_strike` | 0.0008 | 0.0001 | 5.72x | 0.350 | 0.8669 | `(0.971, -4.638)` | 0.0180 |

## 2. Evaluación Continua de Punta a Punta (8 rondas completas, `IoU >= 0.10`)

> `Event mAP@0.1` se calcula con **umbral independiente** (`score_floor=0.02` + NMS 1D). `FP/min (prim.)` excluye `other_strike` (`support=1`).

### Estricta (todos los frames, cota conservadora de FP/min)

| Variante | Pred. Events | Primary Event F1 | Event mAP@0.1 | P | R | FP/min (total) | FP/min (prim.) | AP1 FP/min | TH FP/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conformer raw **sin NMS** | 2829 | **0.1691** | — | 0.1080 | 0.4378 | **75.20** | 57.47 | 67.05 | 90.64 |
| Conformer raw **+ NMS 1D** | 1137 | **0.2838** | 0.2553 | 0.2418 | 0.3856 | **26.32** | 19.29 | 25.06 | 28.71 |
| Conformer Temp (per-fold) **+ NMS 1D** | 763 | **0.2738** | 0.2557 | 0.2439 | 0.3496 | **16.67** | 15.84 | 14.10 | 21.53 |
| Conformer Platt (per-fold) **+ NMS 1D** | 1316 | **0.2480** | 0.2208 | 0.1762 | 0.4679 | **31.21** | 27.70 | 29.97 | 33.58 |
| TCN+Conformer (6ckpt) raw **+ NMS 1D** | 1209 | **0.2934** | 0.2563 | 0.2585 | 0.3725 | **29.32** | 16.34 | 30.10 | 27.85 |
| TCN+Conformer (6ckpt) Platt (per-fold) **+ NMS 1D** | 1506 | **0.2569** | 0.2331 | 0.1858 | 0.4637 | **37.08** | 25.67 | 37.99 | 35.37 |

### Región Cubierta / Anotada (excluye huecos sin etiqueta)

| Variante | Pred. Events | Primary Event F1 | Event mAP@0.1 | P | R | FP/min (total) | FP/min (prim.) | AP1 FP/min | TH FP/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conformer raw **sin NMS** | 1997 | **0.2143** | — | 0.1458 | 0.4358 | **50.74** | 36.88 | 47.95 | 56.04 |
| Conformer raw **+ NMS 1D** | 805 | **0.3381** | 0.3161 | 0.3282 | 0.3797 | **16.79** | 11.42 | 16.85 | 16.66 |
| Conformer Temp (per-fold) **+ NMS 1D** | 538 | **0.3208** | 0.3169 | 0.3289 | 0.3450 | **10.24** | 9.56 | 8.92 | 12.73 |
| Conformer Platt (per-fold) **+ NMS 1D** | 928 | **0.3069** | 0.2734 | 0.2424 | 0.4620 | **20.03** | 17.26 | 20.37 | 19.39 |
| TCN+Conformer (6ckpt) raw **+ NMS 1D** | 881 | **0.3482** | 0.3094 | 0.3531 | 0.3686 | **19.83** | 9.59 | 21.95 | 15.81 |
| TCN+Conformer (6ckpt) Platt (per-fold) **+ NMS 1D** | 1091 | **0.3204** | 0.2793 | 0.2608 | 0.4591 | **25.05** | 15.99 | 27.31 | 20.76 |

### Desglose por Clase — `v6-conformer-neg10` Raw + NMS 1D vs Platt (per-fold) + NMS 1D (región cubierta, `IoU>=0.10`)

| Clase | Soporte GT | Raw+NMS F1 | Raw+NMS FP/min | Platt+NMS F1 | Platt+NMS P | Platt+NMS R | Platt+NMS FP/min |
|---|---:|---:|---:|---:|---:|---:|---:|
| `punch_head` | 305 | 0.5279 | 5.81 | **0.4943** | 0.436 | 0.570 | 6.64 |
| `punch_body` | 39 | 0.1528 | 2.77 | **0.1217** | 0.073 | 0.359 | 5.22 |
| `kick_leg` | 74 | 0.3791 | 1.48 | **0.4000** | 0.317 | 0.541 | 2.54 |
| `kick_body` | 24 | 0.1765 | 1.12 | **0.2041** | 0.135 | 0.417 | 1.89 |
| `kick_head` | 26 | 0.4545 | 0.24 | **0.3143** | 0.250 | 0.423 | 0.97 |
| `other_strike` | 1 | 0.0000 | 5.37 | **0.0000** | 0.000 | 0.000 | 2.77 |

### Sensibilidad a IoU (`v6-conformer-neg10` Raw + NMS 1D, región cubierta)

| Criterio | Primary Event F1 | Micro F1 | FP/min |
|---|---:|---:|---:|
| `iou_0.10` | 0.3381 | 0.3705 | 16.79 |
| `iou_0.25` | 0.3355 | 0.3689 | 16.82 |
| `iou_0.50` | 0.3076 | 0.3218 | 17.70 |

### Sensibilidad a `minimum_pose_coverage` (`v6-conformer-neg10` Platt per-fold + NMS 1D, `IoU>=0.10`)

| `min_pose_cov` | Strict Event F1 | Strict FP/min | Covered Event F1 | Covered FP/min |
|---:|---:|---:|---:|---:|
| `0.00` | 0.2480 | 31.21 | 0.3069 | 20.03 |
| `0.50` | 0.2851 | 23.84 | 0.3427 | 14.81 |
| `0.65` | 0.2908 | 21.48 | 0.3437 | 13.36 |
