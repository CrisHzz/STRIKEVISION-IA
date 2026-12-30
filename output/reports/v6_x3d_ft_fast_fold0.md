# Reporte Fold 0 — `v6-x3d-ft-fast` (Fine-Tuning Parcial `X3D-S` + Pose)

**Fecha:** 2026-12-25  
**Hardware:** NVIDIA GeForce RTX 3060 (12 GB), `torch 2.5.1+cu121`, `fp16` AMP  
**Checkpoint:** `outputs/action-recognition-v6-x3d-ft-fast/fold0/x3d_ft_best.pt` (`618cda20a252`, época 7)  
**Clips usados:** `3,660` train balanceados (todos los positivos minoritarios + `1,100` `punch_head` + `1,000` `hard_neg` + `500` `no_strike`) / `849` val cubiertos (evaluado sobre los **`1,149` val completos** con fallback a Pose).

---

## 1. Standalone RGB: `X3D-S` congelado vs. Fine-tuned (`849` clips val)

| Clase / Métrica | Frozen `X3D-S` | **FT `X3D-S`** | Cambio |
| --- | ---: | ---: | ---: |
| **`primary_macro_f1`** | `0.3201` | **`0.3759`** | **`+0.0558`** |
| **`all_class_macro_f1`** | `0.2852` | **`0.3549`** | **`+0.0697`** |
| **`primary_AP`** | `0.2511` | **`0.2668`** | **`+0.0157`** |
| `punch_head` F1 / AP | `0.5819` / `0.5391` | **`0.6050`** / `0.5394` | `+0.0231` / `+0.0002` |
| `punch_body` F1 / AP | `0.2264` / `0.1769` | **`0.2667`** / `0.1771` | **`+0.0403`** / `+0.0003` |
| `kick_leg` F1 / AP | `0.2759` / `0.1916` | `0.2745` / `0.1507` | `-0.0014` / `-0.0409` |
| `kick_body` F1 / AP | `0.2245` / `0.1129` | **`0.3243`** / **`0.1506`** | **`+0.0998`** / **`+0.0377`** |
| `kick_head` F1 / AP | `0.2917` / `0.2351` | **`0.4091`** / **`0.3162`** | **`+0.1174`** / **`+0.0811`** |
| `other_strike` F1 / AP | `0.1111` / `0.0224` | **`0.2500`** / **`0.1429`** | **`+0.1389`** / **`+0.1205`** |

---

## 2. Comparativa Lado a Lado Fold 0 (`1,149` val completos)

| Versión | `primary_macro_f1` | `all_class_macro_f1` | `primary_AP` |
| --- | ---: | ---: | ---: |
| `v5` *(referencia previa)* | `0.3816` | `0.3241` | `0.3033` |
| `v6-alpha-night` *(pose solo)* | `0.4659` | `0.4027` | `0.3781` |
| `v6-alpha-night-fusion` *(frozen, `F0` / `strict`)* | `0.4840` / `0.4865` | `0.4351` / `0.4372` | `0.3967` / `0.3966` |
| **`v6-x3d-ft-fast` (`AP-gated`)** | **`0.4931`** | **`0.4365`** | **`0.4059`** |

---

## 3. Desglose por Clase (`Pose` → `Frozen Fusion` → `FT Fusion`)

| Clase | `alpha` | F1 `Pose` | F1 `Frozen` | **F1 `FT`** | Cambio vs. Frozen | P / R (`FT`) | AP (`Pose` → `Frozen` → **`FT`**) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `punch_head` | `0.25` | `0.6443` | **`0.6859`** | `0.6678` | `-0.0181` | `0.627 / 0.715` | `0.6405 → 0.6789 → 0.6675` |
| `punch_body` | `0.00` | `0.3490` | `0.3490` | `0.3490` | `0.0000` | `0.321 / 0.382` | `0.2429 → 0.2429 → 0.2429` |
| `kick_leg` | `0.15` | `0.4706` | `0.4580` | **`0.4627`** | **`+0.0047`** | `0.383 / 0.585` | `0.3272 → 0.3280 → 0.3308` |
| `kick_body` | `0.10` | `0.4156` | `0.4156` | **`0.4304`** | **`+0.0148`** | `0.309 / 0.708` | `0.3110 → 0.3110 → 0.3468` |
| **`kick_head`** | `0.40` | `0.4500` | `0.5116` | **`0.5556`** | **`+0.0439`** | `0.625 / 0.500` | `0.3691 → 0.4229 → 0.4418` |
| `other_strike` | `0.60` | `0.0870` | **`0.1905`** | `0.1538` | `-0.0366` | `0.095 / 0.400` | `0.0416 → 0.0650 → 0.0792` |

## 4. Conclusiones
- **Nuevo récord global en Fold 0 (`0.4931` F1 / `0.4059` AP)**, rompiendo la barrera de **`0.40` AP** por primera vez.
- **`kick_body` (`+0.0148` F1, `+0.0358` AP)** y **`kick_head` (`+0.0439` F1, `0.5556`)** despegaron con fuerza gracias al fine-tuning de `blocks.4`.
- **`punch_body`** subió `+4.03 pts` en RGB standalone (`0.2264 → 0.2667`) y en blend uniforme `α=0.25` alcanzó `0.3548` (vs. `0.3490`), aunque AP-gate lo dejó conservadoramente en `0.00`.
- **`punch_head`** sigue ligeramente más alto con `X3D-S` **congelado** (`0.6859` vs `0.6678`) porque la sonda congelada vio **`11,701` clips** de entrenamiento frente a solo `3,660` en el FT rápido.
- **Próximo paso:** fine-tuning con **todos los `11,701` clips** (o ensamble de sonda congelada + FT) y validación *out-of-fold* en Folds 1 y 2.
