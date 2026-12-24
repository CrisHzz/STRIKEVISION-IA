# Consolidado de Pelea — Edson Barboza vs. Dan Hooker (UFC Milwaukee)

- **ID de origen:** `edson_barboza_vs_dan_hooker_ufc_milwaukee__ohgMDvJtY_M`
- **Rounds completados (RGB + Refinamiento + Limpieza):** `3 / 3` (`22,688` cuadros totales, `1,420 / 1,420` hojas RGB revisadas, `0` huecos)
- **Total acciones:** **`453`** (`219` Edson Barboza, `234` Dan Hooker) · `58` pares simultáneos · `9` ambiguas

## Resumen por clase (Rounds 1–3)

| Clase | R1 | R2 | R3 | Total |
|---|---:|---:|---:|---:|
| `punch_head` | 128 | 178 | 48 | **354** |
| `kick_body` | 10 | 13 | 6 | **29** |
| `kick_head` | 14 | 2 | 5 | **21** |
| `kick_leg` | 15 | 5 | 0 | **20** |
| `other_strike` | 2 | 5 | 9 | **16** |
| `punch_body` | 3 | 6 | 4 | **13** |
| **Total** | **172** | **209** | **72** | **453** |

## Validación técnica v4/v5 y limpieza por round

| Round | Utilizables estrictas | Utilizables enmascaradas | Exclusiones artic. | Espacio liberado |
|---|---:|---:|---:|---:|
| Round 1 | `97 / 172` | `157 / 172` (`91.3%`) | `1,295` | `724.68 MiB` |
| Round 2 | `110 / 209` | `182 / 209` (`87.1%`) | `3,580` | `767.15 MiB` |
| Round 3 | `33 / 72` | `70 / 72` (`97.2%`) | `292` | `312.75 MiB` |
| **Total** | **`240 / 453`** | **`409 / 453` (`90.3%`)** | **`5,167`** | **`1,804.58 MiB`** |

## Enlaces por round
- **Round 1:** [JSON](../../../data/annotations/action_strikes_direct_v1/edson_barboza_vs_dan_hooker_ufc_milwaukee__ohgMDvJtY_M__round1.json) · [Reporte RGB](round1.md) · [Refinamiento](../../annotation_audits/barboza_hooker/round1_refinement/round1_refinement_final.md)
- **Round 2:** [JSON](../../../data/annotations/action_strikes_direct_v1/edson_barboza_vs_dan_hooker_ufc_milwaukee__ohgMDvJtY_M__round2.json) · [Reporte RGB](round2.md) · [Refinamiento](../../annotation_audits/barboza_hooker/round2_refinement/round2_refinement_final.md)
- **Round 3:** [JSON](../../../data/annotations/action_strikes_direct_v1/edson_barboza_vs_dan_hooker_ufc_milwaukee__ohgMDvJtY_M__round3.json) · [Reporte RGB](round3.md) · [Refinamiento](../../annotation_audits/barboza_hooker/round3_refinement/round3_refinement_final.md)

## Estado del corpus
- **No promovido aún** en `configs/models/action_recognition_v5.yaml` (pendiente de autorización explícita para promover/reentrenar).
