# Carlos Condit vs. Nick Diaz (UFC 143) — Consolidado Completo (R1–R5)

- **Identificador de pelea:** `carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8`
- **Cobertura RGB total:** `45,000` frames (`30.00000` FPS, `25.00` min) en `2,815/2,815` hojas inspeccionadas (`0` huecos).
- **Auditoría visual de identidad:** `18,462/18,462` frames revisados en `1,454` hojas de overlay (`1,102/1,102` ventanas cubiertas, `0` sin resolver).
- **Revisión articular:** `1,454` hojas Pass-1 → `533` intervalos marcados → `439` hojas de detalle con zoom → `15,746` exclusiones puntuales guardadas.
- **Limpieza total:** `6,167` archivos temporales eliminados (`2,859.60 MiB`).

## Totales por Round

| Round | Frames | Acciones | Condit | Diaz | Pares sim. | Ambig. | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas (mask) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Round 1](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round1_refinement_final.md) | 9,000 | 276 | 158 | 118 | 58 | 7 | 71 (`25.7%`) | **261 (`94.6%`)** | 15 (`10` pose, `5` ID) |
| [Round 2](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round2_refinement_final.md) | 9,000 | 256 | 144 | 112 | 34 | 6 | 69 (`27.0%`) | **243 (`94.9%`)** | 13 (`5` pose, `8` ID) |
| [Round 3](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round3_refinement_final.md) | 9,000 | 253 | 142 | 111 | 42 | 6 | 72 (`28.5%`) | **237 (`93.7%`)** | 16 (`10` pose, `6` ID) |
| [Round 4](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round4_refinement_final.md) | 9,000 | 165 | 105 | 60 | 20 | 0 | 48 (`29.1%`) | **163 (`98.8%`)** | 2 (`1` pose, `1` ID) |
| [Round 5](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round5_refinement_final.md) | 9,000 | 152 | 66 | 86 | 20 | 4 | 45 (`29.6%`) | **143 (`94.1%`)** | 9 (`5` pose, `4` ID) |
| **Total** | **45,000** | **1,102** | **615** | **487** | **174** | **23** | **305 (`27.7%`)** | **1,047 (`95.0%`)** | **55 (`31` pose, `24` ID)** |

## Distribución por Clase (`1,102` acciones brutas / `1,047` útiles)

| Clase | Carlos Condit | Nick Diaz | Total bruto | Estricta `v4` | Enmascarada `v4` (útil) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `punch_head` | 450 | 403 | 853 | 256 | **809** (`94.8%`) |
| `kick_leg` | 73 | 7 | 80 | 18 | **76** (`95.0%`) |
| `punch_body` | 11 | 41 | 52 | 9 | **49** (`94.2%`) |
| `kick_head` | 26 | 21 | 47 | 6 | **46** (`97.9%`) |
| `kick_body` | 31 | 14 | 45 | 13 | **45** (`100.0%`) |
| `other_strike` | 24 | 1 | 25 | 3 | **22** (`88.0%`) |
| **Total** | **615** | **487** | **1,102** | **305** | **1,047** (`95.0%`) |

## Artefactos por Round
- **Round 1:** [JSON](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round1.json) · [v4 estricta](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round1_refinement/v4_validation.json) · [v4 enmascarada](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round1_refinement/v4_validation_masked_context.json)
- **Round 2:** [JSON](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round2.json) · [v4 estricta](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round2_refinement/v4_validation.json) · [v4 enmascarada](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round2_refinement/v4_validation_masked_context.json)
- **Round 3:** [JSON](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round3.json) · [v4 estricta](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round3_refinement/v4_validation.json) · [v4 enmascarada](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round3_refinement/v4_validation_masked_context.json)
- **Round 4:** [JSON](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round4.json) · [v4 estricta](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round4_refinement/v4_validation.json) · [v4 enmascarada](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round4_refinement/v4_validation_masked_context.json)
- **Round 5:** [JSON](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round5.json) · [v4 estricta](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round5_refinement/v4_validation.json) · [v4 enmascarada](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round5_refinement/v4_validation_masked_context.json)
