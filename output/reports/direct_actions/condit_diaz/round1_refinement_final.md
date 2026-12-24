# Carlos Condit vs. Nick Diaz (UFC 143) — Round 1 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round1.mp4` (`9,000` frames, `30.00000` FPS)
- **Anotación RGB directa:** [round1.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round1.md) — `276` acciones (`158` Condit, `118` Diaz), `563/563` hojas RGB, `0` huecos, `7` intervalos ambiguos.
- **Pipeline de pose:** `data/processed/poses_direct_actions/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round1` (`760.28 s`, `cpu`, `15.65 FPS`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `4,230/4,230` frames revisados en `321` hojas de overlay (`563` spans fusionados, `276/276` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round1_refinement/identity_decisions.json).
  - `carlos_condit`: `3,710` verificados, `310` ausentes, `208` `wrong_person`, `2` duplicados, `0` sin resolver.
  - `nick_diaz`: `3,951` verificados, `163` ausentes, `116` `wrong_person`, `0` duplicados, `0` sin resolver.
- **Revisión articular Pass-1:** `321/321` hojas revisadas (`140` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round1_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `91` hojas de detalle inspeccionadas -> `3,514` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round1_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round1_refinement/v4_validation.json)): `{'model_smoke_pass': 71, 'identity_unresolved': 204, 'no_usable_attacker_during_action': 1}` -> **`71/276` (`25.7%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round1_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 71, 'masked_context_model_smoke_pass': 190, 'masked_no_verified_attacker_during_action': 5, 'masked_no_usable_attacker_pose_during_action': 9, 'no_usable_attacker_during_action': 1}` -> **`261/276` (`94.6%`) utilizables para entrenamiento** (`15` descartadas: `10` sin pose usable del atacante y `5` sin identidad verificada del atacante).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 226 | 61 | 213 | 13 (`8` pose, `5` ID) |
| `kick_leg` | 19 | 8 | 18 | 1 (pose) |
| `punch_body` | 12 | 0 | 12 | 0 |
| `kick_head` | 9 | 1 | 9 | 0 |
| `kick_body` | 5 | 1 | 5 | 0 |
| `other_strike` | 5 | 0 | 4 | 1 (pose) |
| **Total** | **276** | **71** | **261** | **15** |

## Limpieza de temporales
- Eliminados `1,297` archivos temporales (`610.31 MiB`): `563` JPGs RGB, `321` overlays, `322` archivos de revisión articular Pass-1 y `91` hojas de detalle. Registro: [round1_cleanup_20261207.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round1_refinement/round1_cleanup_20261207.json).
