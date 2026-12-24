# Max Holloway vs. Yair Rodriguez (UFC Vegas 42) — Round 3 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round3.mp4` (`8,751` frames, `29.97003` FPS)
- **Anotación RGB directa:** [max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round3.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round3.json) — `120` acciones (`89` Holloway, `31` Rodriguez), `547/547` hojas RGB cubiertas, `0` solapamientos duplicados.
- **Pipeline de pose:** `data/processed/poses_direct_actions/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round3` (`750.01 s`, `cpu`, `15.38 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,380/2,380` frames revisados en `199` hojas de overlay (`240` spans fusionados, `120/120` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round3_refinement/identity_decisions.json).
  - `max_holloway`: `2,156` verificados (`90.6%`), `109` ausentes, `115` `wrong_person`.
  - `yair_rodriguez`: `1,368` verificados (`57.5%`), `579` ausentes, `429` `wrong_person`, `4` duplicados (tramo de suelo/clinch).
- **Revisión articular Pass-1:** `199/199` hojas revisadas (`8` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round3_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `18` hojas de detalle inspeccionadas -> `409` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round3_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round3_refinement/v4_validation.json)): `{'identity_unresolved': 85, 'model_smoke_pass': 34, 'no_usable_attacker_during_action': 1}` -> **`34/120` (`28.3%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round3_refinement/v4_validation_masked_context.json)): `{'masked_context_model_smoke_pass': 81, 'model_smoke_pass': 34, 'masked_no_usable_attacker_pose_during_action': 2, 'masked_no_verified_attacker_during_action': 2, 'no_usable_attacker_during_action': 1}` -> **`115/120` (`95.8%`) utilizables para entrenamiento** (`5` descartadas en `punch_head`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 110 | 32 | 105 | 5 |
| `punch_body` | 3 | 2 | 3 | 0 |
| `kick_body` | 3 | 0 | 3 | 0 |
| `other_strike` | 3 | 0 | 3 | 0 |
| `kick_head` | 1 | 0 | 1 | 0 |
| **Total** | **120** | **34** | **115** | **5** |

## Limpieza de temporales
- Eliminados `964` archivos temporales (`607.73 MiB`): `547` JPGs RGB, `199` overlays, `200` archivos de revisión articular Pass-1 y `18` hojas de detalle. Registro: [round3_cleanup_20261214.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round3_refinement/round3_cleanup_20261214.json).
