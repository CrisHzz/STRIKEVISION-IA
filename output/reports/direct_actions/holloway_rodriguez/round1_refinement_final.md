# Max Holloway vs. Yair Rodriguez (UFC Vegas 42) — Round 1 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round1.mp4` (`8,302` frames, `29.97003` FPS)
- **Anotación RGB directa:** [max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round1.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round1.json) — `154` acciones (`84` Holloway, `70` Rodriguez), `519/519` hojas RGB cubiertas, `0` solapamientos duplicados.
- **Pipeline de pose:** `data/processed/poses_direct_actions/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round1` (`786.22 s`, `cpu`, `14.37 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `3,065/3,065` frames revisados en `247` hojas de overlay (`223` spans fusionados, `154/154` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round1_refinement/identity_decisions.json).
  - `max_holloway`: `2,988` verificados, `64` ausentes, `13` `wrong_person`.
  - `yair_rodriguez`: `2,959` verificados, `51` ausentes, `51` `wrong_person`, `4` duplicados.
- **Revisión articular Pass-1:** `247/247` hojas revisadas (`32` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round1_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `23` hojas de detalle inspeccionadas -> `632` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round1_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round1_refinement/v4_validation.json)): `{'model_smoke_pass': 85, 'identity_unresolved': 69}` -> **`85/154` (`55.2%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round1_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 85, 'masked_context_model_smoke_pass': 67, 'masked_no_usable_attacker_pose_during_action': 1, 'masked_no_verified_attacker_during_action': 1}` -> **`152/154` (`98.7%`) utilizables para entrenamiento** (`2` descartadas en `punch_head`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 105 | 50 | 103 | 2 |
| `kick_leg` | 19 | 18 | 19 | 0 |
| `kick_body` | 15 | 10 | 15 | 0 |
| `kick_head` | 9 | 3 | 9 | 0 |
| `punch_body` | 5 | 3 | 5 | 0 |
| `other_strike` | 1 | 1 | 1 | 0 |
| **Total** | **154** | **85** | **152** | **2** |

## Limpieza de temporales
- Eliminados `1,037` archivos temporales (`658.77 MiB`): `519` JPGs RGB, `247` overlays, `248` archivos de revisión articular Pass-1 y `23` hojas de detalle. Registro: [round1_cleanup_20261214.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round1_refinement/round1_cleanup_20261214.json).
