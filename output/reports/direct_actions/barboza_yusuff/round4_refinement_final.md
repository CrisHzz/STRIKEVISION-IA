# Edson Barboza vs. Sodiq Yusuff (UFC Vegas 81) — Round 4 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round4.mp4` (`2,100` frames, `25.00000` FPS)
- **Anotación RGB directa:** [round4.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_yusuff/round4.md) — `38` acciones (`26` Barboza, `12` Yusuff), `132/132` hojas RGB, `0` huecos, `1` ambigua.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round4` (`191.67 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `563/563` frames revisados en `52` hojas de overlay (`67` spans fusionados, `38/38` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round4_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `52/52` hojas revisadas (`18` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round4_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `10` hojas de detalle inspeccionadas -> `165` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round4_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round4_refinement/v4_validation.json)): `{'identity_unresolved': 22, 'model_smoke_pass': 16}` (`16/38` = `42.1%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round4_refinement/v4_validation_masked.json)): `{'masked_context_model_smoke_pass': 19, 'model_smoke_pass': 16, 'masked_no_verified_attacker_during_action': 2, 'masked_no_usable_attacker_pose_during_action': 1}` -> **`35/38` (`92.1%`) utilizables para entrenamiento**.

## Limpieza de temporales
- Eliminados `247` archivos temporales (`155.39 MiB`): `132` JPGs RGB, `52` overlays, `53` hojas de revisión articular y `10` hojas de detalle. Registro: [round4_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round4_refinement/round4_cleanup_20261125.json).
