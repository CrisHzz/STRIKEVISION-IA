# Edson Barboza vs. Sodiq Yusuff (UFC Vegas 81) — Round 5 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round5.mp4` (`975` frames, `25.00000` FPS)
- **Anotación RGB directa:** [round5.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_yusuff/round5.md) — `9` acciones (`6` Barboza, `3` Yusuff), `61/61` hojas RGB, `0` huecos, `1` ambigua.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round5` (`86.01 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `239/239` frames revisados en `19` hojas de overlay (`43` spans fusionados, `9/9` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round5_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `19/19` hojas revisadas (`25` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round5_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `16` hojas de detalle inspeccionadas -> `282` exclusiones puntuales guardadas (`1` omitida por no estar verificada). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round5_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round5_refinement/v4_validation.json)): `{'identity_unresolved': 7, 'model_smoke_pass': 2}` (`2/9` = `22.2%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round5_refinement/v4_validation_masked.json)): `{'masked_context_model_smoke_pass': 5, 'masked_no_usable_attacker_pose_during_action': 2, 'model_smoke_pass': 2}` -> **`7/9` (`77.8%`) utilizables para entrenamiento**.

## Limpieza de temporales
- Eliminados `116` archivos temporales (`64.38 MiB`): `61` JPGs RGB, `19` overlays, `20` hojas de revisión articular y `16` hojas de detalle. Registro: [round5_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round5_refinement/round5_cleanup_20261125.json).
