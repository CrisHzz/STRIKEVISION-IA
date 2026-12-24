# Edson Barboza vs. Sodiq Yusuff (UFC Vegas 81) — Round 3 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round3.mp4` (`2,725` frames, `25.00000` FPS)
- **Anotación RGB directa:** [round3.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_yusuff/round3.md) — `82` acciones (`53` Barboza, `29` Yusuff), `171/171` hojas RGB, `0` huecos, `4` ambiguas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round3` (`244.93 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `1,002/1,002` frames revisados en `84` hojas de overlay (`188` spans fusionados, `82/82` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round3_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `84/84` hojas revisadas (`68` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round3_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `44` hojas de detalle inspeccionadas -> `1,873` exclusiones puntuales guardadas (`0` omitidas; gran parte asociada a la secuencia de *ground-and-pound* en el último tercio). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round3_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round3_refinement/v4_validation.json)): `{'identity_unresolved': 65, 'model_smoke_pass': 17}` (`17/82` = `20.7%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round3_refinement/v4_validation_masked.json)): `{'masked_context_model_smoke_pass': 49, 'masked_no_usable_attacker_pose_during_action': 7, 'model_smoke_pass': 17, 'masked_no_verified_attacker_during_action': 9}` -> **`66/82` (`80.5%`) utilizables para entrenamiento**.

## Limpieza de temporales
- Eliminados `384` archivos temporales (`244.49 MiB`): `171` JPGs RGB, `84` overlays, `85` hojas de revisión articular y `44` hojas de detalle. Registro: [round3_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round3_refinement/round3_cleanup_20261125.json).
