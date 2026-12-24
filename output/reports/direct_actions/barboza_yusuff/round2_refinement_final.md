# Edson Barboza vs. Sodiq Yusuff (UFC Vegas 81) — Round 2 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round2.mp4` (`1,675` frames, `25.00000` FPS)
- **Anotación RGB directa:** [round2.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_yusuff/round2.md) — `40` acciones (`21` Yusuff, `19` Barboza), `105/105` hojas RGB, `0` huecos, `2` ambiguas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round2` (`155.42 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `642/642` frames revisados en `57` hojas de overlay (`113` spans fusionados, `40/40` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round2_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `57/57` hojas revisadas (`47` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round2_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `30` hojas de detalle inspeccionadas -> `587` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round2_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round2_refinement/v4_validation.json)): `{'model_smoke_pass': 14, 'identity_unresolved': 26}` (`14/40` = `35.0%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round2_refinement/v4_validation_masked.json)): `{'model_smoke_pass': 14, 'masked_context_model_smoke_pass': 24, 'masked_no_verified_attacker_during_action': 1, 'masked_no_usable_attacker_pose_during_action': 1}` -> **`38/40` (`95.0%`) utilizables para entrenamiento**.

## Limpieza de temporales
- Eliminados `250` archivos temporales (`147.90 MiB`): `105` JPGs RGB, `57` overlays, `58` hojas de revisión articular y `30` hojas de detalle. Registro: [round2_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round2_refinement/round2_cleanup_20261125.json).
