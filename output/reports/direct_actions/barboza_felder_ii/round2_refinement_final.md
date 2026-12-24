# Edson Barboza vs. Paul Felder II (UFC 242) — Round 2 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_paul_felder_ii_ufc_242__-4MUKTQ7SqM__round2.mp4` (`8,961` frames, `29.97003` FPS)
- **Anotación RGB directa:** [round2.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_felder_ii/round2.md) — `125` acciones (`78` Felder, `47` Barboza), `561/561` hojas RGB, `0` huecos, `2` ambiguas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_paul_felder_ii_ufc_242__-4MUKTQ7SqM__round2` (`736.95 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,148/2,148` frames revisados en `176` hojas de overlay (`282` spans fusionados, `125/125` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round2_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `176/176` hojas revisadas (`94` intervalos contiguos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round2_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `143` hojas de detalle inspeccionadas -> `5,126` exclusiones puntuales guardadas (`0` omitidas; gran parte asociada a intercambios de *ground-and-pound* / guardia en el suelo). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round2_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round2_refinement/v4_validation.json)): `{'identity_unresolved': 98, 'model_smoke_pass': 27}` (`27/125` = `21.6%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round2_refinement/v4_validation_masked.json)): `{'masked_context_model_smoke_pass': 60, 'model_smoke_pass': 27, 'masked_no_verified_attacker_during_action': 19, 'masked_no_usable_attacker_pose_during_action': 19}` -> **`87/125` (`69.6%`) utilizables para entrenamiento** (`38` descartadas por ausencia o colapso de pose/identidad durante el *ground-and-pound*).

## Limpieza de temporales
- Eliminados `1,057` archivos temporales (`484.96 MiB`): `561` JPGs RGB, `176` overlays, `177` hojas de revisión articular y `143` hojas de detalle. Registro: [round2_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round2_refinement/round2_cleanup_20261125.json).
