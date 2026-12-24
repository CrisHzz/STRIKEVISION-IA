# Edson Barboza vs. Paul Felder II (UFC 242) — Round 3 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_paul_felder_ii_ufc_242__-4MUKTQ7SqM__round3.mp4` (`9,020` frames, `29.97003` FPS)
- **Anotación RGB directa:** [round3.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_felder_ii/round3.md) — `130` acciones (`89` Felder, `41` Barboza), `564/564` hojas RGB, `0` huecos, `3` ambiguas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_paul_felder_ii_ufc_242__-4MUKTQ7SqM__round3` (`845.05 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `1,948/1,948` frames revisados en `164` hojas de overlay (`248` spans fusionados, `130/130` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round3_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `164/164` hojas revisadas (`56` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round3_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `31` hojas de detalle inspeccionadas -> `914` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round3_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round3_refinement/v4_validation.json)): `{'model_smoke_pass': 34, 'identity_unresolved': 96}` (`34/130` = `26.2%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round3_refinement/v4_validation_masked.json)): `{'model_smoke_pass': 34, 'masked_context_model_smoke_pass': 87, 'masked_no_usable_attacker_pose_during_action': 6, 'masked_no_verified_attacker_during_action': 3}` -> **`121/130` (`93.1%`) utilizables para entrenamiento**.

## Limpieza de temporales
- Eliminados `924` archivos temporales (`435.05 MiB`): `564` JPGs RGB, `164` overlays, `165` hojas de revisión articular y `31` hojas de detalle. Registro: [round3_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round3_refinement/round3_cleanup_20261125.json).
