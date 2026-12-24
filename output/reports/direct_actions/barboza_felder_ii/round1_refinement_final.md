# Edson Barboza vs. Paul Felder II (UFC 242) — Round 1 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_paul_felder_ii_ufc_242__-4MUKTQ7SqM__round1.mp4` (`9,200` frames, `29.97003` FPS)
- **Anotación RGB directa:** [round1.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_felder_ii/round1.md) — `145` acciones (`85` Felder, `60` Barboza), `575/575` hojas RGB, `0` huecos, `6` ambiguas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_paul_felder_ii_ufc_242__-4MUKTQ7SqM__round1` (`771.71 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,131/2,131` frames revisados en `172` hojas de overlay (`195` spans fusionados, `145/145` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round1_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `172/172` hojas revisadas (`61` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round1_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `43` hojas de detalle inspeccionadas -> `956` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round1_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round1_refinement/v4_validation.json)): `{'identity_unresolved': 91, 'model_smoke_pass': 53, 'no_usable_attacker_during_action': 1}` (`53/145` = `36.6%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round1_refinement/v4_validation_masked.json)): `{'masked_context_model_smoke_pass': 83, 'model_smoke_pass': 53, 'masked_no_verified_attacker_during_action': 5, 'masked_no_usable_attacker_pose_during_action': 3, 'no_usable_attacker_during_action': 1}` -> **`136/145` (`93.8%`) utilizables para entrenamiento**.

## Limpieza de temporales
- Eliminados `963` archivos temporales (`460.42 MiB`): `575` JPGs RGB, `172` overlays, `173` hojas de revisión articular y `43` hojas de detalle. Registro: [round1_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_ii/round1_refinement/round1_cleanup_20261125.json).
