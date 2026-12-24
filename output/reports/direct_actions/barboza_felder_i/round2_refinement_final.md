# Edson Barboza vs. Paul Felder I (UFC on FOX 16) — Round 2 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_paul_felder_i_ufc_on_fox_16___NIvoVLKMRo__round2.mp4` (`9,249` frames, `29.83333` FPS)
- **Anotación RGB directa:** [round2.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_felder_i/round2.md) — `158` acciones (`86` Felder, `72` Barboza), `579/579` hojas RGB, `0` huecos, `6` ambiguas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_paul_felder_i_ufc_on_fox_16___NIvoVLKMRo__round2` (`836.10 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,598/2,598` frames revisados en `212` hojas de overlay (`381` spans fusionados, `158/158` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round2_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `212/212` hojas revisadas (`77` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round2_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `55` hojas de detalle inspeccionadas -> `1,341` exclusiones puntuales guardadas (`1` omitida por no estar verificada). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round2_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round2_refinement/v4_validation.json)): `{'model_smoke_pass': 33, 'identity_unresolved': 125}` (`33/158` = `20.9%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round2_refinement/v4_validation_masked.json)): `{'model_smoke_pass': 33, 'masked_context_model_smoke_pass': 115, 'masked_no_verified_attacker_during_action': 6, 'masked_no_usable_attacker_pose_during_action': 4}` -> **`148/158` (`93.7%`) utilizables para entrenamiento**.

## Limpieza de temporales
- Eliminados `1,059` archivos temporales (`635.28 MiB`): `579` JPGs RGB, `212` overlays, `213` hojas de revisión articular y `55` hojas de detalle. Registro: [round2_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round2_refinement/round2_cleanup_20261125.json).
