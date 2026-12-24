# Edson Barboza vs. Paul Felder I (UFC on FOX 16) — Round 1 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_paul_felder_i_ufc_on_fox_16___NIvoVLKMRo__round1.mp4` (`11,575` frames, `29.83333` FPS)
- **Anotación RGB directa:** [round1.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_felder_i/round1.md) — `139` acciones (`82` Felder, `57` Barboza), `724/724` hojas RGB, `0` huecos, `0` ambiguas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_paul_felder_i_ufc_on_fox_16___NIvoVLKMRo__round1` (`923.22 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,806/2,806` frames revisados en `239` hojas de overlay (`308` spans fusionados, `139/139` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round1_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `239/239` hojas revisadas (`51` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round1_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `30` hojas de detalle inspeccionadas -> `832` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round1_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round1_refinement/v4_validation.json)): `{'model_smoke_pass': 57, 'identity_unresolved': 82}` (`57/139` = `41.0%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round1_refinement/v4_validation_masked.json)): `{'model_smoke_pass': 57, 'masked_context_model_smoke_pass': 73, 'masked_no_usable_attacker_pose_during_action': 5, 'masked_no_verified_attacker_during_action': 4}` -> **`130/139` (`93.5%`) utilizables para entrenamiento**.

## Limpieza de temporales
- Eliminados `1,233` archivos temporales (`731.72 MiB`): `724` JPGs RGB, `239` overlays, `240` hojas de revisión articular y `30` hojas de detalle. Registro: [round1_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round1_refinement/round1_cleanup_20261125.json).
