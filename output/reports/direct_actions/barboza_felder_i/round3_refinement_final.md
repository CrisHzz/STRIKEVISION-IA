# Edson Barboza vs. Paul Felder I (UFC on FOX 16) — Round 3 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_paul_felder_i_ufc_on_fox_16___NIvoVLKMRo__round3.mp4` (`9,248` frames, `29.83333` FPS)
- **Anotación RGB directa:** [round3.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_felder_i/round3.md) — `134` acciones (`74` Felder, `60` Barboza), `578/578` hojas RGB, `0` huecos, `1` ambigua.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_paul_felder_i_ufc_on_fox_16___NIvoVLKMRo__round3` (`860.86 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,397/2,397` frames revisados en `197` hojas de overlay (`262` spans fusionados, `134/134` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round3_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `197/197` hojas revisadas (`61` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round3_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `47` hojas de detalle inspeccionadas -> `1,471` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round3_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round3_refinement/v4_validation.json)): `{'model_smoke_pass': 62, 'identity_unresolved': 72}` (`62/134` = `46.3%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round3_refinement/v4_validation_masked.json)): `{'model_smoke_pass': 62, 'masked_context_model_smoke_pass': 68, 'masked_no_verified_attacker_during_action': 2, 'masked_no_usable_attacker_pose_during_action': 2}` -> **`130/134` (`97.0%`) utilizables para entrenamiento**.

## Limpieza de temporales
- Eliminados `1,020` archivos temporales (`602.27 MiB`): `578` JPGs RGB, `197` overlays, `198` hojas de revisión articular y `47` hojas de detalle. Registro: [round3_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_felder_i/round3_refinement/round3_cleanup_20261125.json).
