# Edson Barboza vs. Sodiq Yusuff (UFC Vegas 81) — Round 1 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round1.mp4` (`3,200` frames, `25.00000` FPS)
- **Anotación RGB directa:** [round1.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/barboza_yusuff/round1.md) — `81` acciones (`64` Yusuff, `17` Barboza), `200/200` hojas RGB, `0` huecos, `4` ambiguas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/edson_barboza_vs_sodiq_yusuff_ufc_vegas_81__XCBnO1MZWVs__round1` (`286.59 s`, `cpu`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `1,092/1,092` frames revisados en `88` hojas de overlay (`267` spans fusionados, `81/81` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round1_refinement/identity_decisions.json).
- **Revisión articular Pass-1:** `88/88` hojas revisadas (`89` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round1_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `83` hojas de detalle inspeccionadas -> `4,392` exclusiones puntuales guardadas (`0` omitidas; varias asociadas a la secuencia de *knockdown* / intercambio contra la reja y cruce del árbitro). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round1_refinement/joint_exclusions.json).

## Validación `v4` (post-limpieza)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round1_refinement/v4_validation.json)): `{'model_smoke_pass': 5, 'identity_unresolved': 76}` (`5/81` = `6.2%`).
- **Con máscara parcial** ([v4_validation_masked.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round1_refinement/v4_validation_masked.json)): `{'model_smoke_pass': 5, 'masked_context_model_smoke_pass': 55, 'masked_no_usable_attacker_pose_during_action': 17, 'masked_no_verified_attacker_during_action': 4}` -> **`60/81` (`74.1%`) utilizables para entrenamiento** (`21` descartadas: `17` sin pose usable del atacante, `4` sin identidad verificada del atacante).

## Limpieza de temporales
- Eliminados `460` archivos temporales (`274.55 MiB`): `200` JPGs RGB, `88` overlays, `89` hojas de revisión articular y `83` hojas de detalle. Registro: [round1_cleanup_20261125.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/barboza_yusuff/round1_refinement/round1_cleanup_20261125.json).
