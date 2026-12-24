# Stephen Thompson vs. Kevin Holland (UFC Orlando) — Round 3 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round3.mp4` (`9,290` frames, `29.97003` FPS)
- **Anotación RGB directa:** [stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round3.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round3.json) — `120` acciones (`62` Thompson, `58` Holland), `581/581` hojas RGB cubiertas, `0` solapamientos duplicados.
- **Pipeline de pose:** `data/processed/poses_direct_actions/stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round3` (`950.17 s`, `cpu`, `12.99 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,718/2,718` frames revisados en `223` hojas de overlay (`368` spans fusionados, `120/120` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round3_refinement/identity_decisions.json).
  - `stephen_thompson`: `2,519` verificados (`92.7%`), `34` ausentes, `165` `wrong_person`.
  - `kevin_holland`: `2,319` verificados (`85.3%`), `82` ausentes, `312` `wrong_person`, `5` duplicados.
- **Revisión articular Pass-1:** `223/223` hojas revisadas (`33` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round3_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `26` hojas de detalle inspeccionadas -> `277` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round3_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round3_refinement/v4_validation.json)): `{'model_smoke_pass': 32, 'identity_unresolved': 88}` -> **`32/120` (`26.7%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round3_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 32, 'masked_context_model_smoke_pass': 86, 'masked_no_verified_attacker_during_action': 2}` -> **`118/120` (`98.3%`) utilizables para entrenamiento** (`2` descartadas: `1` en `punch_head`, `1` en `other_strike`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 85 | 23 | 84 | 1 |
| `kick_leg` | 12 | 5 | 12 | 0 |
| `kick_body` | 11 | 4 | 11 | 0 |
| `kick_head` | 6 | 0 | 6 | 0 |
| `other_strike` | 4 | 0 | 3 | 1 |
| `punch_body` | 2 | 0 | 2 | 0 |
| **Total** | **120** | **32** | **118** | **2** |

## Limpieza de temporales
- Eliminados `1,054` archivos temporales (`662.12 MiB`): `581` JPGs RGB, `223` overlays, `224` archivos de revisión articular Pass-1 y `26` hojas de detalle. Registro: [round3_cleanup_20261217.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round3_refinement/round3_cleanup_20261217.json).
