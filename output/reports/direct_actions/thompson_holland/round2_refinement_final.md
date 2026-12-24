# Stephen Thompson vs. Kevin Holland (UFC Orlando) — Round 2 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round2.mp4` (`8,961` frames, `29.97003` FPS)
- **Anotación RGB directa:** [stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round2.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round2.json) — `114` acciones (`54` Thompson, `60` Holland), `561/561` hojas RGB cubiertas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round2` (`872.44 s`, `cpu`, `13.80 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,674/2,674` frames revisados en `222` hojas de overlay (`368` spans fusionados, `114/114` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round2_refinement/identity_decisions.json).
  - `stephen_thompson`: `2,467` verificados (`92.3%`), `73` ausentes, `133` `wrong_person`, `1` duplicado.
  - `kevin_holland`: `2,280` verificados (`85.3%`), `71` ausentes, `322` `wrong_person`, `1` duplicado.
- **Revisión articular Pass-1:** `222/222` hojas revisadas (`19` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round2_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `19` hojas de detalle inspeccionadas -> `865` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round2_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round2_refinement/v4_validation.json)): `{'model_smoke_pass': 27, 'identity_unresolved': 87}` -> **`27/114` (`23.7%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round2_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 27, 'masked_context_model_smoke_pass': 83, 'masked_no_verified_attacker_during_action': 4}` -> **`110/114` (`96.5%`) utilizables para entrenamiento** (`4` descartadas en `punch_head`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 84 | 20 | 80 | 4 |
| `kick_head` | 10 | 1 | 10 | 0 |
| `kick_leg` | 9 | 3 | 9 | 0 |
| `kick_body` | 9 | 3 | 9 | 0 |
| `punch_body` | 2 | 0 | 2 | 0 |
| **Total** | **114** | **27** | **110** | **4** |

## Limpieza de temporales
- Eliminados `1,025` archivos temporales (`637.37 MiB`): `561` JPGs RGB, `222` overlays, `223` archivos de revisión articular Pass-1 y `19` hojas de detalle. Registro: [round2_cleanup_20261215.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round2_refinement/round2_cleanup_20261215.json).
