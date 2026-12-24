# Stephen Thompson vs. Kevin Holland (UFC Orlando) — Round 1 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round1.mp4` (`9,231` frames, `29.97003` FPS)
- **Anotación RGB directa:** [stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round1.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round1.json) — `96` acciones (`37` Thompson, `59` Holland), `577/577` hojas RGB cubiertas, `0` solapamientos duplicados.
- **Pipeline de pose:** `data/processed/poses_direct_actions/stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY__round1` (`930.77 s`, `cpu`, `13.43 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,393/2,393` frames revisados en `198` hojas de overlay (`329` spans fusionados, `96/96` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round1_refinement/identity_decisions.json).
  - `stephen_thompson`: `2,044` verificados (`85.4%`), `78` ausentes, `266` `wrong_person`, `5` duplicados.
  - `kevin_holland`: `2,070` verificados (`86.5%`), `50` ausentes, `273` `wrong_person`.
- **Revisión articular Pass-1:** `198/198` hojas revisadas (`45` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round1_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `43` hojas de detalle inspeccionadas -> `1,629` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round1_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round1_refinement/v4_validation.json)): `{'model_smoke_pass': 26, 'identity_unresolved': 70}` -> **`26/96` (`27.1%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round1_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 26, 'masked_context_model_smoke_pass': 66, 'masked_no_usable_attacker_pose_during_action': 1, 'masked_no_verified_attacker_during_action': 3}` -> **`92/96` (`95.8%`) utilizables para entrenamiento** (`4` descartadas: `3` en `punch_head`, `1` en `other_strike`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 58 | 14 | 55 | 3 |
| `kick_leg` | 13 | 8 | 13 | 0 |
| `kick_body` | 11 | 3 | 11 | 0 |
| `kick_head` | 8 | 0 | 8 | 0 |
| `other_strike` | 5 | 0 | 4 | 1 |
| `punch_body` | 1 | 1 | 1 | 0 |
| **Total** | **96** | **26** | **92** | **4** |

## Limpieza de temporales
- Eliminados `1,017` archivos temporales (`624.45 MiB`): `577` JPGs RGB, `198` overlays, `199` archivos de revisión articular Pass-1 y `43` hojas de detalle. Registro: [round1_cleanup_20261215.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/thompson_holland/round1_refinement/round1_cleanup_20261215.json).
