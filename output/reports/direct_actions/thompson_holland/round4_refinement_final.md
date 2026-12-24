# Stephen Thompson vs. Kevin Holland (UFC Orlando) — Round 4 Refinement Final

- **Pelea:** `stephen_thompson_vs_kevin_holland_ufc_orlando__9yv28rKSYpY` (`th`)
- **Round:** 4 (`12,887` frames, `806` hojas RGB, `29.97003 fps`)
- **Acciones en bruto:** `91` (`67` Thompson, `24` Holland)
  - Distribución: `punch_head: 51`, `kick_head: 16`, `kick_leg: 10`, `kick_body: 8`, `punch_body: 4`, `other_strike: 2`
  - `same_class_deep_overlaps`: `0` | Intervalos ambiguos: `9`

## Resultados de Refinamiento `v4`

- **Identidad visual:** `2,524/2,524` frames revisados (`373` spans, `91/91` ventanas completas).
- **Revisión de articulaciones (Pass-1 + Detalles):** `207/207` hojas revisadas, `25` intervalos marcados, `18` hojas de detalle inspeccionadas, `454` exclusiones guardadas (`0` sin verificar).
- **Validación estricta (`v4_validation.json`):** `17` (`18.7%`) `model_smoke_pass`, `74` `identity_unresolved`.
- **Validación enmascarada (`v4_validation_masked_context.json`):** `17` `model_smoke_pass` + `72` `masked_context_model_smoke_pass` = **`89` (`97.8%`)** utilizables (`2` `masked_no_verified_attacker_during_action`).

## Limpieza

- Purgados `1,239` archivos intermedios (`758.20 MiB`).
