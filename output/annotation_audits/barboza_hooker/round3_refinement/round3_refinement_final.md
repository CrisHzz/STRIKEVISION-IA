# Refinamiento Final — Edson Barboza vs. Dan Hooker (UFC Milwaukee) · Round 3

- **JSON canónico:** `data/annotations/action_strikes_direct_v1/edson_barboza_vs_dan_hooker_ufc_milwaukee__ohgMDvJtY_M__round3.json` (`revision: 77`, `72` acciones + `3` ambiguas)
- **Identidad visual:** `1,525 / 1,525` cuadros requeridos revisados (`72 / 72` ventanas completas, `0` pendientes) en `identity_decisions.json`
- **Revisión de articulaciones:** `125 / 125` hojas inspeccionadas (`30` intervalos marcados → `15` hojas de detalle → `292` exclusiones de `(cuadro, peleador, articulación)` guardadas en `joint_exclusions.json`)
- **Máscaras finales (`geometry_masks.npz`):** reconstruidas tras exclusiones
- **Validación v4/v5 post-limpieza:**
  - **Estricta (`v4_validation.json`):** `model_smoke_pass: 33`, `identity_unresolved: 39`
  - **Enmascarada (`v4_validation_masked.json`):** `model_smoke_pass: 33`, `masked_context_model_smoke_pass: 37` (**`70 / 72` utilizables**, `97.2%`), `masked_no_verified_attacker_during_action: 2`
- **Estado de entrenamiento:** pelea completa (Rounds 1–3) lista para promoción al corpus cuando el usuario lo autorice.
