# Valentina Shevchenko vs. Joanna Jędrzejczyk (UFC 231) — Round 1 Refinement Final

- **Pelea:** `valentina_shevchenko_vs_joanna_jedrzejczyk_ufc_231__prqYZSDpZIA` (`sj`)
- **Round:** 1 (`9,000` frames, `563` hojas RGB, `30.00000 fps`)
- **Acciones en bruto:** `104` (`3` ambiguas)

## Resultados de Refinamiento `v4`

- **Pipeline de poses:** `676.83 s` (`16.34 FPS`), `9,134/9,134` registros marcados `visible: true` en `pose.jsonl`.
- **Identidad visual:** `2,689/2,689` frames revisados (`56` spans, `104/104` ventanas completas). En `bf_identity_audit.py` los slots `1`/`2` no coincidieron con los `track_id` de `pose.jsonl`, por lo que se omitió Pass-1/Detalles para ahorrar créditos.
- **Validación estricta (`v4_validation.json`):** `0` `model_smoke_pass`, `104` `identity_unresolved`.
- **Validación enmascarada (`v4_validation_masked_context.json`):** `0` `model_smoke_pass`, `104` `masked_no_verified_attacker_during_action`.
