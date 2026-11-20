# Estado de refinamiento — Volkanovski–Holloway II, round 2

Fecha: 17 de noviembre de 2026. Se completó la máscara explícita de identidad y se validaron las 127 ventanas que el chequeo estricto dejaba fuera. No se entrenó ni se publicaron ejemplos para entrenamiento.

## Anotación de origen

- Revisión de anotación: **490**; **218 acciones** en **8602 cuadros**; **538/538 hojas RGB** revisadas.
- Acciones simultáneas preservadas: **65 intervalos** según el registro del round.
- SHA-256 de la anotación: `82f011a7b22eaad934920deaaea2ebe01217194353e9dad206d223eb68da55c6`. La revisión de poses no cambió las etiquetas.

## Resultado del cargador v4 con máscaras por cuadro

| Clase | Acciones | Contexto completo | Contexto parcial con pose del atacante | Atacante enmascarado durante todo el golpe |
|---|---:|---:|---:|---:|
| `kick_body` | 19 | 7 | 11 | 1 |
| `kick_head` | 2 | 0 | 1 | 1 |
| `kick_leg` | 17 | 11 | 6 | 0 |
| `other_strike` | 8 | 0 | 8 | 0 |
| `punch_body` | 45 | 19 | 25 | 1 |
| `punch_head` | 127 | 54 | 70 | 3 |
| **Total** | **218** | **91** | **121** | **6** |

Las **127 ventanas restantes** se procesaron: **121** conservan poses verificadas del atacante durante la acción y dejan sin datos los cuadros/contextos no verificados; **6** tienen la máscara del atacante vacía durante el golpe porque no hay un cuadro del evento con identidad confirmada. No se propagaron identidades ni se rellenaron poses por suposición. El pase técnico del modelo ejecutó 218 ventanas, incluidas las seis con máscara vacía, solo para comprobar la ruta de características y el forward.

El validador estricto continúa reportando 127 ventanas sin vínculo de identidad completo durante toda la ventana de contexto. Ese conteo describe el requisito de vínculo completo; el reporte `v4_validation_masked_context.json` describe la validación que respeta las máscaras por cuadro.

## Identidad, geometría y máscaras

- Se revisaron **3831/3831 cuadros de contexto** y quedaron registradas **218/218 ventanas**. No se reutilizó un mapa global de IDs.
- **Max Holloway:** 3566 verificados, 97 ausentes, 168 con seguimiento sobre otra persona, 0 sin resolver.
- **Alexander Volkanovski:** 3509 verificados, 235 ausentes, 86 con seguimiento sobre otra persona, 1 sin resolver.
- La decisión de Volkanovski en el cuadro **2295** sigue sin resolverse: la detección mezcla la zona del peleador con el árbitro y no permite confirmar la identidad. Se dejó enmascarada.
- `geometry_masks.npz` tiene forma `[218, 123, 2, 17, 2]`. Se agregó `identity_verified_mask` separado de las máscaras geométricas: **13 353/14 610** pares identidad-cuadro dentro de contextos válidos están verificados; los otros **1 257** permanecen enmascarados. `point_mask`: 196 532; `frame_mask`: 13 154; `velocity_mask`: 173 359.
- `target_mask`: **218/218**; `training_mask`: **0/218**. No es un conjunto aprobado para entrenamiento.

## Tracking y validación

Tracking y pose se calcularon en CPU: 474.8 s de tracking y 184.0 s de pose. La cobertura del extractor no equivale a precisión de identidad.

- Validación estricta: 91 ventanas con identidad completa y **127** sin enlace completo a través de todo el contexto.
- Validación con máscaras por cuadro: **121** pases parciales y **6** ventanas con atacante completamente enmascarado durante el golpe. El modelo v4 sin entrenar completó el forward técnico; esto no mide calidad predictiva.
- `training_ready=false`; no se entrenó.

## Artefactos y limpieza

Se conservaron la anotación, el video, el manifiesto compacto, `pose.jsonl`, `tracking.jsonl`, `identity_decisions.json`, `geometry_masks.npz`, `geometry_report.json`, los dos informes de validación y este reporte. Las hojas RGB y los overlays ya purgados no son requeridos para regenerar los contextos de las acciones: los scripts ahora reconstruyen las ventanas a partir de la anotación canónica.
