# Reporte de anotación directa — Round 5, hojas 225–240

- Pelea: Alexander Volkanovski vs Max Holloway II, UFC 251
- Cuadros revisados: 3584–3839 (256 cuadros RGB)
- Acciones añadidas: 5
- Revisión canónica: 125
- Próximo punto: hoja 241, cuadro 3840

## Acciones añadidas

- Frames 3664–3671: `punch_body` — Alexander Volkanovski. Golpe recto corto de Volkanovski al tronco; la mano roja se extiende y recupera.
- Frames 3672–3678: `punch_head` — Max Holloway. Contra de Holloway hacia la cabeza/guardia durante el avance de Volkanovski; acción simultánea.
- Frames 3796–3807: `punch_head` — Max Holloway. Jab de Holloway a la cabeza/guardia; extensión clara frente a Volkanovski que baja su nivel.
- Frames 3810–3815: `punch_head` — Alexander Volkanovski. Jab de respuesta de Volkanovski hacia la cabeza/guardia de Holloway.
- Frames 3816–3826: `kick_leg` — Alexander Volkanovski. Patada baja de Volkanovski a la pierna adelantada de Holloway; elevación, extensión y recogida visibles.

## Conteo acumulado

- Acciones: 96
- Solapes simultáneos entre peleadores: 26

| Clase | Conteo |
|---|---:|
| `punch_head` | 66 |
| `punch_body` | 9 |
| `kick_leg` | 6 |
| `kick_body` | 7 |
| `kick_head` | 2 |
| `other_strike` | 5 |
| `ambiguous` | 1 |

| Peleador | Acciones |
|---|---:|
| Alexander Volkanovski | 42 |
| Max Holloway | 54 |

## Simultaneidad

Los cinco intervalos agregados en este lote no se cruzan entre peleadores. La respuesta alta de Holloway (3672–3678) comienza un cuadro después del golpe al cuerpo de Volkanovski (3664–3671); por eso se conserva como secuencia inmediata, no como simultánea. El jab alto de Holloway (3796–3807), el jab de Volkanovski (3810–3815) y la patada baja de Volkanovski (3816–3826) también tienen ventanas separadas.

Se excluyó el contacto de 3712–3728 por incertidumbre entre golpe y control de clinch. No se generó PDF; refinamiento y entrenamiento siguen pendientes.
