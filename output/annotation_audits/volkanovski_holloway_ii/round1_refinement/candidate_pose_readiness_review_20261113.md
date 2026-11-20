# Revisión de candidatas de pose — Volkanovski vs. Holloway II, R1

**Fecha:** 2026-11-13  
**Acciones candidatas revisadas:** 82  
**Aprobadas para entrenamiento:** 0  
**Estado:** `training_ready=false`; esta revisión recomienda prioridades, no activa `training_mask`.

## Método

Contrasté las 82 candidatas con sus cuadros de evento, decisiones de identidad y máscaras vigentes. La auditoría visual anterior ya había recorrido los cuadros consecutivos de las 162 ventanas. En esta segunda pasada volví a comprobar la consistencia por cuadro de todas las candidatas y amplié visualmente 17 casos: las seis acciones `punch_body`/`kick_head` y las once ventanas con huecos de identidad o de articulaciones críticas. Las imágenes de esta comprobación están en `candidate_review_20261113/`.

Como filtro, comprobé la identidad del atacante y la presencia de una cadena de articulaciones de golpe por cuadro: hombro-codo-muñeca para puños y cadera-rodilla-tobillo para patadas. Los huecos de un cuadro se mantienen enmascarados; no interpolé puntos. La disponibilidad del rival se informa por separado. Este filtro ayuda a priorizar, pero no sustituye la aprobación visual por acción ni la validación del adaptador v4.

## Resultado por clase

| Clase | Prioridad A: ambas identidades estables y cadena del atacante disponible | Condicional: atacante estable, hueco de identidad del rival | Retener: hueco del atacante o de su cadena de golpe | Total candidato |
|---|---:|---:|---:|---:|
| `punch_head` | 40 | 7 | 5 | 52 |
| `punch_body` | 2 | 2 | 0 | 4 |
| `kick_leg` | 13 | 2 | 3 | 18 |
| `kick_body` | 2 | 1 | 3 | 6 |
| `kick_head` | 1 | 1 | 0 | 2 |
| **Total** | **58** | **13** | **11** | **82** |

### Prioridad A — 58

Son las candidatas más sólidas para una decisión final de aprobación: ambas identidades están verificadas en todos los cuadros del evento y la cadena de la extremidad del atacante que se revisó permanece disponible. Esto no significa que los 17 puntos estén presentes en cada cuadro; los puntos secundarios faltantes siguen enmascarados.

### Condicionales por identidad del rival — 13

El atacante conserva su cadena de golpe, pero el rival tiene al menos un cuadro `wrong_person`, `absent` o `unresolved`. Once ventanas tienen una pérdida puntual o breve y pueden evaluarse con las máscaras vacías. Dos no sirven como ejemplos pareados mientras no se recupere la identidad del rival:

- Ventana 84, `kick_body`, 4467–4479: rival `wrong_person` en todo el evento.
- Ventana 127, `punch_head`, 6729–6744: rival `wrong_person` en todo el evento.

Esas dos podrían considerarse solo para supervisión del atacante si el adaptador v4 admite explícitamente ejemplos sin pose fiable del rival.

### Retener — 11

Cinco tienen un hueco que elimina la pose del atacante o la extremidad inferior durante la acción:

- Ventana 60, `kick_body`, frame 3332: ambos atletas `unresolved`, pose del atacante 0/17.
- Ventana 145, `kick_body`, frame 7646: se eliminan ambas rodillas y ambos tobillos; las caderas permanecen, pero la geometría de la pierna desaparece en ese cuadro.
- Ventana 146, `kick_leg`, frame 7648: Volkanovski `absent`, pose 0/17.
- Ventana 156, `kick_body`, frame 8352: Holloway `absent`, pose 0/17.
- Ventana 137, `punch_head`, frame 7142: Volkanovski `wrong_person`, pose 0/17.

Seis tienen un hueco en una parte del brazo o la pierna de golpeo. Recomiendo dejarlas fuera de la aprobación estricta hasta resolver si la máscara parcial basta para ese evento:

- Ventana 31, `kick_leg`, 1992–1996: faltan ambos tobillos en cinco cuadros consecutivos.
- Ventana 51, `kick_leg`, cuadros 2973 y 2975: faltan ambos tobillos; también falta una rodilla en cada cuadro.
- Ventana 70, `punch_head`, frame 3819: falta la muñeca derecha del brazo de golpeo.
- Ventana 81, `punch_head`, frame 4226: faltan codo y muñeca izquierdos del brazo que llega al rival.
- Ventana 100, `punch_head`, frame 5437: faltan codo y muñeca derechos del brazo que golpea.
- Ventana 114, `punch_head`, cuadros 6183 y 6192: la muñeca derecha falta en todo el evento y hay huecos puntuales del brazo izquierdo que se extiende al rival.

## Solapes y estado de publicación

41 de las 82 candidatas se solapan con otra acción anotada. Los pares simultáneos y las acciones combinadas permanecen como registros separados; esta revisión no modificó ni fusionó etiquetas.

No cambié `identity_decisions.json`, `geometry_masks.npz`, `joint_exclusions.json` ni las anotaciones RGB. Las 82 siguen con `training_approved=false` y las 162 máscaras de entrenamiento continúan desactivadas. Recomendación: someter primero las 58 de prioridad A a decisión final; revisar aparte las 13 con huecos del rival y mantener retenidas las 11 señaladas hasta resolver sus huecos.
