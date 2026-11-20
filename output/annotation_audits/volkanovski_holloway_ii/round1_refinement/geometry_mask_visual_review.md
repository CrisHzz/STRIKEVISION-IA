# Validación visual de geometría y máscaras — Round 1

**Pelea:** Alexander Volkanovski vs. Max Holloway II  
**Fecha de actualización:** 2026-11-13  
**Evidencia geométrica previa:** 162/162 ventanas y 510 hojas revisadas. **Revisión visual de pose completada:** 162/162 ventanas. **Aprobadas para entrenamiento:** 0/162  
**Estado para entrenamiento:** NO LISTO (`training_ready: false`)

## Alcance y método

La revisión cubre las 162 ventanas de acción y sus 510 hojas de pose, identidad y máscara. Se hizo una segunda pasada priorizada en los intervalos de clinch, oclusión, cambio de cámara y tracking dudoso. La revisión visual de hojas no equivale a inspeccionar todos los 9.081 cuadros fuente del round. La excepción documentada es la ventana 155, cuyos 42 cuadros de contexto, 8248–8289, se renderizaron y revisaron individualmente a resolución completa.

En la inspección se comparó la pose conservada con el cuerpo visible, se verificaron estados de identidad por cuadro y se anularon articulaciones cuando la oclusión impedía asignarlas con confianza. No se interpolaron ni se inventaron puntos. Las imágenes de contexto completo están en `fullres_geometry_review_*`; las máscaras aplicadas se pueden cotejar en la carpeta de overlays cuyo SHA se indica abajo.

## Defectos confirmados y correcciones

### Volkanovski — pose fusionada, frames 2110–2127

- La cabeza y los brazos de la pose correspondían a la figura del fondo, mientras el torso y las caderas seguían a la figura del frente.
- Se excluyeron las 17 articulaciones de Volkanovski en esos cuadros. No se modificaron las poses fuente.
- Evidencia: hojas enmascaradas originales 032–034, registradas en `joint_exclusions.pre_lowerbody_correction_20261112.json`.

### Holloway — geometría inferior contaminada por oclusión, frames 8276–8289

- La inspección de los 42 cuadros de la ventana 155 mostró que la pose inferior de Holloway se comprimía sobre la cabeza, espalda y parte superior del cuerpo de Volkanovski durante el clinch. Se confirma en los cuadros 8276, 8280, 8284 y 8288.
- Se excluyeron únicamente `left_hip`, `right_hip`, `left_knee`, `right_knee`, `left_ankle` y `right_ankle` de Holloway en 8276–8289. Se conservan cabeza, tronco y brazos cuando siguen al peleador; en los puntos no visibles la máscara ya queda vacía.
- Evidencia individual a resolución completa: `fullres_geometry_review_8248_8289/frame_08276.jpg`, `frame_08280.jpg`, `frame_08284.jpg` y `frame_08288.jpg`; secuencia completa y hojas de contacto en la misma carpeta.

## Corrección de evidencia visual — ventana 124 (2026-11-13)

La hoja `review_contact_sheets_20261113_batch5/124_b1a5b47d_6703_6712.jpg` etiquetaba el primer mosaico como frame 6703, pero dibujaba las detecciones de frame 6700 (filas 13402/13401). Se verificó el intervalo contra `geometry_masks.npz`, `identity_decisions.json` y los overlays hash-addressed vigentes. En frame 6703, Volkanovski usa la fila 13408 y Holloway la 13407; ambas poses aparecen sobre las peleadoras, y el atacante mantiene 17/17 puntos durante 6703–6712. La evidencia corregida, con los diez cuadros del evento, está en `review_contact_sheets_20261113_correction/124_b1a5b47d_6703_6712_aligned.jpg`.

Se retira la conclusión falsa de tracking sobre el árbitro y la ventana 124 pasa a candidata geométrica del atacante. Los huecos de codo/muñeca de Holloway se conservan; `training_approved=false`. No se modificaron anotaciones, identidad, tracking ni máscaras, por lo que no fue necesario reconstruir estas últimas. El recuento vigente es **82 candidatas, 80 retenidas, 0 aprobadas**.

## Resultado de las máscaras y validación técnica

- Exclusiones registradas: 23 entradas en `joint_exclusions.json` (17 puntos de la fusión anterior y 6 puntos inferiores de Holloway).
- Máscaras reconstruidas y renderizadas bajo SHA-256 `7afd08d15653d83b460c2b7ff3d5ae5654df7855665105dd25a81a2e0162fd31`, en `masked_overlays/7afd08d15653d83b460c2b7ff3d5ae5654df7855665105dd25a81a2e0162fd31/`.
- Comprobación de máscaras: para Holloway, las seis articulaciones inferiores son cero y sus coordenadas son cero en todos los cuadros 8276–8289; las articulaciones superiores verificables se conservan. La validación v4 volvió a procesar las 162 acciones: 142 `model_smoke_pass`, 16 `ambiguous` y 4 `no_usable_attacker_during_action`.
- Esta comprobación es una validación técnica de entradas, no una métrica de rendimiento ni aprobación para entrenar. Las 16 acciones ambiguas siguen fuera de los positivos y `training_mask` permanece falso.
- Los pares simultáneos anotados se conservan en el JSON de acciones. Una pose anulada por identidad u oclusión no se vuelve supervisión de pose por conservarse el evento RGB.

## Segunda pasada de intervalos de riesgo

| Ventana(s) | Frames | Revisión realizada | Resultado |
| --- | ---: | --- | --- |
| 82 | 4306–4340 | Hojas RGB/enmascaradas y 9 cuadros ampliados (4312, 4315, 4320, 4325, 4326, 4330, 4338–4340). | No se confirma otra fusión; conservar vacíos los puntos en estados no verificados. |
| 90 | 4919–4927 | Hojas y 6 cuadros ampliados (4919, 4923–4927). | Contacto breve; sin nueva fusión confirmada. |
| 97–98 | 5156–5177 | Cuadros 5156–5162 están invalidados por identidad; cuadros 5163–5177 revisados en resolución completa. | Identidad y máscaras vuelven a corresponder tras la transición; sin nueva exclusión. |
| 105 | 5664–5678 | Los 15 cuadros revisados a resolución completa. | La pose de Volkanovski se anula cuando el track candidato corresponde al árbitro; las identidades vuelven en 5678. |
| 109–110 | 5783–5803 y 5953–5974 | Hojas RGB/enmascaradas; los 22 cuadros 5953–5974 ampliados. | En oclusiones o pérdidas la máscara queda vacía; no se confirmó una segunda fusión. |
| 122 | 6624–6637 | Hojas RGB y enmascaradas; estados por cuadro. | Volkanovski queda anulado como `wrong_person`/`unresolved` en 6622–6635; reaparece desde 6636. |
| 124–143 | 6703–7475 | Hojas RGB/enmascaradas de las ventanas 124–143 y 8 cuadros ampliados (6703, 6716, 6725, 6736, 6745, 6751, 6752, 6756). Se comprobaron también las ventanas 140–143, alrededor de 7289–7475. | Las poses se conservan solo con identidad verificada; tramos `wrong_person` quedan anulados. No se confirmó otra fusión. |
| 155 | 8248–8289 | Los 42 cuadros fuente revisados individualmente a resolución completa. | Fusión inferior de Holloway confirmada y corregida para 8276–8289. |
| 160–162 | 8461–8513 | Hojas y 10 cuadros ampliados (8493, 8496, 8500, 8504, 8508–8513). | Clinch final; sin otra fusión inequívoca confirmada. |

Las fechas y selecciones de cuadros describen exactamente el alcance de esta pasada. No se afirma que cada cuadro de cada intervalo de la tabla haya tenido inspección individual en resolución completa.

## Integridad y estado de los datos

Se actualizaron `joint_exclusions.json`, `geometry_masks.npz`, `geometry_report.json`, `v4_validation.json` y las hojas enmascaradas. Las versiones inmediatamente anteriores se conservaron como `joint_exclusions.pre_lowerbody_correction_20261112.json`, `geometry_masks.pre_lowerbody_correction_20261112.npz`, `geometry_report.pre_lowerbody_correction_20261112.json` y `v4_validation.pre_lowerbody_correction_20261112.json`. También se conservan las copias anteriores a la primera corrección de fusión.

`pose.jsonl`, `tracking.jsonl`, el JSON de anotaciones y `identity_decisions.json` permanecen intactos. No se entrenó el modelo ni se marcó ninguna acción como lista. El round sigue en `training_ready: false`.

## Comprobación diagnóstica del cargador real v4

Se ejecutó `write_action_corpus` y la ruta real `AuditedPose` con una configuración temporal aislada. El cargador leyó las **162 acciones** de este round: 142 quedaron con pose activa del atacante, 16 ambiguas y 4 sin pose utilizable del atacante. Las 162 secuencias usan el extractor v4 con 32 pasos, contexto de 0,8 s y 206 características. El informe y las muestras de auditoría están en `v4_loader_validation_20261112/`.

El scratch marcó la pelea como `train_only` únicamente en su propia configuración y no modificó la configuración ni el corpus oficiales. El scratch resultó en 43.559 muestras totales y 45 rounds. **No es el corpus definitivo:** para poder correr en este checkout se omitieron las cinco entradas directas de Volkanovski–Holloway I, cuyas rutas configuradas bajo `output/annotation_audits/volkanovski_holloway_i/` no existen aquí; se añadió solo Volkanovski–Holloway II R1. El corpus oficial vigente sigue intacto.

Las máscaras mantienen `training_mask=false`, pero el constructor del corpus no interpreta ese campo como aprobación: la configuración explícita de una pelea puede producir registros `positive`. Por esa razón el scratch es solo diagnóstico y no se debe usar para entrenar. El round sigue en `training_ready: false`.

## Pendiente para publicar el round

1. Completar la aprobación visual de las articulaciones que se quieran supervisar; esta pasada de alto riesgo no certifica cada articulación retenida en cada acción.
2. Resolver la procedencia faltante de Volkanovski–Holloway I antes de intentar reproducir el corpus oficial desde su configuración actual.
3. Añadir este round a la configuración oficial solo después de que se apruebe su alcance de supervisión. No entrenar ni cambiar `training_mask` durante la validación.

## Tanda de revisión visual de poses — 2026-11-12

Se revisaron cinco ventanas completas en las hojas consecutivas de pose y máscara; en las tres primeras también se contrastaron los registros de tracking y pose fuente. Las hojas muestran todos los cuadros del contexto a resolución de mosaico (480×270 por cuadro), por lo que este alcance no equivale a inspección individual nativa de cada cuadro. El registro estructurado, con los rangos exactos y los hashes de fuentes, está en `visual_pose_review_batch_20261112.json`.

| Acción | Hallazgo | Decisión para pose |
| --- | --- | --- |
| `77b9f3ef` — `kick_leg`, Volkanovski, 98–107 | Identidad verificada 98–102. En 103–107 el track cambia al borde izquierdo y queda correctamente enmascarado como `wrong_person`. Falta el tobillo izquierdo en 98–102. | No usar la pose del evento completo. |
| `09015095` — `kick_leg`, Holloway, 271–284 | Identidad verificada. La pose fuente no contiene rodillas/tobillos al inicio; el tobillo izquierdo sigue ausente hasta 276. | No usar la pose del evento completo. |
| `d93ae105` — `kick_leg`, Volkanovski, 353–365 | Identidades verificadas y cuerpos alineados. La fuente carece de ambos tobillos al inicio y del tobillo derecho durante todo el evento. | No usar la pose del evento completo. |
| `df4dcb9c` — `kick_head`, Holloway, 7550–7567 | Alineación estable; los 17 puntos del atacante, incluidos rodillas y tobillos, están retenidos en cada cuadro. | Candidato geométrico. |
| `dbd2ada8` — `kick_head`, Holloway, 8422–8439 | Alineación estable y puntos de pierna conservados. Solo falta el codo izquierdo al final (8439); el rival queda parcialmente ocluido al cerrar el intercambio. | Candidato geométrico. |

No hay solapamientos de intervalos de anotación con otra acción en estas cinco ventanas; no se modificó el JSON de acciones. Los dos `kick_head` son candidatos para la siguiente revisión, no aprobaciones de entrenamiento. `training_mask` sigue falso y el round permanece `training_ready=false`.


### Tanda de revisión visual de poses — diez ventanas `kick_body` — 2026-11-12

Se inspeccionaron todos los cuadros consecutivos de contexto de las acciones 15, 40, 60, 69, 83, 84, 122, 145, 152 y 156 del manifiesto, y se contrastaron los estados de identidad y puntos en `identity_decisions.json` y `geometry_masks.npz`. La evidencia visual está en los mosaicos del SHA vigente `7afd08d15653d83b460c2b7ff3d5ae5654df7855665105dd25a81a2e0162fd31`; cada cuadro aparece a 480×270. Esta tanda no equivale a inspección nativa de cada cuadro ni a aprobación de entrenamiento.

| Acción | Hallazgo principal | Decisión de pose |
| --- | --- | --- |
| `b39dd179` — Volkanovski, 932–946 | Faltan rodilla y tobillo derechos desde 933 hasta el final. | Retener la pose de todo el evento. |
| `6df7b8c6` — Holloway, 2551–2564 | Patada frontal al torso coherente; falta el tobillo derecho solo en 2561. Se solapa con el `punch_head` de Holloway (2563–2564). | Candidato con hueco de un cuadro; conservar ambos eventos. |
| `1c69eea0` — Holloway, 3325–3341 | Identidad y pose de ambos atletas sin resolver en 3332; la máscara elimina ambas poses. Se solapa con `punch_head` de Holloway (3325–3328). | Candidato fuera del cuadro enmascarado; mantener el solape. |
| `1bcc838a` — Holloway, 3729–3746 | Tobillo izquierdo ausente en 3745–3746; el rival se pierde en varios cuadros del cruce. Se solapa con el `ambiguous` de Volkanovski (3729–3738). | Retener pose del evento completo; conservar el estado ambiguo. |
| `0806fa29` — Holloway, 4418–4431 | Patada y geometría inferior alineadas; falta el tobillo derecho en 4419. | Candidato con un hueco de tobillo. |
| `770df29f` — Volkanovski, 4467–4479 | Pose inferior del atacante disponible; Holloway queda `wrong_person` y enmascarado durante los 13 cuadros. | Candidato solo para la pose del atacante; pose del rival retenida. |
| `57012eda` — Holloway, 6624–6637 | Faltan tobillos durante casi todo el evento, la máscara del atacante queda vacía en 6625 y el rival está `wrong_person`/`unresolved` hasta 6635. | Retener pose del evento completo. |
| `b8468063` — Holloway, 7639–7658 | Caderas, rodillas y tobillos se excluyen en 7646. La patada se solapa con dos `kick_leg` de Volkanovski: 7640–7655 y el cuadro 7658. | Candidato con hueco inferior puntual; conservar las tres acciones sin fusionarlas. |
| `617db4c6` — Holloway, 7904–7917 | Falta el tobillo izquierdo en todo el evento y la rodilla izquierda en dos tramos. Se solapa con `punch_head` de Volkanovski (7904–7908). | Retener pose del evento completo; mantener ambos golpes simultáneos. |
| `4968d06f` — Holloway, 8340–8360 | Holloway queda `absent` en 8352 y la máscara retira su pose solo en ese cuadro; el resto permanece alineado. | Candidato con un cuadro ausente, sin interpolarlo. |

Los solapes de 7640–7655 y 7904–7908 son acciones simultáneas entre peleadores y permanecen en el JSON original con sus IDs separados. Los solapes de 2551–2564 y 3325–3341 son entre acciones de Holloway; también se conservan tal como están anotados, sin reinterpretarlos como golpes de dos atletas. No se modificaron anotaciones ni máscaras; `training_mask=false` y `training_ready=false`.

Al cierre de esta tanda, el registro estructurado reunía 15 ventanas: 8 candidatos geométricos (ninguno aprobado) y 7 con pose retenida. La revisión posterior de los dos `kick_leg` simultáneos descrita abajo actualiza el total vigente a 17 ventanas: 10 candidatos y 7 retenidas; restan 145 de las 162 ventanas para esta pasada visual. El detalle exacto por frame, solapes y hashes está en `visual_pose_review_batch_20261112.json`.


### Tanda de revisión visual de los `kick_leg` simultáneos — 2026-11-12

Al revisar la patada al cuerpo de Holloway de 7639–7658 se inspeccionaron también las dos ventanas de `kick_leg` de Volkanovski que se solapan con ella. Se visualizaron todos los cuadros de contexto de ambas acciones y se comprobaron sus máscaras y estados de identidad. Los mosaicos del SHA vigente muestran cada cuadro a 480×270; no constituyen inspección nativa cuadro por cuadro.

| Acción | Hallazgo | Decisión de pose |
| --- | --- | --- |
| `a911a9ba` — Volkanovski, `kick_leg`, 7640–7655 | Simultánea con `kick_body` de Holloway durante todo el intervalo. Volkanovski queda `absent` en 7648 y la máscara elimina los 17 puntos; falta además el tobillo derecho en 7645. | Candidato con los dos huecos ya enmascarados; conservar ambas acciones simultáneas. |
| `fcced437` — Volkanovski, `kick_leg`, 7658–7673 | Rodillas y tobillos conservados; faltan codo y muñeca derechos. Se solapa con `kick_body` de Holloway solo en 7658. | Candidato geométrico; conservar ambas etiquetas separadas y revisar el solape de un cuadro antes de aprobar. |

No se interpolaron puntos ni se alteró el JSON de anotaciones. El acumulado vigente es 17/162 ventanas: 10 candidatas, 7 retenidas y 0 aprobadas para entrenamiento; quedan 145 por revisar. Este acumulado fue actualizado por la tanda siguiente. `training_mask=false` y `training_ready=false`.


### Tanda visual siguiente de `kick_leg` — 2026-11-12

Se revisaron las secuencias consecutivas de diez ventanas más (`kick_leg` 11, 21, 23, 31, 37, 44, 45, 51, 54 y 62), y se contrastaron las identidades y las articulaciones críticas en `identity_decisions.json` y `geometry_masks.npz`. Cada hoja muestra cuadros consecutivos a 480×270; no equivale a inspección RGB nativa de todos los cuadros.

| Acción | Hallazgo | Decisión de pose |
| --- | --- | --- |
| `3bbcb0d8` — Volkanovski, 698–712 | Rodilla y tobillo izquierdos faltan durante todo el evento; tobillo derecho falta en 703. Holloway queda `wrong_person` en 698–702. | Retener la pose del evento. |
| `d0ba875a` — Volkanovski, 1350–1364 | Patada baja alineada; las piernas están completas y ambas identidades se verifican. | Candidato geométrico. |
| `29904cd0` — Holloway, 1379–1395 | Patada baja alineada; solape con su `punch_head` en 1379–1381. | Candidato; conservar ambas etiquetas. |
| `054c22d9` — Volkanovski, 1983–1996 | Pose alineada; falta solo el tobillo izquierdo en 1990. | Candidato con un hueco explícito. |
| `2ba10f9d` — Holloway, 2351–2368 | Caderas, rodillas y tobillos disponibles; seguimiento coherente. | Candidato geométrico. |
| `96ef6036` — Volkanovski, 2659–2675 | Piernas completas; solape con su `punch_head` en 2659–2662. | Candidato; mantener dos eventos separados. |
| `d3cc9b22` — Holloway, 2702–2715 | Patada frontal baja visible y sin huecos críticos. | Candidato geométrico. |
| `10e3a361` — Volkanovski, 2966–2979 | La leyenda de las hojas identifica al actor en verde; Volkanovski ejecuta la patada y Holloway mantiene el intercambio de manos. Se solapa con su `punch_head` en 2966–2967. | Candidato; conservar el posible intercambio simultáneo separado. |
| `642399a4` — Volkanovski, 3162–3176 | Identidades y 17 puntos disponibles, pero la pierna y el contacto quedan parcialmente ocultos en el cruce junto a la reja. | Retener hasta verificar la atribución del golpe. |
| `62446288` — Volkanovski, 3443–3457 | Patada de Volkanovski simultánea con `punch_head` de Holloway en 3443–3448; falta tobillo derecho en 3455. | Candidato con hueco; conservar los dos golpes simultáneos. |

La tanda añade siete candidatos geométricos y retiene tres eventos por pose o atribución. El conteo acumulado queda en **27/162 ventanas: 17 candidatas, 10 retenidas y 0 aprobadas para entrenamiento; quedan 135**. El solape entre la patada de Volkanovski y el golpe de Holloway en 3443–3448 permanece en acciones separadas. Las ambigüedades de 2966–2967 no se corrigen por inferencia y requieren revisar la etiqueta fuente. No se cambiaron las anotaciones ni las máscaras: `training_mask=false`, `training_ready=false`.


### Cuarta tanda visual de `kick_leg` — 2026-11-12

Se inspeccionaron diez ventanas más (`kick_leg` 64, 66, 71, 75, 86, 87, 88, 89, 95 y 103) y se contrastaron las identidades por cuadro, la máscara de las seis articulaciones de pierna/cadera y los solapes anotados. En estas hojas el verde marca al actor del evento y el azul al rival; los colores no identifican permanentemente al mismo peleador.

| Acción | Hallazgo | Decisión de pose |
| --- | --- | --- |
| `7cf00ef4` — Holloway, 3632–3646 | Atacante y piernas coherentes; la identidad del rival queda `unresolved` en 3632–3633. | Candidato solo para pose del atacante; conservar el hueco del rival. |
| `b2279cec` — Holloway, 3683–3694 | Faltan rodillas/tobillos durante el evento y el rival queda `wrong_person` en la mayor parte del tramo. Se solapa con `punch_head` de Holloway (3683–3685). | Retener pose; mantener ambos IDs. |
| `1c22ee58` — Volkanovski, 3823–3837 | Falta rodilla y tobillo izquierdos en todos los cuadros; tobillo derecho falta en 3830–3835. Hay solapes con `punch_head` de ambos atletas. | Retener pose; conservar los tres eventos. |
| `e2d5c404` — Holloway, 4143–4156 | Patada visible; se pierden la rodilla derecha y ambos tobillos solo en 4153. | Candidato con ese cuadro enmascarado. |
| `9ae838ac` — Volkanovski, 4798–4809 | Patada visible; ambos tobillos faltan en 4804. | Candidato con hueco de un cuadro. |
| `24786f22` — Volkanovski, 4830–4847 | Pose del atacante completa; su `kick_leg` se solapa con el `kick_leg` de Holloway (4836–4847). Rival `wrong_person` en 4842–4843. | Candidato para Volkanovski; conservar los dos golpes simultáneos y el hueco del rival. |
| `e070d89e` — Holloway, 4836–4849 | Mismo intercambio simultáneo; el actor queda `wrong_person` en 4842–4843 y pierde ambos tobillos en 4844. | Retener pose hasta resolver identidad; no fusionar acciones. |
| `9feca841` — Holloway, 4870–4879 | Patada y pose inferior coherentes; identidades verificadas. | Candidato geométrico. |
| `151efca2` — Volkanovski, 5125–5141 | Patada frontal visible y piernas completas; solape con su `punch_head` en 5125. | Candidato; mantener ambas etiquetas. |
| `ddba1a6e` — Volkanovski, 5548–5556 | Toma cerrada; ambos tobillos y la rodilla derecha no tienen puntos durante el evento. Se solapa con `punch_head` de Volkanovski y `punch_body` de Holloway. | Retener pose; conservar los tres IDs por separado. |

Esta tanda añade seis candidatos y cuatro eventos retenidos. Con la corrección de lectura de color en la tanda previa, el estado acumulado queda en **37/162 ventanas: 24 candidatas, 13 retenidas y 0 aprobadas para entrenamiento; quedan 125**. El intercambio doble de `kick_leg` en 4836–4847 conserva ambos actores y sus IDs; solo se mantiene pose candidata para Volkanovski. No se modificaron anotaciones ni máscaras: `training_mask=false`, `training_ready=false`.


### Quinta tanda visual de `kick_leg` — 2026-11-12

Se revisaron las ventanas 117, 121, 131, 139 y 149 en sus mosaicos consecutivos completos y se contrastaron máscaras, identidad por cuadro y solapes del JSON. Las hojas muestran cada cuadro a 480×270; esta revisión no certifica inspección nativa a resolución completa.

| Acción | Hallazgo | Decisión de pose |
| --- | --- | --- |
| `6bc3d428` — Volkanovski, 6274–6286 | Pose del atacante 17/17 y piernas completas en ambos atletas. Se solapa con `punch_head` propio en 6274 y con dos `punch_head` de Holloway en 6276–6286. | Candidato; conservar por separado las tres acciones del intercambio. |
| `c690ab1e` — Volkanovski, 6587–6600 | Ambas identidades verificadas. Atacante 15/17 por cuadro, con caderas, rodillas y tobillos presentes; rival 17/17. | Candidato geométrico. |
| `d5077eeb` — Volkanovski, 7025–7033 | No hay rodillas/tobillos del atacante en el evento; su identidad pasa a `wrong_person` en 7031–7033. Se solapa con `punch_head` propio (7025–7028) y `other_strike` de Holloway (7027–7033). | Retener; conservar los tres IDs y los huecos de identidad/máscara. |
| `4879aa8d` — Volkanovski, 7253–7266 | La patada frontal es visible, pero faltan tobillos durante el impulso y la recuperación; el rival también pierde tobillos y una rodilla. | Retener pose del evento completo. |
| `c1b60604` — Volkanovski, 7831–7842 | El marcador tapa parte de las piernas; faltan ambas rodillas izquierdas y ambos tobillos en todo el evento, además de la rodilla derecha de Volkanovski. Se solapa con su `punch_head` (7831–7834). | Retener; mantener el solape separado. |

La tanda suma dos candidatos y tres eventos retenidos. El acumulado queda en **42/162 ventanas: 26 candidatas, 16 retenidas y 0 aprobadas para entrenamiento; restan 120**. Se preservan expresamente las simultaneidades de 6274–6286 y 7025–7033, y el solape de 7831–7834. No se editaron anotaciones, tracking ni máscaras; `training_mask=false` y `training_ready=false`.


### Sexta tanda visual — intercambios de `punch_head` con mayor riesgo — 2026-11-12

Se inspeccionaron siete ventanas (`punch_head` 3, 33, 34, 46, 78, 97 y 98) priorizadas por identidad inestable, máscaras vacías y solapes. Las secuencias completas de contexto se revisaron en mosaicos RGB de 480×270 y se cruzaron con identidades y máscaras por frame.

| Acción | Hallazgo | Decisión de pose |
| --- | --- | --- |
| `39973b97` — Volkanovski, 254–262 | Ambas identidades quedan `unresolved`; las dos máscaras están vacías 0/17 en los nueve cuadros. Se solapa con `ambiguous` de Holloway (254–257). | Retener. |
| `e75ae942` — Holloway, 2112–2122 | Actor `wrong_person` y máscara vacía durante los 11 cuadros; pose de Volkanovski también excluida. Se solapa con su `punch_head` (2114–2122). | Retener ambas poses; conservar los dos IDs. |
| `5bb98304` — Volkanovski, 2114–2124 | Identidad verificada, pero máscara del atacante 0/17 por exclusión geométrica; Holloway `wrong_person` en el solape. | Retener ambas poses; conservar el par simultáneo. |
| `55938bb4` — Volkanovski, 2756–2765 | Atacante verificado solo en cuatro cuadros; seis cuadros `unresolved` con máscara vacía. Faltan codo/muñecas al rival; se solapa con el `punch_head` de Holloway en 2764–2765. | Retener. |
| `0551c366` — Volkanovski, 4210–4218 | Tres cuadros del actor sin identidad/pose; faltan codo y muñeca en la secuencia. Se superpone con dos `punch_head` y un `ambiguous` de Holloway. | Retener; mantener todas las anotaciones separadas. |
| `ebec29d3` — Holloway, 5162–5175 | Pose/identidad del actor dudosas en el inicio y 5172–5173; el rival pierde pose en parte del intercambio. Se solapa con `punch_head` de Volkanovski (5165–5175). | Retener ambas poses; conservar los dos golpes simultáneos. |
| `a80ac227` — Volkanovski, 5165–5177 | Ocho cuadros sin pose/identidad fiable del atacante; quedan cinco cuadros con geometría utilizable. Solape con el `punch_head` de Holloway (5165–5175). | Retener ambas poses; conservar los dos IDs. |

La tanda suma siete eventos retenidos por identidad, geometría o máscara vacía. El acumulado sube a **49/162 ventanas: 26 candidatas, 23 retenidas y 0 aprobadas para entrenamiento; restan 113**. Los pares simultáneos y los cruces `ambiguous` siguen separados; no se interpola ni se reasigna ninguna pose. JSON directo, tracking y máscaras fuente permanecen intactos; `training_mask=false` y `training_ready=false`.


### Séptima tanda visual — secuencias con cambio de identidad — 2026-11-12

Se revisaron tres `punch_head` (ventanas 126, 141 y 142) de las secuencias consecutivas 6715–6748 y 7299–7339. Los tres eventos se retienen por identidad incorrecta y máscara vacía durante la mayor parte o la totalidad del evento.

| Acción | Hallazgo | Decisión |
| --- | --- | --- |
| `566be341` — Volkanovski, 6727–6736 | Identidad correcta solo en 6727; `wrong_person` y 0/17 en 6728–6736. Se solapa con `punch_head` de Holloway (6729–6736). | Retener las dos poses y conservar el solape. |
| `66b6d79b` — Volkanovski, 7311–7320 | `wrong_person` y máscara vacía desde 7312; Holloway alterna `absent`/`wrong_person` y también pierde pose. Se solapa con un golpe de Holloway en 7311 y otro de Volkanovski en 7320. | Retener; no reasignar identidad. |
| `a85fbc65` — Volkanovski, 7320–7327 | Ambos atletas `wrong_person`; máscaras 0/17 en los ocho cuadros. Se solapa con la acción anterior en 7320. | Retener ambos IDs. |

El acumulado llega a **52/162 ventanas: 26 candidatas, 26 retenidas y 0 aprobadas para entrenamiento; restan 110**. Los tres solapes permanecen como eventos distintos. No se editaron anotaciones ni fuentes geométricas.


### Octava tanda visual — ambos lados de los intercambios simultáneos — 2026-11-12

Se revisaron las ventanas 47, 77, 79 y 80 en mosaicos consecutivos enmascarados y se cruzaron con las decisiones de identidad y las máscaras por cuadro. En los golpes de cabeza faltan codos o muñecas del brazo atacante; en varios cuadros el rival queda sin identidad o sin máscara. La ventana 80 mantiene su etiqueta fuente `ambiguous` y no se convierte en positivo.

| Acción | Hallazgo | Decisión |
| --- | --- | --- |
| `fae68ee5` — Holloway, 2764–2777 | Muñeca izquierda ausente todo el evento; muñeca derecha ausente hasta 2775. Volkanovski queda sin identidad/máscara 2764–2774. Solapa con su `punch_head` en 2764–2765. | Retener pose; conservar ambos golpes separados. |
| `a4a8f5f1` — Volkanovski, 4202–4210 | Codo y muñeca derechos ausentes en los nueve cuadros; también hay huecos de brazo/pierna en Holloway. Solapa con `punch_head` de Holloway (4209–4210) y con otro golpe de Volkanovski en 4210. | Retener pose; mantener los eventos simultáneos. |
| `9dfab3e2` — Holloway, 4209–4215 | Falta el codo izquierdo todo el evento y muñecas en varios cuadros; Volkanovski queda sin pose en 4212 y 4214. Solapa con golpes de Volkanovski y con `ambiguous` de Holloway. | Retener pose; conservar cada ID. |
| `89c503da` — Holloway, 4212–4218 | Se conserva como `ambiguous`; hay pérdidas puntuales de identidad/máscara. Cruza dos `punch_head` simultáneos, que siguen siendo registros independientes. | No recategorizar ni usar como pose positiva. |

La tanda agrega cuatro eventos retenidos. El acumulado queda en **56/162 ventanas: 26 candidatas, 30 retenidas y 0 aprobadas para entrenamiento; restan 106**. Se registraron ambos peleadores en los cruces simultáneos; no se fusionaron acciones y no se corrigieron identidades por inferencia. `training_mask=false` y `training_ready=false`.


### Novena tanda visual — cruce inicial y simultaneidad de puños — 2026-11-12

Se añadieron tres ventanas: el evento `ambiguous` 249–257 y los dos `punch_head` simultáneos 569–583. Los tres quedan retenidos por pérdidas de identidad/máscara o por falta de codos/muñecas. Las dos anotaciones simultáneas de puño permanecen separadas.

| Acción | Hallazgo | Decisión |
| --- | --- | --- |
| `75bb6191` — Holloway, 249–257 | Etiqueta `ambiguous` intacta; identidad/máscara del atacante y rival no resueltas en 254–257; se cruza con `punch_head` de Volkanovski. | Excluir de positivos y pose de entrenamiento. |
| `4800fbdf` — Volkanovski, 569–581 | Codo izquierdo ausente en 570–581 y muñeca izquierda en 572–580; Holloway también pierde codo/muñeca derechos. Solape con su `punch_head` (573–581). | Retener ambos registros y sus poses. |
| `b671d023` — Holloway, 573–583 | Codo/muñeca derechos ausentes en el actor y huecos del codo/muñeca izquierdos del rival. | Retener ambos registros y sus poses. |

El acumulado llega a **59/162 ventanas: 26 candidatas, 33 retenidas y 0 aprobadas para entrenamiento; restan 103**. `training_mask=false` y `training_ready=false`.


### Décima tanda visual — pérdida inicial de tracking en el evento 4 — 2026-11-12

Se revisó la secuencia consecutiva de la ventana 4 (`punch_head`, Volkanovski, 263–269). Ambos peleadores quedan sin identidad y máscara en los primeros cinco cuadros (263–267); vuelven a verificarse en 268–269 con 14/17 y 13/17 puntos. Como la falta cubre la mayor parte de la acción, se retiene toda la pose y no se interpola. No hay solape con otro evento anotado en esa ventana.

El total queda en **60/162 ventanas: 26 candidatas, 34 retenidas y 0 aprobadas para entrenamiento; restan 102**. `training_mask=false` y `training_ready=false`; el JSON de acción, tracking y geometría permanecen sin cambios.


### Undécima tanda visual — secuencia 448–780 — 2026-11-13

Se revisaron las ventanas 7, 10, 12, 13 y 14 con hojas consecutivas y estados por cuadro. Dos poses quedan retenidas por evento ambiguo o falta continua de muñecas; tres se conservan como candidatas geométricas del atacante, manteniendo las deficiencias parciales del rival o del inicio del evento. Ninguna queda aprobada para entrenamiento.

| Acción | Hallazgo | Decisión |
| --- | --- | --- |
| `a3fc7b6b` — Volkanovski, 448–458 | `ambiguous`; máscara de Volkanovski 0/17 y estado `unresolved` en 457–458; faltan puntos inferiores de Holloway. | Retener; no convertir a positivo. |
| `a8c72467` — Volkanovski, 589–601 | Atacante verificado 17/17; faltan codo/muñeca derechos de Holloway en los 13 cuadros. | Candidato geométrico del atacante. |
| `03a02a67` — Volkanovski, 729–737 | Faltan ambas muñecas: la derecha durante todo el evento y la izquierda en siete cuadros. | Retener pose por huecos críticos. |
| `ee2729d4` — Holloway, 750–760 | Atacante verificado 17/17; faltan codo/muñeca derechos de Volkanovski durante el evento. | Candidato geométrico del atacante. |
| `2026b6e7` — Volkanovski, 768–780 | Falta el codo derecho en 768–769 y la muñeca derecha en 768; luego se mantienen 17/17 puntos. | Candidato con hueco inicial documentado. |

Avance acumulado: **65/162 ventanas: 29 candidatas, 36 retenidas y 0 aprobadas; quedan 97**. `training_mask=false`, `training_ready=false`.


### Duodécima tanda visual — secuencia 1044–1292 — 2026-11-13

Se revisaron cinco ventanas consecutivas por tiempo (16–20). La ventana 16 sigue ambigua; 17–19 se retienen por ausencia extensa de codos/muñecas y oclusión de puntos críticos. La ventana 20 conserva la pose del atacante, con ambos tobillos parcialmente ausentes, mientras la máscara del rival queda vacía durante todo el evento. Ningún evento de esta tanda queda aprobado para entrenamiento.

| Acción | Hallazgo | Decisión |
| --- | --- | --- |
| `5ec3c55f` — Volkanovski, 1044–1053 | `ambiguous`; faltan la rodilla izquierda y ambos tobillos de Holloway. | Mantener ambigua, sin pose positiva. |
| `2b59b17c` — Volkanovski, 1063–1076 | Codo/muñeca derechos del actor ausentes en toda la ventana; huecos adicionales de Holloway. | Retener pose. |
| `570b0e8b` — Volkanovski, 1084–1095 | Codo/muñeca derechos de Volkanovski y codo/muñeca izquierdos de Holloway ausentes todo el evento. | Retener pose. |
| `7269e04d` — Volkanovski, 1211–1225 | Huecos de brazo y tobillo en el actor; rival pierde brazo y ambos tobillos durante la mayor parte del evento. | Retener pose. |
| `cf251409` — Volkanovski, 1281–1292 | Atacante 15–16/17 con tronco y brazos conservados; máscara de Holloway 0/17 en los 12 cuadros. | Candidato geométrico solo para el atacante. |

Acumulado: **70/162 ventanas, 30 candidatas, 40 retenidas, 0 aprobadas; restan 92**. `training_mask=false` y `training_ready=false`.


### Decimotercera tanda visual — secuencia 1375–1881 — 2026-11-13

Se revisaron ocho ventanas incluyendo el par de acciones de Holloway en 1375–1381. Los dos `ambiguous` permanecen fuera de positivos; las seis ventanas `punch_head` se retienen por huecos de brazo o pose incompleta. Se conserva separado el solape del `punch_head` y el `kick_leg` simultáneo de Holloway.

| Acción | Hallazgo | Decisión |
| --- | --- | --- |
| `af8f2f3b` — Holloway, 1375–1381 | Codo y muñeca izquierdos ausentes; se solapa con su `kick_leg` 1379–1381. | Retener pose y conservar las dos acciones. |
| `7d021feb` — Holloway, 1488–1497 | Codo y muñeca derechos ausentes en todo el evento. | Retener pose. |
| `483af791` — Volkanovski, 1547–1557 | Codo y muñeca izquierdos del actor ausentes en todos los cuadros. | Retener pose. |
| `1afd3e7f` — Holloway, 1575–1584 | `ambiguous`; huecos de puntos de Volkanovski. | Mantener ambigua, sin positivo. |
| `7669650a` — Volkanovski, 1660–1668 | `ambiguous`; faltan codo y muñeca derechos del actor. | Mantener ambigua, sin positivo. |
| `4a741f0c` — Volkanovski, 1703–1715 | Falta codo/muñeca derechos del actor y codo izquierdo del rival. | Retener pose. |
| `ff083a14` — Volkanovski, 1725–1738 | Falta codo/muñeca derechos del actor durante el evento. | Retener pose. |
| `4e789e60` — Holloway, 1872–1881 | Máscara del actor baja a 7/17 en 1876; el rival queda 0/17 y sin identidad 1872–1876. | Retener pose de ambos. |

Acumulado: **78/162 ventanas: 30 candidatas, 48 retenidas y 0 aprobadas; quedan 84**. `training_mask=false` y `training_ready=false`.


### Decimocuarta tanda visual — secuencia 2098–2662 — 2026-11-13

Se revisaron ocho ventanas, incluidas las dos acciones opuestas simultáneas de 2567–2572. Las ventanas 32 y 26? No: de esta tanda, la 32 es `ambiguous` y se retiene; seis `punch_head` se retienen por huecos de codo/muñeca o tracking; la ventana 39 queda como candidata de pose del atacante con pose del oponente incompleta. Se conservaron también los solapes del puño/patada de Holloway en 2563–2564 y de Volkanovski en 2659–2662 como etiquetas distintas.

| Acción | Hallazgo | Decisión |
| --- | --- | --- |
| `959d4de7` — Volkanovski, 2098–2108 | `ambiguous`; identidades cambian de estado y ambas máscaras se vacían en parte del evento. | Mantener ambigua, sin pose positiva. |
| `cdcc2271` — Volkanovski, 2177–2191 | Máscara cae a 9/17 en 2178; codo/muñeca derechos incompletos durante el evento. | Retener pose. |
| `934317b9` — Holloway, 2216–2225 | Codo y muñeca izquierdos ausentes todos los cuadros. | Retener pose. |
| `d6ddebe7` — Volkanovski, 2463–2476 | Codo/muñeca izquierdos ausentes; huecos inferiores adicionales en ambos atletas. | Retener pose. |
| `b3efea2e` — Holloway, 2491–2504 | Atacante conserva cabeza, torso y brazos; rival sin máscara/identidad en 2503–2504. | Candidato geométrico del atacante. |
| `fe66bdca` — Holloway, 2563–2572 | Huecos de codo/muñeca al final; solapa con su `kick_body` y el `punch_head` de Volkanovski. | Retener; guardar los tres registros separados. |
| `c9bf4629` — Volkanovski, 2567–2576 | Codo/muñeca derechos ausentes; simultáneo al golpe de Holloway. | Retener ambos registros como acciones separadas. |
| `a62171a7` — Volkanovski, 2654–2662 | Codo/muñeca derechos ausentes; solapa con su `kick_leg`. | Retener pose y conservar las dos etiquetas. |

Avance acumulado: **86/162 ventanas, 31 candidatas, 55 retenidas, 0 aprobadas; quedan 76**. `training_mask=false`, `training_ready=false`.


### Decimoquinta tanda visual — secuencia 2862–3341 — 2026-11-13

Se revisaron diez secuencias consecutivas, con atención al brazo que ejecuta cada puño y a las articulaciones ocultas del lado contrario. Ocho quedan como candidatas de geometría del atacante, sin aprobación de entrenamiento; dos se retienen por un codo del brazo de golpeo ausente o por etiqueta `ambiguous`. Se preservan los solapes de puño/patada de peleadores opuestos en 2966–2967, la combinación de puños de Holloway en 3237–3245 y el puño/patada de Holloway en 3325–3328. Los huecos del rival en 3244 y las articulaciones faltantes no se interpolan.

| Ventana | Acción y hallazgo visual | Decisión |
| --- | --- | --- |
| 48 · 2862–2874 | Volkanovski conserva el brazo derecho del `punch_body`; faltan codo y muñeca izquierdos en buena parte del evento. Holloway conserva 17/17. | Candidata del atacante con huecos del brazo contrario documentados. |
| 49 · 2923–2931 | Holloway conserva 17/17; faltan codo y muñeca derechos de Volkanovski durante el evento. | Candidata solo para el atacante. |
| 50 · 2959–2967 | Falta el codo izquierdo de golpeo de Holloway en todo el puño; coincide con el `kick_leg` de Volkanovski en 2966–2967. | Retener; mantener la simultaneidad como dos IDs. |
| 52 · 3083–3094 | El brazo izquierdo de golpeo de Holloway está conservado; falta la muñeca derecha. | Candidata del atacante con hueco del brazo contrario. |
| 53 · 3130–3142 | El brazo izquierdo de golpeo de Holloway está conservado; faltan puntos del brazo derecho. | Candidata del atacante con huecos documentados. |
| 55 · 3229–3238 | Brazo izquierdo de golpeo de Holloway conservado; faltan codo y muñeca derechos. Solapa con su `punch_body` en 3237–3238. | Candidata del atacante; mantener ambos registros. |
| 56 · 3237–3245 | Brazo izquierdo de golpeo conservado; faltan articulaciones del brazo derecho y ambos tobillos en 3240. Volkanovski está `unresolved`/enmascarado en 3244. | Candidata solo para el atacante; conservar los huecos. |
| 57 · 3244–3255 | Brazo izquierdo de golpeo conservado; faltan codo y muñeca derechos. Volkanovski no tiene pose utilizable en 3244. Solapa con `punch_body` y con `ambiguous` de Volkanovski. | Candidata solo para el atacante; conservar los tres registros. |
| 58 · 3246–3257 | La acción fuente sigue `ambiguous`; no se asigna una técnica ni un positivo nuevo. Solapa con el `punch_head` de Holloway. | Retener como ambigua. |
| 59 · 3320–3328 | Brazo izquierdo de golpeo de Holloway conservado; faltan codo y muñeca derechos. Solapa con su `kick_body` en 3325–3328; a Volkanovski le falta el codo izquierdo. | Candidata del atacante; conservar ambas etiquetas. |

Acumulado: **96/162 ventanas, 39 candidatas, 57 retenidas, 0 aprobadas; quedan 66**. `training_mask=false` y `training_ready=false`.


### Decimosexta tanda visual — secuencia 3435–4186 — 2026-11-13

Se revisaron diez eventos en secuencia, con láminas que incluyen todos los cuadros de cada ventana. Seis quedan como candidatas de geometría del atacante (con huecos y límites descritos abajo) y cuatro se retienen por ambigüedad o falta de articulaciones del brazo que golpea. Se mantienen explícitos los solapes simultáneos: `punch_head` de Holloway con `kick_leg` de Volkanovski en 3443–3448; `punch_head`/`kick_leg` de Holloway en 3683–3685; el `punch_head` de Holloway con la patada de Volkanovski en 3827–3836; y los puños opuestos que coinciden en el cuadro 4001. No se interpolan cuadros marcados `wrong_person` o `unresolved`.

| Ventana | Hallazgo | Decisión |
| --- | --- | --- |
| 61 · 3435–3448 | Holloway conserva el brazo de golpeo hasta 3447; en 3448 se pierden codo/muñeca izquierdos y puntos inferiores. Se solapa con el `kick_leg` de Volkanovski 3443–3448. | Candidata con un único cuadro terminal incompleto; simultaneidad preservada. |
| 63 · 3587–3599 | `ambiguous`; Volkanovski queda `unresolved`/0 de 17 y Holloway pierde ambas muñecas. | Retener, sin nuevo positivo. |
| 65 · 3677–3685 | Se conserva el puño de Holloway antes del final; pierde la muñeca derecha en 3684–3685 y Volkanovski está `wrong_person` en 3684. Se solapa con el `kick_leg` propio 3683–3685. | Candidata del atacante con huecos explícitos; mantener las dos acciones. |
| 67 · 3716–3726 | Brazo de golpeo de Holloway conservado; tobillos ausentes. Volkanovski está `wrong_person` y sin pose en 3724–3726. | Candidata solo para el atacante. |
| 68 · 3728–3738 | `ambiguous`; identidad de Volkanovski cambia entre `wrong_person`, `unresolved` y `verified`, con máscara vacía en la mayoría de cuadros. Solapa con `kick_body` de Holloway. | Retener como ambigua; mantener el kick separado. |
| 70 · 3814–3824 | El brazo derecho de golpeo de Volkanovski se conserva; faltan puntos del brazo izquierdo y de piernas. Solapa con su `kick_leg` en 3823–3824. | Candidata con huecos, sin aprobar; conservar ambas etiquetas. |
| 72 · 3827–3836 | Brazos de Holloway disponibles; pérdida de rodilla/tobillo derechos al final. Volkanovski tiene huecos de brazo y tobillo izquierdo. Coincide con su `kick_leg` durante todo el evento. | Candidata del atacante; registrar la acción opuesta simultánea. |
| 73 · 3992–4001 | Falta el codo derecho de Volkanovski todo el evento y parte de la muñeca; coincide con el `punch_head` de Holloway en 4001. | Retener por brazo de golpeo incompleto; conservar ambos IDs. |
| 74 · 4001–4009 | Huecos de codo/muñeca de Holloway durante la primera parte, incluso el codo izquierdo hasta 4005; coincide con el puño de Volkanovski en 4001. | Retener por falta de geometría continua del brazo de golpeo. |
| 76 · 4179–4186 | Brazo derecho de golpeo de Holloway disponible; faltan codo/muñeca izquierdos de Holloway y derechos de Volkanovski. | Candidata solo para el atacante, con huecos documentados. |

Acumulado: **106/162 ventanas, 45 candidatas, 61 retenidas, 0 aprobadas; quedan 56**. `training_mask=false` y `training_ready=false`.


### Decimoséptima tanda visual — secuencia 4225–5440 — 2026-11-13

Se revisaron diez eventos completos. Ocho quedan como candidatas geométricas del atacante y dos se retienen porque siguen `ambiguous` y hay huecos de identidad/pose. Se conserva el intercambio simultáneo de puños de Volkanovski y Holloway en 5057–5060 y el solape propio de puño/patada de Volkanovski en 5125; no se fusionaron etiquetas. La oclusión del árbitro en 4225–4232 y los estados `wrong_person`/`unresolved` permanecen representados con máscaras vacías.

| Ventana | Hallazgo | Decisión |
| --- | --- | --- |
| 81 · 4225–4232 | Puño de Volkanovski; el brazo izquierdo de golpeo está disponible salvo en 4226, cuando el actor cae a 9/17 por oclusión; el brazo derecho y puntos inferiores tienen huecos extensos. | Candidata solo con los cuadros visibles; huecos intactos. |
| 82 · 4318–4328 | `ambiguous`; ambos peleadores pierden pose en cuadros diferentes y la ventana incluye `unresolved`. | Retener como ambigua. |
| 85 · 4514–4524 | Puño de Holloway visible con brazo izquierdo de golpeo conservado; codo/muñeca derechos y varias articulaciones inferiores ausentes. | Candidata del atacante con puntos faltantes documentados. |
| 90 · 4919–4927 | `ambiguous`; falta el brazo izquierdo de Holloway y Volkanovski cambia a `wrong_person`/`unresolved`, con pose anulada. | Retener, sin positivo. |
| 91 · 5039–5046 | Brazo derecho de golpeo de Volkanovski disponible; falta el izquierdo. Holloway pierde codo/muñeca derechos. | Candidata solo para el atacante. |
| 92 · 5053–5060 | Brazo derecho de Volkanovski disponible tras un hueco inicial izquierdo; Holloway pierde el brazo derecho. Coincide con el `punch_head` de Holloway. | Candidata; preservar el puño simultáneo. |
| 93 · 5057–5066 | Brazo izquierdo de golpeo de Holloway disponible; codo/muñeca derechos ausentes. Se solapa con el puño de Volkanovski 5057–5060. | Candidata; preservar ambos IDs. |
| 94 · 5117–5125 | Brazo derecho de golpeo de Volkanovski disponible; falta el brazo izquierdo. Coincide con su `kick_leg` en 5125. | Candidata; mantener puño y patada separados. |
| 96 · 5148–5155 | Brazo derecho de golpeo de Volkanovski disponible; falta el izquierdo; Holloway conserva 17/17. | Candidata del atacante. |
| 99 · 5418–5428 | Volkanovski conserva 17/17; Holloway pierde codo y muñeca izquierdos durante el evento. | Candidata solo para el atacante. |

Acumulado: **116/162 ventanas, 53 candidatas, 63 retenidas, 0 aprobadas; quedan 46**. `training_mask=false` y `training_ready=false`.


### Decimoctava tanda visual — secuencia 5431–5712 — 2026-11-13

Se revisaron las seis ventanas restantes de la tanda acordada, con todos los cuadros de cada evento. Cuatro quedan como candidatas de geometría del atacante y dos se retienen por codo de golpeo ausente o por `ambiguous` con tracking inválido. Se conservan por separado los solapes de los puños de Volkanovski 101/102 (5543), el puño/patada propio de 102/103 (5548–5549) y el puño de Holloway con la patada de Volkanovski 104/103 (5553–5556). No se cambió ninguna etiqueta ni se rellenó articulación.

| Ventana | Hallazgo | Decisión |
| --- | --- | --- |
| 100 · 5431–5444 | Brazo derecho de golpeo de Holloway disponible salvo hueco de codo/muñeca en 5437; codo y muñeca izquierdos ausentes. | Candidata con un cuadro crítico vacío y sin interpolar. |
| 101 · 5538–5543 | Puño de Volkanovski; codo derecho ausente durante todo el evento y muñeca derecha casi toda la ventana. Se solapa un cuadro con el puño 102. | Retener por brazo de golpeo incompleto. |
| 102 · 5543–5549 | Brazo izquierdo de golpeo de Volkanovski conservado; codo derecho ausente y huecos inferiores bilaterales. Se solapa con 101 y con su `kick_leg` 103. | Candidata del atacante; conservar cada acción por separado. |
| 104 · 5553–5565 | `Punch_body` de Holloway con brazo derecho de golpeo conservado; huecos del brazo izquierdo y piernas. Volkanovski queda `unresolved` en 5561. Se solapa con su `kick_leg` 103. | Candidata; guardar el ataque opuesto simultáneo y el cuadro sin pose. |
| 105 · 5664–5675 | `Ambiguous`; Volkanovski es `wrong_person` desde 5666 y Holloway tiene máscara 0/17 durante el evento. | Retener, sin pose positiva. |
| 106 · 5700–5712 | Brazo izquierdo de golpeo de Volkanovski conservado; falta codo/muñeca derechos. Holloway pierde el codo izquierdo en 5707–5712. | Candidata solo para el atacante. |

La auditoría visual se completó: **162/162 ventanas revisadas, 82 candidatas geométricas, 80 retenidas, 0 aprobadas para entrenamiento; quedan 0 sin revisar**. `training_mask=false` y `training_ready=false`.


## Tanda final: 40 ventanas pendientes

Se revisaron todos los cuadros consecutivos dentro de los intervalos de evento de las 40 ventanas restantes. Las hojas visuales están en `review_contact_sheets_20261113_batch5/`; el JSON contiene conteo de pose por cuadro, estados de identidad, articulaciones ausentes y solapes. Las candidatas son únicamente para revisión geométrica posterior: ninguna se aprobó para entrenamiento.

| Ventana fuente | ID | Clase | Peleador | Cuadros | Resultado visual | Solapes conservados |
| ---: | --- | --- | --- | ---: | --- | --- |
| 107 | `59703ca5` | `punch_head` | Alexander Volkanovski | 5714–5722 | candidata geométrica: La secuencia confirma el `punch_head` de Volkanovski. El brazo que se extiende hacia Holloway se conserva durante los nueve cuadros; faltan codo y muñeca del brazo contrario en toda la ventana. Ambas identidades están verificadas; no interpolé puntos. | — |
| 108 | `ab549250` | `punch_head` | Alexander Volkanovski | 5760–5772 | retenida: El puño se distingue al comienzo, pero Volkanovski queda `unresolved` y con máscara 0/17 en 5766–5767; además faltan codo y muñeca derechos en toda la ventana. La pérdida cae dentro del intercambio y no permite una trayectoria continua confiable del atacante. | — |
| 109 | `faf95ea9` | `ambiguous` | Max Holloway | 5783–5791 | retenida: La fuente mantiene la etiqueta `ambiguous`. Aunque la secuencia permite seguir a ambos peleadores, no identifica con seguridad una técnica para supervisar la pose; se conserva sin convertirla en positivo. | — |
| 110 | `d1ae3130` | `ambiguous` | Max Holloway | 5965–5974 | retenida: La acción permanece `ambiguous`; la identidad de Volkanovski es `wrong_person` durante el evento y Holloway presenta huecos de muñeca. No hay una etiqueta geométrica confiable para aprobar. | — |
| 111 | `22375620` | `punch_head` | Max Holloway | 6060–6069 | retenida: El intercambio queda parcialmente tapado por el árbitro. Holloway está identificado, pero falta su muñeca derecha durante todo el evento y la izquierda en 6063–6066, justo en la fase de contacto; retengo la supervisión del brazo del golpe. | — |
| 112 | `7830eaf8` | `punch_head` | Max Holloway | 6152–6161 | retenida: Se solapa con el puño de Volkanovski 113 en 6158–6161 y mantengo ambos registros. En el puño de Holloway faltan codo y muñeca derechos durante toda la ventana; la muñeca izquierda también falta en 6158–6161, así que no queda una trayectoria completa del brazo de golpeo para supervisar. | punch_head 6158–6161 |
| 113 | `a467f951` | `punch_head` | Alexander Volkanovski | 6158–6170 | candidata geométrica: El `punch_head` de Volkanovski es visible y conserva los 17 puntos del atacante en los trece cuadros; ambas identidades siguen verificadas. Se solapa con el puño simultáneo de Holloway 112 en 6158–6161; los registros permanecen separados. | punch_head 6158–6161 |
| 114 | `bec56bd9` | `punch_head` | Max Holloway | 6183–6199 | candidata geométrica: La secuencia muestra el puño de Holloway y el brazo extendido hacia la cabeza permanece visible. La muñeca derecha falta durante la ventana y hay dos huecos aislados del brazo contrario; los marco expresamente, sin completar articulaciones. | — |
| 115 | `b80e1f4e` | `punch_head` | Max Holloway | 6236–6245 | candidata geométrica: El `punch_head` de Holloway se observa con el brazo que llega al rival conservado. Faltan codo y muñeca derechos durante el evento, junto con articulaciones inferiores; las identidades permanecen verificadas. | — |
| 116 | `2c803b9a` | `punch_head` | Alexander Volkanovski | 6267–6274 | candidata geométrica: Volkanovski conserva 17/17 puntos y la secuencia muestra el puño. En el último cuadro se solapa con su `kick_leg` 117; conservo ambos registros por separado y marco el solape de un cuadro. | kick_leg 6274–6274 |
| 118 | `35b0a886` | `punch_head` | Max Holloway | 6276–6283 | candidata geométrica: El puño de Holloway se ve con el brazo extendido hacia Volkanovski; faltan codo y muñeca derechos al inicio, mientras el brazo que golpea permanece disponible. Se solapa con la patada de pierna de Volkanovski 117 en 6276–6283; ambas acciones quedan separadas. | kick_leg 6276–6283 |
| 119 | `3eab56e3` | `punch_head` | Max Holloway | 6284–6292 | candidata geométrica: El `punch_head` de Holloway y su brazo extendido son visibles. Falta la muñeca derecha durante toda la ventana; el solape con el `kick_leg` de Volkanovski 117 en 6284–6286 se conserva como una segunda acción. | kick_leg 6284–6286 |
| 120 | `cb0c53fb` | `punch_head` | Max Holloway | 6293–6302 | candidata geométrica: El puño de Holloway es visible; la máscara del atacante cae a 12/17 en 6298 por huecos inferiores y faltan codo/muñeca del brazo contrario. La geometría del brazo que llega al rival se conserva en la secuencia. | — |
| 123 | `c07ec016` | `punch_head` | Alexander Volkanovski | 6668–6686 | retenida: El puño de Volkanovski se distingue, pero falta el codo izquierdo durante los primeros ocho cuadros del evento, incluidos los cuadros iniciales del golpe. Como la articulación crítica del brazo que inicia la trayectoria no queda asegurada en ese tramo, retengo la pose sin interpolar. | — |
| 124 | `b1a5b47d` | `punch_body` | Alexander Volkanovski | 6703–6712 | candidata geométrica: La hoja anterior rotuló f6703 pero mostró filas de f6700 (13402/13401), creando una falsa asignación al árbitro. El overlay alineado confirma f6703 con filas 13408/13407 sobre ambas peleadoras y 17/17 puntos del atacante; Holloway tiene huecos de codo/muñeca derechos. No aprobada para entrenamiento. | — |
| 125 | `cd55ecb5` | `punch_head` | Alexander Volkanovski | 6716–6726 | retenida: La identidad de Volkanovski alterna a `wrong_person` en 6716–6717 y 6725, con máscara 0/17 en esos cuadros. El resto del puño es visible, pero los saltos de tracking atraviesan el evento; se retiene sin rellenarlos. | — |
| 127 | `905a5f39` | `punch_head` | Max Holloway | 6729–6744 | candidata geométrica: El puño de Holloway se ve y su máscara conserva 15/17 puntos durante los dieciséis cuadros. El tracking de Volkanovski queda `wrong_person`, por lo que la candidata se limita a la geometría del atacante; se solapa con el puño de Volkanovski 126 en 6729–6736 y mantengo ambos. | punch_head 6729–6736 |
| 128 | `284723e2` | `punch_head` | Alexander Volkanovski | 6811–6818 | retenida: Volkanovski queda `wrong_person` en cinco de los ocho cuadros y su máscara está vacía; solo tres cuadros tienen pose verificada. El cambio de identidad coincide con el evento, así que retengo la ventana. | — |
| 129 | `9b1c9f3d` | `punch_head` | Alexander Volkanovski | 6819–6828 | retenida: Volkanovski aparece `wrong_person` en ocho de los diez cuadros y su pose queda prácticamente vacía; solo dos cuadros conservan asignación verificada. No hay continuidad geométrica suficiente para el puño. | — |
| 130 | `1af424c9` | `punch_head` | Alexander Volkanovski | 7021–7028 | candidata geométrica: La secuencia muestra el puño de Volkanovski con el brazo extendido hacia Holloway conservado; faltan codo y muñeca derechos y hay huecos inferiores. Se solapa con su `kick_leg` 131 en 7025–7028 y con `other_strike` de Holloway 132 en 7027–7028; mantengo cada etiqueta por separado. | kick_leg 7025–7028; other_strike 7027–7028 |
| 132 | `d22108a9` | `other_strike` | Max Holloway | 7027–7043 | retenida: La acción `other_strike` se degrada durante la ventana: la pose del actor cae hasta 0/17 y nueve puntos en varios cuadros, hay un estado `unresolved` y el rival pasa a `wrong_person`. Retengo el intervalo por tracking y máscara insuficientes. | punch_head 7027–7028; kick_leg 7027–7033; punch_head 7042–7043 |
| 133 | `db12406d` | `punch_head` | Max Holloway | 7042–7050 | retenida: El puño de Holloway coincide con `other_strike` 132 en 7042–7043 y con el puño de Volkanovski 134 en 7044–7050. La pose de Holloway queda 0/17 en dos cuadros y falta su muñeca izquierda durante todo el evento; retengo este registro, conservando los solapes. | other_strike 7042–7043; punch_head 7044–7050 |
| 134 | `0168cdd1` | `punch_head` | Alexander Volkanovski | 7044–7054 | candidata geométrica: La secuencia muestra el puño simultáneo de Volkanovski en 7044–7050 frente al de Holloway 133. El brazo que llega al rival queda visible; faltan codo y muñeca derechos del brazo contrario. Conservo el solape y separo las dos acciones. | punch_head 7044–7050 |
| 135 | `5b5001df` | `punch_head` | Max Holloway | 7110–7123 | candidata geométrica: El `punch_head` de Holloway se observa en toda la ventana; el brazo extendido hacia el rival se conserva, mientras falta la muñeca derecha y hay huecos inferiores. No aparece un cambio de identidad del atacante. | — |
| 136 | `17650340` | `punch_head` | Max Holloway | 7125–7137 | candidata geométrica: La secuencia confirma el puño de Holloway; el brazo que se extiende hacia Volkanovski está disponible y los huecos de codo/muñeca se concentran en el brazo contrario. El tobillo y la rodilla derechos faltan en la recuperación; no los interpolé. | — |
| 137 | `70403616` | `punch_head` | Alexander Volkanovski | 7138–7146 | candidata geométrica: El golpe de Volkanovski es visible; el atacante pierde el pose completo solo en 7142 y varios tobillos, pero el brazo de golpeo se conserva en los demás cuadros. Se solapa con el puño de Holloway 138 en 7144–7146; ambos quedan separados. | punch_head 7144–7146 |
| 138 | `484e9849` | `punch_head` | Max Holloway | 7144–7155 | candidata geométrica: El puño simultáneo de Holloway en 7144–7146 se ve con el brazo extendido hacia Volkanovski conservado. Faltan codo y muñeca derechos del brazo contrario y algunos tobillos; se mantiene separado del puño de Volkanovski 137. | punch_head 7144–7146 |
| 140 | `7312e0cb` | `punch_head` | Max Holloway | 7301–7311 | retenida: La ventana tiene dos cuadros consecutivos con Volkanovski `wrong_person` y máscara 0/17 (7303–7304); además el codo y la muñeca derechos faltan en casi todo el evento. Se retiene por la interrupción de tracking dentro de la acción. Se conserva el solape de un cuadro con el puño 141. | punch_head 7311–7311 |
| 143 | `a4ede6a2` | `punch_head` | Max Holloway | 7411–7422 | candidata geométrica: El puño de Holloway es visible y el brazo que llega a la cabeza permanece disponible. Faltan codo y muñeca derechos del brazo contrario durante la ventana; ambas identidades se mantienen verificadas. | — |
| 148 | `9936f550` | `punch_head` | Alexander Volkanovski | 7825–7834 | candidata geométrica: Volkanovski conserva la geometría de brazos durante el `punch_head`; los huecos están en rodilla/tobillos. En 7831–7834 se solapa con su `kick_leg` 149; se conservan ambos registros sin fusionarlos. | kick_leg 7831–7834 |
| 150 | `4dc6ef74` | `punch_head` | Max Holloway | 7874–7884 | retenida: El puño de Holloway ocurre con huecos de codo y muñeca izquierdos en todos los cuadros y pérdidas adicionales del brazo derecho; no puedo sostener la geometría del brazo de golpeo a través del evento. El intervalo queda retenido. | — |
| 151 | `8dd8efd5` | `punch_head` | Alexander Volkanovski | 7901–7908 | candidata geométrica: El `punch_head` de Volkanovski se ve; la extensión del brazo de golpeo está disponible y faltan codo/muñeca derechos del brazo contrario. Se solapa en 7904–7908 con la patada al cuerpo de Holloway 152; conservo el par simultáneo. | kick_body 7904–7908 |
| 153 | `e6509889` | `punch_head` | Alexander Volkanovski | 8076–8083 | candidata geométrica: Volkanovski ejecuta un puño visible; el brazo que se extiende hacia Holloway se conserva después del inicio, con huecos del brazo contrario durante los primeros cuadros. Se solapa con el `punch_head` de Holloway 154 en 8077–8083; registro ambos por separado. | punch_head 8077–8083 |
| 154 | `5c3cd6ca` | `punch_head` | Max Holloway | 8077–8088 | candidata geométrica: El puño simultáneo de Holloway en 8077–8083 mantiene visible el brazo que se extiende; codo y muñeca derechos faltan en el brazo contrario y hay huecos inferiores. Se conserva como registro separado del puño de Volkanovski 153. | punch_head 8077–8083 |
| 155 | `b4ea9378` | `ambiguous` | Max Holloway | 8260–8277 | retenida: La etiqueta fuente es `ambiguous`; además hay dos cuadros con identidad de Holloway ausente y pérdidas de pose inferior durante el clinch. No asigno una técnica positiva. | — |
| 157 | `84a3ff2a` | `punch_head` | Max Holloway | 8404–8415 | candidata geométrica: La secuencia confirma el `punch_head` de Holloway con 17/17 puntos del atacante en todos los cuadros y ambas identidades verificadas. Candidata geométrica completa para revisión posterior; aún no aprobada para entrenamiento. | — |
| 159 | `1161190b` | `punch_head` | Max Holloway | 8466–8477 | candidata geométrica: El puño de Holloway es visible y el brazo que se extiende al rival permanece disponible; faltan codo/muñeca izquierdos al inicio y el resto de los huecos es parcial. Se solapa con el puño de Volkanovski 160 en 8473–8477; mantengo ambos. | punch_head 8473–8477 |
| 160 | `19d1a491` | `punch_head` | Alexander Volkanovski | 8473–8481 | candidata geométrica: El `punch_head` de Volkanovski se observa; el brazo que llega a Holloway está conservado, mientras faltan codo y muñeca derechos del brazo contrario. Se solapa con los puños de Holloway 159 (8473–8477) y 161 (8481); no los fusiono. | punch_head 8473–8477; punch_head 8481–8481 |
| 161 | `df1e4a6e` | `punch_head` | Max Holloway | 8481–8491 | candidata geométrica: El puño de Holloway se ve en el intercambio; la extensión del brazo de golpeo permanece disponible mientras faltan codo/muñeca izquierdos en los cinco cuadros finales. Se solapa con Volkanovski 160 en 8481 y 162 en 8491; se registran los tres por separado. | punch_head 8481–8481; punch_head 8491–8491 |
| 162 | `f6a2165a` | `punch_head` | Alexander Volkanovski | 8491–8501 | retenida: El puño de Volkanovski ocurre en una fase de clinch/oclusiones: ambas muñecas carecen de cobertura útil, la identidad pasa a `wrong_person` en 8493 y el actor cae a 0/17 en ese cuadro. Se retiene la pose del evento; se conserva su solape de un cuadro con el puño 161. | punch_head 8491–8491 |

Pares y combinaciones simultáneas se mantienen como acciones distintas, incluidos los solapes de puños/patadas y los intercambios entre peleadores. Los cuadros con pose asignada al árbitro, identidad `wrong_person`/`unresolved` o articulaciones críticas ausentes permanecen retenidos o explícitamente señalados; no se interpolaron puntos ni se modificaron las máscaras fuente.

**Estado final:** 162/162 ventanas revisadas; 82 candidatas geométricas, 80 retenidas, 0 aprobadas para entrenamiento. `training_mask=false`; el round sigue sin autorización de entrenamiento.
