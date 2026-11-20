# Reporte de anotación visual directa — Alexander Volkanovski vs Max Holloway II (UFC 251), Round 3

## Resumen de control y cobertura

- **Video fuente:** `data/splits/fights_remaining_mixed/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round3.mp4` (`sha256: 437f9e679d665209260a80963745fd3aa7feeeccdf89383667feabacf84d02dc`)
- **Anotación canónica:** `data/annotations/action_strikes_direct_v1/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round3.json` (`sha256: 1b826726a824c14f0b35f542c159694e3f11334b5697988646e2051db49ab56b`)
- **Manifiesto compacto RGB:** `output/annotation_audits/volkanovski_holloway_ii/round3_all_frames/manifest.json` (`sha256: 6000ef757b398e64f5adf2fd8041692cd9b5a2d51073186d8368b9468d902c85`)
- **PDF clasificado:** entregado previamente (44 páginas) y eliminado en la limpieza del 19-11-2026; el video y las anotaciones permiten reconstruirlo.
- **Revisión canónica:** **380**
- **Cobertura RGB:** **7 703 / 7 703 cuadros** (`0–7702`, `29.97002997002997 fps`) en **482 / 482 hojas de contacto RGB**, sin huecos (`0` cuadros sin revisar).
- **Intervalos de revisión (`reviewed_ranges`):** **589 intervalos disjuntos** (**512** `reviewed` y **77** `ambiguous`).
- **Acciones positivas registradas:** **145** (`73` de Alexander Volkanovski y `72` de Max Holloway).
- **Acciones simultáneas preservadas:** **21 pares solapados** entre peleadores opuestos (`start_a <= end_b` y `start_b <= end_a`), que involucran **40 acciones positivas distintas**.
- **Notas de tracking/oclusión (`tracking_notes`):** **97** registros documentando cruces, oclusiones por la reja o el árbitro, entradas en clinch y cortes parciales de encuadre.

## Conteo por clase

| Clase | Acciones positivas |
|---|---:|
| `punch_head` | 104 |
| `kick_leg` | 26 |
| `kick_body` | 5 |
| `other_strike` | 5 |
| `punch_body` | 3 |
| `kick_head` | 2 |
| **Total** | **145** |

## Conteo por peleador y clase

| Peleador | `punch_head` | `punch_body` | `kick_leg` | `kick_body` | `kick_head` | `other_strike` | **Total** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Alexander Volkanovski** | 54 | 1 | 18 | 0 | 0 | 0 | **73** |
| **Max Holloway** | 50 | 2 | 8 | 5 | 2 | 5 | **72** |
| **Total** | **104** | **3** | **26** | **5** | **2** | **5** | **145** |

## Criterio de acciones simultáneas y casos ambiguos

- **Simultáneas (21 pares / 40 acciones):** Se conservaron como registros independientes todas las acciones donde ambos peleadores lanzan golpes con solapamiento temporal de cuadros (`start_a <= end_b` y `start_b <= end_a`), sin fusionarlas ni descartar el golpe del oponente.
- **Intervalos ambiguos (77 rangos en `reviewed_ranges`):** Fintas, amagos, tanteos de mano extendida, chequeos de pierna, entradas de derribo/clinch sin extensión de golpe visible o contactos ocultos por la espalda del peleador en primer plano se registraron con `status: "ambiguous"` en `reviewed_ranges`, separados de las 145 acciones positivas.
- **Identidad visual directa:** En toda la anotación RGB se identificó visualmente a **Alexander Volkanovski** (calzoncillos negros con dorado, menor estatura) y **Max Holloway** (calzoncillos grises/negros con rojo, mayor estatura y tatuaje de alas en la espalda), sin depender de IDs ni colores de cajas de tracking.
