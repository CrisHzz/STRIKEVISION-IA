# Reporte de anotación visual directa — Alexander Volkanovski vs Max Holloway II (UFC 251), Round 4

## Resumen de control y cobertura

- **Video fuente:** `data/splits/fights_remaining_mixed/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round4.mp4` (`sha256: 5783d1eff5883d498e07f0521ddc3368b17fe225b2a4ff27cf6df78708d040df`)
- **Anotación canónica:** `data/annotations/action_strikes_direct_v1/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round4.json` (`sha256: 12084ccdb7255f953d324b752c3f7ce57db42c6ba099e67ec661c43822f78ae0`)
- **Manifiesto compacto RGB:** `output/annotation_audits/volkanovski_holloway_ii/round4_all_frames/manifest.json` (`sha256: 06eb224456837becb0ccca799432f324b06a677ea3b97f8e99a9d90d3aac7a4b`)
- **PDF clasificado:** `output/pdf/direct_actions/volkanovski_holloway_ii/round4_clasificado.pdf` (54 páginas)
- **Revisión canónica:** **413**
- **Cobertura RGB:** **8 091 / 8 091 cuadros** (`0–8090`, `29.97002997002997 fps`) en **506 / 506 hojas de contacto RGB**, sin huecos (`0` cuadros sin revisar).
- **Intervalos de revisión (`reviewed_ranges`):** **74 intervalos disjuntos** (**39** `reviewed` y **35** `ambiguous`, `0` `no_strike` explícitos).
- **Acciones positivas registradas:** **197** (`99` de Alexander Volkanovski y `98` de Max Holloway).
- **Acciones simultáneas preservadas:** **29 pares solapados** entre peleadores opuestos (`start_a <= end_b` y `start_b <= end_a`), que involucran **50 acciones positivas distintas**.
- **Notas de tracking/oclusión (`tracking_notes`):** **142** registros documentando cortes de cámara, cruces entre peleadores, oclusiones por la espalda o el árbitro, entradas/salidas de clinch y cambios de lado en pantalla.

## Conteo por clase

| Clase | Acciones positivas |
|---|---:|
| `punch_head` | 161 |
| `kick_leg` | 15 |
| `kick_body` | 11 |
| `punch_body` | 4 |
| `kick_head` | 3 |
| `other_strike` | 3 |
| **Total** | **197** |

## Conteo por peleador y clase

| Peleador | `punch_head` | `punch_body` | `kick_leg` | `kick_body` | `kick_head` | `other_strike` | **Total** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Alexander Volkanovski** | 84 | 2 | 10 | 3 | 0 | 0 | **99** |
| **Max Holloway** | 77 | 2 | 5 | 8 | 3 | 3 | **98** |
| **Total** | **161** | **4** | **15** | **11** | **3** | **3** | **197** |

## Criterio de acciones simultáneas y casos ambiguos

- **Simultáneas (29 pares / 50 acciones):** Se conservaron como registros independientes todas las acciones donde ambos peleadores lanzan golpes con solapamiento temporal de cuadros (`start_a <= end_b` y `start_b <= end_a`), sin fusionarlas ni descartar el golpe del oponente.
- **Intervalos ambiguos (35 rangos en `reviewed_ranges`):** Fintas, amagos, tanteos de mano extendida, roces ocluidos en clinch y posibles golpes sin extensión distinguible se registraron con `status: "ambiguous"` en `reviewed_ranges`, separados de las 197 acciones positivas.
- **Identidad visual directa:** En toda la anotación RGB se identificó visualmente a **Alexander Volkanovski** (shorts negros con detalles dorados/blancos, guantes rojos/negros, menor estatura) y **Max Holloway** (shorts grises/blancos con franja roja, guantes azules/negros, tatuajes de alas en espalda/pecho), sin depender de IDs ni colores de cajas de tracking.
