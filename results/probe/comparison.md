# Comparación de corridas de la sonda

Generado por `scripts/probe_compare.py`.

## pi0_base-tabletop

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 103.0 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 102.3 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 233.1 | 75.1 / 18.7 / 6.3 | 76.0 / 18.1 / 5.9 |
| `vlm_layer_09.image.base_0_rgb` | 231.3 | 81.8 / 13.1 / 5.1 | 82.9 / 12.4 / 4.7 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 240.2 | 80.9 / 13.4 / 5.7 | 81.8 / 12.9 / 5.3 |
| `vlm_layer_09.text` | 293.6 | 0.1 / 99.7 / 0.2 | 3.0 / 94.2 / 2.9 |
| `vlm_final.all` | 63.6 | 46.2 / 9.0 / 44.7 | 48.0 / 8.4 / 43.5 |
| `vlm_final.image.base_0_rgb` | 66.2 | 46.3 / 8.9 / 44.8 | 48.1 / 8.3 / 43.6 |
| `vlm_final.image.left_wrist_0_rgb` | 61.8 | 46.0 / 9.1 / 44.9 | 47.8 / 8.5 / 43.7 |
| `vlm_final.text` | 65.5 | 40.2 / 17.0 / 42.7 | 46.1 / 10.4 / 43.5 |
| `action_raw (7 primeras)` | 13.8 | 59.6 / 3.9 / 36.5 | 61.1 / 3.8 / 35.1 |

## pi0_libero-tabletop

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.image` | 236.5 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.image2` | 231.6 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 89409.4 | 0.3 / 99.7 / 0.1 | 0.2 / 99.7 / 0.1 |
| `vlm_layer_09.image.image` | 90101.2 | 1.4 / 98.2 / 0.3 | 1.3 / 98.4 / 0.3 |
| `vlm_layer_09.image.image2` | 89185.8 | 0.3 / 99.6 / 0.1 | 0.3 / 99.6 / 0.1 |
| `vlm_layer_09.text` | 80652.3 | 0.1 / 99.8 / 0.1 | 0.1 / 99.8 / 0.1 |
| `vlm_final.all` | 90.4 | 0.2 / 99.7 / 0.1 | 0.2 / 99.7 / 0.1 |
| `vlm_final.image.image` | 90.4 | 1.2 / 98.5 / 0.3 | 1.1 / 98.6 / 0.3 |
| `vlm_final.image.image2` | 90.4 | 0.3 / 99.6 / 0.1 | 0.3 / 99.6 / 0.1 |
| `vlm_final.text` | 89.3 | 0.1 / 99.8 / 0.2 | 0.1 / 99.8 / 0.1 |
| `action_raw (7 primeras)` | 15.3 | 45.7 / 31.1 / 23.2 | 43.9 / 33.7 / 22.4 |

## pi0_libero_openpi-tabletop

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 141.8 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 137.8 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 337.7 | 95.0 / 3.2 / 1.8 | 95.3 / 3.1 / 1.6 |
| `vlm_layer_09.image.base_0_rgb` | 341.0 | 97.1 / 1.6 / 1.2 | 97.3 / 1.6 / 1.1 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 345.6 | 96.3 / 2.1 / 1.6 | 96.6 / 2.0 / 1.4 |
| `vlm_layer_09.text` | 569.9 | 0.4 / 99.4 / 0.2 | 10.1 / 86.9 / 3.0 |
| `vlm_final.all` | 55.7 | 78.1 / 3.9 / 18.0 | 79.1 / 3.9 / 17.0 |
| `vlm_final.image.base_0_rgb` | 57.4 | 78.6 / 3.4 / 18.1 | 79.5 / 3.4 / 17.1 |
| `vlm_final.image.left_wrist_0_rgb` | 57.1 | 76.9 / 3.9 / 19.2 | 77.9 / 3.9 / 18.1 |
| `vlm_final.text` | 54.4 | 42.5 / 22.0 / 35.4 | 54.7 / 11.8 / 33.5 |
| `action_raw (7 primeras)` | 24.0 | 93.2 / 0.7 / 6.1 | 94.0 / 0.6 / 5.4 |
