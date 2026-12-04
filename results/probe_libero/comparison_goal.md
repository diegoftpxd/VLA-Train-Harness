# Comparación de corridas de la sonda

Generado por `scripts/probe_compare.py`.

## pi0_base-libero

Solo `libero_goal*`: 20 escenas, 4 textos.

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 102.2 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 102.0 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 236.6 | 22.3 / 75.5 / 2.3 | 22.3 / 75.5 / 2.3 |
| `vlm_layer_09.image.base_0_rgb` | 238.1 | 27.7 / 69.9 / 2.4 | 27.7 / 69.9 / 2.4 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 240.4 | 30.0 / 67.4 / 2.6 | 30.0 / 67.4 / 2.6 |
| `vlm_layer_09.text` | 265.2 | 0.3 / 99.4 / 0.3 | 0.3 / 99.4 / 0.3 |
| `vlm_final.all` | 64.2 | 11.3 / 69.3 / 19.4 | 11.3 / 69.3 / 19.4 |
| `vlm_final.image.base_0_rgb` | 65.8 | 11.4 / 69.2 / 19.4 | 11.4 / 69.2 / 19.4 |
| `vlm_final.image.left_wrist_0_rgb` | 63.3 | 11.2 / 69.1 / 19.7 | 11.2 / 69.1 / 19.7 |
| `vlm_final.text` | 64.4 | 9.9 / 72.1 / 17.9 | 9.9 / 72.1 / 17.9 |
| `action_raw (7 primeras)` | 13.9 | 48.6 / 27.7 / 23.7 | 48.6 / 27.7 / 23.7 |

## pi0_libero_openpi-libero

Solo `libero_goal*`: 20 escenas, 4 textos.

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 140.6 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 139.5 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 339.6 | 30.5 / 64.8 / 4.7 | 30.5 / 64.8 / 4.7 |
| `vlm_layer_09.image.base_0_rgb` | 328.9 | 42.4 / 52.1 / 5.6 | 42.4 / 52.1 / 5.6 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 359.0 | 44.6 / 50.9 / 4.5 | 44.6 / 50.9 / 4.5 |
| `vlm_layer_09.text` | 552.3 | 2.0 / 96.3 / 1.7 | 2.0 / 96.3 / 1.7 |
| `vlm_final.all` | 62.3 | 3.5 / 89.6 / 6.9 | 3.5 / 89.6 / 6.9 |
| `vlm_final.image.base_0_rgb` | 62.8 | 4.5 / 86.8 / 8.7 | 4.5 / 86.8 / 8.7 |
| `vlm_final.image.left_wrist_0_rgb` | 65.5 | 3.3 / 90.0 / 6.7 | 3.3 / 90.0 / 6.7 |
| `vlm_final.text` | 57.9 | 4.1 / 86.0 / 9.9 | 4.1 / 86.0 / 9.9 |
| `action_raw (7 primeras)` | 15.2 | 10.1 / 80.6 / 9.3 | 10.1 / 80.6 / 9.3 |
