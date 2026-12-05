# Comparación de corridas de la sonda

Generado por `scripts/probe_compare.py`.

## pi0_base-task

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 103.1 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 103.0 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 234.6 | 65.6 / 28.1 / 6.3 | 68.4 / 26.2 / 5.5 |
| `vlm_layer_09.image.base_0_rgb` | 235.7 | 75.7 / 19.2 / 5.0 | 78.6 / 17.0 / 4.4 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 238.5 | 70.1 / 23.6 / 6.3 | 73.0 / 21.6 / 5.5 |
| `vlm_layer_09.text` | 303.9 | 0.1 / 99.8 / 0.1 | 0.9 / 98.0 / 1.1 |
| `vlm_final.all` | 63.4 | 36.3 / 20.4 / 43.3 | 39.0 / 18.8 / 42.2 |
| `vlm_final.image.base_0_rgb` | 65.2 | 36.4 / 20.5 / 43.2 | 39.2 / 18.9 / 41.9 |
| `vlm_final.image.left_wrist_0_rgb` | 62.3 | 36.0 / 20.2 / 43.8 | 38.6 / 18.7 / 42.7 |
| `vlm_final.text` | 65.8 | 32.9 / 27.3 / 39.8 | 39.4 / 20.2 / 40.4 |
| `action_raw (7 primeras)` | 12.6 | 59.4 / 8.3 / 32.3 | 60.9 / 7.9 / 31.2 |

## pi0_libero_openpi-task

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 141.6 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 139.5 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 338.1 | 73.5 / 21.3 / 5.2 | 71.4 / 23.2 / 5.4 |
| `vlm_layer_09.image.base_0_rgb` | 334.2 | 84.9 / 11.2 / 3.9 | 83.4 / 12.6 / 4.1 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 351.6 | 82.2 / 13.5 / 4.4 | 80.6 / 14.9 / 4.6 |
| `vlm_layer_09.text` | 581.1 | 0.2 / 99.5 / 0.3 | 2.2 / 95.5 / 2.3 |
| `vlm_final.all` | 59.6 | 30.6 / 34.4 / 34.9 | 27.2 / 38.9 / 33.9 |
| `vlm_final.image.base_0_rgb` | 60.6 | 31.6 / 32.6 / 35.8 | 28.1 / 36.8 / 35.1 |
| `vlm_final.image.left_wrist_0_rgb` | 61.5 | 30.4 / 34.0 / 35.7 | 27.1 / 38.4 / 34.6 |
| `vlm_final.text` | 56.4 | 16.0 / 49.9 / 34.1 | 18.4 / 48.8 / 32.8 |
| `action_raw (7 primeras)` | 15.1 | 61.7 / 16.9 / 21.4 | 60.3 / 18.3 / 21.4 |
