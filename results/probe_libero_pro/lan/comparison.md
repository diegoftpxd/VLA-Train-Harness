# Comparación de corridas de la sonda

Generado por `scripts/probe_compare.py`.

## pi0_base-lan

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 103.1 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 103.0 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 234.4 | 65.3 / 28.4 / 6.3 | 67.4 / 27.0 / 5.6 |
| `vlm_layer_09.image.base_0_rgb` | 235.5 | 75.0 / 19.8 / 5.1 | 77.4 / 18.0 / 4.6 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 238.4 | 69.6 / 24.1 / 6.3 | 71.8 / 22.6 / 5.6 |
| `vlm_layer_09.text` | 306.1 | 0.1 / 99.7 / 0.2 | 1.4 / 96.8 / 1.7 |
| `vlm_final.all` | 63.5 | 30.6 / 25.5 / 44.0 | 31.7 / 25.3 / 43.1 |
| `vlm_final.image.base_0_rgb` | 65.3 | 30.8 / 25.3 / 43.9 | 31.9 / 25.1 / 43.0 |
| `vlm_final.image.left_wrist_0_rgb` | 62.5 | 30.4 / 25.3 / 44.3 | 31.4 / 25.1 / 43.4 |
| `vlm_final.text` | 65.0 | 27.1 / 31.6 / 41.3 | 30.8 / 27.2 / 42.0 |
| `action_raw (7 primeras)` | 13.2 | 58.1 / 8.7 / 33.3 | 58.4 / 8.6 / 33.1 |

## pi0_libero_openpi-lan

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 141.6 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 139.5 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 337.6 | 71.0 / 23.6 / 5.5 | 68.7 / 25.6 / 5.7 |
| `vlm_layer_09.image.base_0_rgb` | 333.8 | 82.3 / 13.4 / 4.3 | 80.7 / 14.8 / 4.5 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 351.2 | 79.8 / 15.5 / 4.8 | 78.0 / 17.0 / 5.0 |
| `vlm_layer_09.text` | 603.9 | 0.3 / 99.4 / 0.3 | 3.8 / 92.9 / 3.3 |
| `vlm_final.all` | 59.9 | 27.3 / 39.1 / 33.5 | 23.8 / 43.8 / 32.5 |
| `vlm_final.image.base_0_rgb` | 60.8 | 27.8 / 38.1 / 34.0 | 24.3 / 42.6 / 33.1 |
| `vlm_final.image.left_wrist_0_rgb` | 61.7 | 27.5 / 37.7 / 34.8 | 24.1 / 42.2 / 33.7 |
| `vlm_final.text` | 56.5 | 13.9 / 52.5 / 33.6 | 15.2 / 52.8 / 32.0 |
| `action_raw (7 primeras)` | 14.8 | 60.2 / 19.4 / 20.4 | 58.3 / 21.2 / 20.6 |
