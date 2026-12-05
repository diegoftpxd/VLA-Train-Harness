# Comparación de corridas de la sonda

Generado por `scripts/probe_compare.py`.

## pi0_base-swap

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 103.1 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 103.0 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 234.9 | 67.5 / 26.3 / 6.3 | 70.2 / 24.3 / 5.5 |
| `vlm_layer_09.image.base_0_rgb` | 236.1 | 77.4 / 17.7 / 4.9 | 80.1 / 15.5 / 4.3 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 238.7 | 72.7 / 21.2 / 6.1 | 75.5 / 19.1 / 5.3 |
| `vlm_layer_09.text` | 296.5 | 0.1 / 99.8 / 0.1 | 1.0 / 97.8 / 1.1 |
| `vlm_final.all` | 63.7 | 35.8 / 19.8 / 44.3 | 37.6 / 19.1 / 43.3 |
| `vlm_final.image.base_0_rgb` | 65.5 | 36.0 / 20.0 / 44.1 | 37.8 / 19.2 / 43.0 |
| `vlm_final.image.left_wrist_0_rgb` | 62.6 | 35.5 / 19.6 / 44.9 | 37.3 / 18.8 / 43.8 |
| `vlm_final.text` | 66.1 | 31.7 / 26.6 / 41.7 | 36.7 / 20.8 / 42.5 |
| `action_raw (7 primeras)` | 12.6 | 59.1 / 8.2 / 32.7 | 60.0 / 8.5 / 31.5 |

## pi0_libero_openpi-swap

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 141.1 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 139.5 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 338.0 | 61.7 / 32.5 / 5.8 | 59.2 / 34.8 / 6.0 |
| `vlm_layer_09.image.base_0_rgb` | 334.7 | 77.4 / 17.6 / 5.0 | 75.4 / 19.4 / 5.2 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 349.8 | 73.4 / 21.1 / 5.5 | 71.2 / 23.1 / 5.7 |
| `vlm_layer_09.text` | 572.9 | 0.2 / 99.5 / 0.2 | 2.1 / 95.8 / 2.1 |
| `vlm_final.all` | 60.1 | 20.0 / 49.3 / 30.7 | 16.7 / 54.3 / 29.0 |
| `vlm_final.image.base_0_rgb` | 60.7 | 21.2 / 47.2 / 31.6 | 17.9 / 52.0 / 30.0 |
| `vlm_final.image.left_wrist_0_rgb` | 62.0 | 20.2 / 47.9 / 31.9 | 16.9 / 52.9 / 30.2 |
| `vlm_final.text` | 58.2 | 9.3 / 63.0 / 27.7 | 10.2 / 64.4 / 25.4 |
| `action_raw (7 primeras)` | 14.9 | 53.5 / 24.2 / 22.2 | 51.8 / 25.9 / 22.4 |
