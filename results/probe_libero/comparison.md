# Comparación de corridas de la sonda

Generado por `scripts/probe_compare.py`.

## pi0_base-libero

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 103.1 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 103.0 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 234.5 | 66.9 / 27.0 / 6.1 | 69.7 / 25.0 / 5.3 |
| `vlm_layer_09.image.base_0_rgb` | 235.6 | 76.5 / 18.5 / 4.9 | 79.4 / 16.2 / 4.3 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 238.5 | 71.6 / 22.3 / 6.1 | 74.6 / 20.1 / 5.3 |
| `vlm_layer_09.text` | 296.7 | 0.1 / 99.8 / 0.1 | 1.0 / 97.9 / 1.1 |
| `vlm_final.all` | 63.4 | 35.8 / 21.5 / 42.8 | 38.1 / 20.6 / 41.4 |
| `vlm_final.image.base_0_rgb` | 65.3 | 35.8 / 21.4 / 42.7 | 38.3 / 20.4 / 41.3 |
| `vlm_final.image.left_wrist_0_rgb` | 62.4 | 35.5 / 21.4 / 43.1 | 37.7 / 20.5 / 41.8 |
| `vlm_final.text` | 65.9 | 32.4 / 27.9 / 39.6 | 37.9 / 22.1 / 40.0 |
| `action_raw (7 primeras)` | 12.8 | 60.3 / 9.2 / 30.5 | 61.5 / 9.1 / 29.4 |

## pi0_libero_openpi-libero

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 141.6 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 139.5 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 338.7 | 64.6 / 29.8 / 5.6 | 62.1 / 32.2 / 5.7 |
| `vlm_layer_09.image.base_0_rgb` | 334.3 | 79.2 / 16.2 / 4.6 | 77.3 / 17.9 / 4.8 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 351.7 | 75.6 / 19.3 / 5.1 | 73.6 / 21.1 / 5.3 |
| `vlm_layer_09.text` | 574.2 | 0.2 / 99.5 / 0.3 | 2.2 / 95.6 / 2.2 |
| `vlm_final.all` | 60.0 | 23.2 / 45.0 / 31.8 | 19.7 / 50.4 / 30.0 |
| `vlm_final.image.base_0_rgb` | 60.8 | 24.0 / 43.5 / 32.5 | 20.6 / 48.5 / 30.9 |
| `vlm_final.image.left_wrist_0_rgb` | 61.8 | 23.3 / 43.7 / 33.0 | 19.9 / 48.9 / 31.2 |
| `vlm_final.text` | 58.0 | 11.4 / 60.4 / 28.2 | 12.3 / 61.7 / 26.1 |
| `action_raw (7 primeras)` | 14.8 | 53.9 / 24.6 / 21.5 | 52.3 / 26.4 / 21.3 |
