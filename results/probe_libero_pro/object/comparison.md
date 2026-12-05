# Comparación de corridas de la sonda

Generado por `scripts/probe_compare.py`.

## pi0_base-object

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 103.2 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 102.9 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 234.7 | 67.4 / 26.5 / 6.1 | 69.8 / 24.9 / 5.3 |
| `vlm_layer_09.image.base_0_rgb` | 236.0 | 77.0 / 18.1 / 4.9 | 79.5 / 16.2 / 4.3 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 238.4 | 72.0 / 22.0 / 6.1 | 74.6 / 20.1 / 5.3 |
| `vlm_layer_09.text` | 296.5 | 0.1 / 99.8 / 0.1 | 1.0 / 98.0 / 1.0 |
| `vlm_final.all` | 63.5 | 38.4 / 20.4 / 41.2 | 40.2 / 20.1 / 39.7 |
| `vlm_final.image.base_0_rgb` | 65.2 | 38.7 / 20.3 / 41.0 | 40.5 / 20.0 / 39.6 |
| `vlm_final.image.left_wrist_0_rgb` | 62.5 | 38.0 / 20.4 / 41.6 | 39.7 / 20.1 / 40.2 |
| `vlm_final.text` | 65.9 | 34.4 / 27.1 / 38.5 | 39.5 / 21.6 / 38.9 |
| `action_raw (7 primeras)` | 12.7 | 62.2 / 8.0 / 29.8 | 62.9 / 8.4 / 28.7 |

## pi0_libero_openpi-object

| Punto | Norma media | Escena/instrucción/mezcla (%) | Sin controles (%) |
|---|---|---|---|
| `vision.image.base_0_rgb` | 141.4 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vision.image.left_wrist_0_rgb` | 139.9 | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| `vlm_layer_09.all` | 336.8 | 59.4 / 35.0 / 5.6 | 56.9 / 37.4 / 5.7 |
| `vlm_layer_09.image.base_0_rgb` | 332.1 | 74.2 / 20.8 / 5.0 | 72.1 / 22.8 / 5.1 |
| `vlm_layer_09.image.left_wrist_0_rgb` | 350.1 | 72.9 / 21.9 / 5.2 | 70.8 / 23.8 / 5.4 |
| `vlm_layer_09.text` | 574.4 | 0.2 / 99.6 / 0.2 | 2.0 / 96.0 / 2.0 |
| `vlm_final.all` | 60.2 | 21.3 / 47.9 / 30.8 | 17.9 / 53.0 / 29.2 |
| `vlm_final.image.base_0_rgb` | 60.9 | 22.3 / 46.1 / 31.6 | 19.0 / 50.9 / 30.1 |
| `vlm_final.image.left_wrist_0_rgb` | 62.2 | 21.3 / 46.6 / 32.1 | 18.0 / 51.6 / 30.4 |
| `vlm_final.text` | 58.1 | 10.0 / 62.5 / 27.6 | 10.8 / 63.7 / 25.5 |
| `action_raw (7 primeras)` | 14.7 | 52.5 / 26.8 / 20.7 | 50.5 / 28.6 / 20.9 |
