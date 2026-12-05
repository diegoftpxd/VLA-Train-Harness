# Resultados de la sonda de π0 en LIBERO-PRO

Mismo experimento que [`results/probe_libero`](../probe_libero/README.md) (formato de los
datos en [`results/probe`](../probe/README.md)), con las tareas perturbadas de
[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO): una grilla por perturbación, mismos
`scene_id`, mismo ruido por escena y mismos dos modelos. Análisis en
[`notebooks/probe_libero_pro_analisis.ipynb`](../../notebooks/probe_libero_pro_analisis.ipynb).

| Carpeta | Perturbación | Grilla | Corridas (`yodaxico`) |
|---|---|---|---|
| `object` | objetos con otro aspecto; instrucciones de LIBERO | 65 × 15 | 43527, 43528 |
| `swap` | objetos intercambiados de lugar; instrucciones de LIBERO | 65 × 15 | 43529, 43530 |
| `lan` | imágenes de LIBERO; instrucciones reescritas | 65 × 15 | 43531, 43532 |
| `task` | imágenes de LIBERO; otra tarea en la misma escena | 65 × 14 | 43533, 43534 |

En cada carpeta: `pi0_base-<p>` (`lerobot/pi0_base`), `pi0_libero_openpi-<p>`
(`hxu612/pi0-libero-base`), `scenes` (imágenes y pool; en `lan`/`task`, `instructions.json`
trae `original_instruction` y `env_ids`) y `comparison.md` (`scripts/probe_compare.py`).
Los bancos de `object` y `swap` son los jobs 43510–43512 (`hydra`). En `task`, las tareas
3 y 7 de `libero_spatial` reciben la misma tarea nueva y comparten una columna.

Distancia a la llamada gemela de LIBERO, relativa a un cambio real (otra instrucción de
tarea, u otra tarea de la misma suite en la imagen):

| Perturbación | `vlm_final.all`, base | `vlm_final.all`, LIBERO | acción, base | acción, LIBERO |
|---|---|---|---|---|
| objetos | 0,74 | 0,82 | 0,42 | 0,53 |
| posiciones | 0,96 | 0,89 | 0,55 | 0,62 |
| instrucción reescrita | 0,60 | **0,22** | 0,67 | **0,27** |
| tarea nueva | 0,65 | 0,57 | 0,65 | 0,52 |
