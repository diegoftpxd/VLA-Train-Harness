# Scripts de Slurm

Scripts para levantar el harness en un cluster con Slurm. Todo se ejecuta con
`uv` (ver `CLAUDE.md`): no uses `pip` ni entornos a mano.

Recordá la división del harness:

- **Core** es CPU: solo enruta mensajes y arrays de numpy, no depende de `torch`.
- **Learner** es el que necesita GPU (OpenVLA-7B carga ~16 GB en bf16, aunque se
  entrene solo `lm_head`).

Se comunican por ZeroMQ: `tcp://` entre máquinas, `ipc://`/`tcp://localhost` en
la misma.

> **Antes de mandar nada:** ajustá en cada `.sbatch` el `--partition`, la
> `--account` (si tu cluster la exige), la GPU, memoria y tiempo a tu sitio. Los
> valores son un punto de partida razonable, no la configuración de tu cluster.
> Mandá los jobs **desde la raíz del repo** (o exportá `REPO_ROOT`).

## Scripts

| Script | Nodos | GPU | Qué hace |
|---|---|---|---|
| `smoke_cpu.sbatch` | 1 | no | Valida el entorno: contratos `fast` + BC tiny en CPU |
| `pi0_smoke.sbatch` | 1 | sí | Prueba de entrenamiento mínimo de π0: unos pasos de BC con solo el *action expert* entrenable (resto congelado) |
| `pi0_bc.sbatch` | 1 | sí | Core + Learner π0 (BC) en el mismo nodo, con un dataset real servido por Core (pusht o LIBERO) |
| `pi0_check_embed.sbatch` | 1 | sí | Verifica que el `embed_tokens` de π0 esté atado a `lm_head` y cargado (el warning `Could not remap state dict keys` es inofensivo); no entrena |
| `pi0_libero_eval.sbatch` | 1 | sí | Tasa de éxito de π0 en LIBERO: N `vla-env` LIBERO + Core + `scripts/eval_success.py`, por sockets `ipc://` del job (`TASKS` obligatoria, `CHECKPOINT` opcional) |
| `pi0_libero_video.sbatch` | 1 | sí | Prueba de integración con videos: π0 ya ajustado de LeRobot por Core contra LIBERO, un MP4 por episodio (vía `pi0_libero_eval.sbatch` con `RECORD_DIR`), y verificación de los videos contra la tasa de éxito |
| `libero_env_check.sbatch` | 1 | sí (render EGL) | Chequeo del ambiente LIBERO (`vla-env`, venv `.venv-env`): smoke, suites ENV/SRVE contra el simulador real y comparación MAP con el dataset convertido |
| `maniskill_env_check.sbatch` | 1 | sí (render Vulkan) | Chequeo del ambiente ManiSkill3 (`vla-env`, venv `.venv-maniskill`): smoke y suites ENV/SRVE contra el simulador real, por cada config de `ENV_CONFIGS` (por defecto las tareas incluidas y el escenario propio de ejemplo) |
| `wm_libero_check.sbatch` | 1 | sí | Chequeo del world model Wan para LIBERO (`vla-wm`, venv `.venv-wm`): smoke con videos y tests heavy LIBWM-04…06 (WM y WSRV contra el modelo real) |
| `wm_libero_fidelity.sbatch` | 1 | sí | Fidelidad del world model contra LIBERO (WMAP) y sus tiempos (PERF): `vla-env` + `vla-wm` + Core por `ipc://` y `scripts/check_wm_vs_env.py` (`SUITE`, `CHECKS`) |
| `last_r1_check.sbatch` | 1 | sí (A40) | Tests heavy de LaST-R1 con pesos reales (LAST-H01/H03/H04/H05, venv `.venv-last`) |
| `last_r1_grpo_wm.sbatch` | 1 | sí (A40) | GRPO de LaST-R1 en lazo cerrado sobre el WM Wan (`vla-env` + `vla-wm` + Core + Learner en una GPU) |
| `last_r1_full.sbatch` | 1 | 1 A40 (o 2 TITAN RTX) | LaST-R1 de punta a punta en un job (QOS `regular`): tests heavy, tasa de éxito del RL y del warmup en LIBERO (con videos), fidelidad del WM en paralelo, lazo cerrado con cuadros imaginados (`scripts/wm_closed_loop_debug.py`), GRPO desde el warmup y evaluación del checkpoint. Todo en `slurm/logs/last-r1-full-<JOB>/` (`summary.txt`, `stages.tsv`, `metrics.csv`, logs por proceso, monitor de GPU) |
| `train_openvla_bc.sbatch` | 1 | sí | Core + Learner en el mismo nodo (OpenVLA BC) |
| `core.sbatch` + `learner.sbatch` | 2 | sí (Learner) | Core en CPU y Learner en GPU, en nodos separados |

`common.sh` es un helper que sourcean todos (localiza el repo, deja `uv` en el
PATH, espera a que el Core abra su socket). No se manda con `sbatch`.

## Uso

### Smoke test en CPU (empezá por acá)

Comprueba que uv y el harness corren en un nodo de cómputo, sin GPU ni pesos:

```bash
sbatch slurm/smoke_cpu.sbatch
```

### Prueba de entrenamiento mínimo de π0 (GPU)

Carga el π0 completo (pesos reales vía LeRobot), **congela todo salvo una sección
pequeña** —por defecto el *action expert*, dejando PaliGemma congelado— y corre
unos pocos pasos de Behavior Cloning sobre datos sintéticos. Es autocontenido: no
levanta Core ni Dataset. Sirve para confirmar que los pesos cargan y caben en la
GPU, que el congelado parcial deja entrenable solo lo pedido, y que el bucle
`loss → backward → step` avanza (imprime `fm_mse` y `grad_norm` por paso).

```bash
sbatch slurm/pi0_smoke.sbatch
```

Parámetros opcionales por variable de entorno (con sus valores por defecto):

```bash
MODEL=lerobot/pi0_base \
FREEZE=action \
TRAIN_STEPS=5 \
BATCH_SIZE=2 \
sbatch slurm/pi0_smoke.sbatch
```

- `FREEZE` es el *substring* de los módulos que quedan entrenables: `freeze_except`
  congela todo lo demás. `action` entrena solo el *action expert*; probá otro
  nombre de módulo para fine-tunear otra sección.
- La corrida usa el grupo opcional de uv `pi0` (`uv run --extra pi0`, arrastra
  `lerobot` + `torch`): el script lo instala solo.
- **Primera corrida:** descarga ~7 GB de pesos de Hugging Face. Si tu `$HOME` es
  chico, exportá `HF_HOME` a un disco con espacio antes del `sbatch`.
- También carga el tokenizer de PaliGemma, que está en un repo con acceso
  restringido: hace falta el mismo login de HF que para `pi0_bc.sbatch` (abajo).
- Memoria: π0 ocupa ~7 GB en bf16; con solo el *action expert* entrenable, una
  GPU de ≥16 GB alcanza.

Revisá en el log (`slurm/logs/vla-pi0-smoke-<JOBID>.out`) que la loss `fm_mse`
cambie entre pasos y que `grad_norm` sea finito y > 0: eso confirma que la sección
entrenable recibe gradientes.

Para pasar de esta prueba al flujo supervisado con demos reales servidas por Core,
usá `pi0_bc.sbatch` (sección siguiente).

### π0 BC con dos procesos sobre un dataset real (GPU)

Prueba E2E de `docs/dataset/Pi0 E2E Plan.md`: el Core sirve el corpus `pusht`
convertido a formato `local` y el Learner entrena π0 con BC. Primero convertí el
corpus, una sola vez, en el nodo de login:

```bash
uv run --extra pi0 python -I scripts/prepare_lerobot_local.py   # escribe data/pi0_pusht/
sbatch slurm/pi0_bc.sbatch
```

- Core y Learner se hablan por un socket `ipc://` propio del job, no por
  `tcp://127.0.0.1:5555`: el nodo es compartido y ese puerto puede estar tomado.
  El script genera copias de `configs/core/pi0_pusht.yaml` y
  `configs/pi0_pusht_bc.yaml` con esa dirección; los YAML del repo no cambian.
- El Core corre en su propio venv, `.venv-core` (`UV_PROJECT_ENVIRONMENT`), para que
  el `uv run --extra pi0` del Learner no le reinstale numpy mientras corre.
- **Antes de la primera corrida:** el Learner carga el tokenizer de PaliGemma
  (`google/paligemma-3b-pt-224`), que está en un repo con acceso restringido.
  Aceptá la licencia en Hugging Face y guardá el token en el `HF_HOME` que usa el
  job (`.hf_cache`, ver `common.sh`):

  ```bash
  HF_HOME=.hf_cache uv run --extra pi0 hf auth login
  ```
- Al arrancar, el Learner calcula las estadísticas de normalización con 256 pares
  pedidos al Core (`normalizer.stats: fit` en `configs/pi0_pusht_bc.yaml`).
- Éxito: el log (`slurm/logs/pi0-bc-<JOBID>.out`) muestra los 10 pasos con
  `fm_mse` y `grad_norm` finitos, y el job termina en `COMPLETED`.
- **Otro dataset (LIBERO):** convertilo con el comando de la cabecera de
  `configs/core/pi0_libero.yaml` y elegí los configs por variable de entorno:

  ```bash
  CORE_CONFIG=configs/core/pi0_libero.yaml LEARNER_CONFIG=configs/pi0_libero_bc.yaml \
      sbatch slurm/pi0_bc.sbatch
  ```

  El job verifica que exista el `dataset.path` del config de Core y espera al Core hasta
  `CORE_WAIT_S` segundos (300 por defecto; con LIBERO tarda ~70 s en cargar).

### OpenVLA BC en un solo nodo (recomendado)

Core y Learner conviven en el nodo GPU y hablan por `tcp://127.0.0.1:5555`, que
es lo que ya esperan `configs/core/local_openvla.yaml` y `configs/openvla_bc.yaml`
sin tocarlos:

```bash
sbatch slurm/train_openvla_bc.sbatch
```

El script arranca el Core en segundo plano, espera a que atienda, corre el
Learner en primer plano y baja el Core al terminar.

> Ojo: el puerto 5555 es fijo. En un nodo compartido puede estar tomado por otro
> usuario; el Core falla con `Address already in use` y el chequeo de puerto da
> "listo" de todas formas. Si pasa, usá `ipc://` por job como `pi0_bc.sbatch`.

### Core y Learner en nodos separados (CPU + GPU)

Para que el Core use una partición CPU y el Learner una GPU. Se encadenan: el
Core publica su dirección en `slurm/rendezvous/`, y el Learner la lee, entrena y
cancela el Core al terminar.

```bash
CORE_JID=$(sbatch --parsable slurm/core.sbatch)
sbatch --dependency=after:${CORE_JID} slurm/learner.sbatch ${CORE_JID}
```

El `--dependency=after` hace que el Learner arranque una vez que el Core empezó
(no espera a que termine: el Core es un servidor de larga duración).

### Chequeo del ambiente LIBERO (GPU para el render)

Antes de evaluar o entrenar contra LIBERO, comprueba el ambiente real: arranca el
simulador (`vla-env --smoke`), corre las suites ENV y SRVE contra él y lo compara con
el dataset convertido (suite MAP: cámaras, estado, orientación, instrucciones). Usa su
propio venv (`.venv-env`, extra `libero`) y escribe la config de LIBERO en `.libero/`
(si falta, LIBERO la pediría por teclado y colgaría el job).

```bash
sbatch slurm/libero_env_check.sbatch
DATA_DIR=data/pi0_libero STEPS=50 sbatch slurm/libero_env_check.sbatch
```

La salida del smoke lista las tareas del `spec`: son los nombres que pide `TASKS` abajo.

> **Primera instalación de `.venv-env`: en el nodo de login.** Los nodos de cómputo no
> tienen `cmake`, y `egl-probe` (vía `hf-libero` → `robomimic`) solo viene como sdist, así
> que se compila al instalar (el job 35442 falló por eso). Una vez, desde la raíz del repo:
>
> ```bash
> UV_PROJECT_ENVIRONMENT=.venv-env uv sync --extra libero
> ```

### Tasa de éxito de π0 en LIBERO (GPU)

Levanta en el nodo N procesos `vla-env` de LIBERO, un Core conectado a ellos y
`scripts/eval_success.py` con el checkpoint, todos por sockets `ipc://` del job. Cuenta
los episodios exitosos (`info["success"]`) por tarea y deja un JSON en `slurm/logs/`.
Usa las estadísticas del normalizador guardadas en el checkpoint, no las recalcula.

```bash
TASKS="<tarea 1>|<tarea 2>" sbatch slurm/pi0_libero_eval.sbatch
TASKS="..." CHECKPOINT=checkpoints/pi0_libero_bc/step_001000 N_ENVS=4 EPISODES=20 \
    sbatch slurm/pi0_libero_eval.sbatch
```

### Videos de π0 en LIBERO (GPU)

Prueba de integración con pesos reales. Usa el π0 ya ajustado a LIBERO por LeRobot
(`lerobot/pi0_libero_finetuned_v044`), así se ve a la política resolver tareas. El job:

1. exporta las estadísticas de normalización del modelo al formato de `Pi0Policy`
   (`scripts/export_lerobot_stats.py`, en `checkpoints/pi0_libero_finetuned_stats`);
2. corre `pi0_libero_eval.sbatch` con `RECORD_DIR`: cada `vla-env` graba un MP4 por
   episodio (`--record`), con un cuadro por acción y las dos cámaras lado a lado;
3. verifica que haya un video legible por episodio, ninguno incompleto, y tantos
   `_success` como éxitos cuenta el JSON.

```bash
sbatch slurm/pi0_libero_video.sbatch                                     # 4 tareas × 2 episodios
TASKS="put the bowl on the plate" EPISODES=5 sbatch slurm/pi0_libero_video.sbatch
```

Videos en `slurm/logs/pi0-libero-video-<JOBID>/libero-<i>/<NNNN>_<tarea>_seed<S>_{success,fail}.mp4`.
Necesita el login de HF del tokenizer de PaliGemma (ver arriba). `RECORD_DIR` también
sirve directo con `pi0_libero_eval.sbatch` y cualquier checkpoint.

### Fidelidad del world model contra LIBERO (GPU)

Compara lo que imagina el world model con lo que hace LIBERO (suite WMAP de
`docs/world-model/Test World Model.md`) y mide sus tiempos (PERF). Levanta un `vla-env`
limitado a la suite (`.venv-env`), un `vla-wm` Wan (`.venv-wm`) y Core
(`.venv-core`, `configs/core/wm_libero.yaml`) por sockets `ipc://` del job, y corre
`scripts/check_wm_vs_env.py` por Core. Con `perf` en `CHECKS`, antes de levantar
`vla-wm` corre `scripts/perf_wm.py` en proceso. Los grupos no entran todos en la hora
de la QOS `debug`: un job por grupo.

```bash
SKIP_SYNC=1 CHECKS=replay sbatch slurm/wm_libero_fidelity.sbatch          # libero_spatial
SKIP_SYNC=1 CHECKS=effect,neutral SUITE=libero_goal sbatch slurm/wm_libero_fidelity.sbatch
SKIP_SYNC=1 CHECKS=perf sbatch --time=3:00:00 --qos=<otra> slurm/wm_libero_fidelity.sbatch
```

Resultados en `slurm/logs/wm-libero-fidelity-<JOBID>/{wmap.json,perf.json}`. Los tres
venvs tienen que estar instalados (ver abajo y el chequeo de LIBERO); con `SKIP_SYNC=1`
no se tocan.

### Chequeo del world model Wan para LIBERO (GPU)

Sirve el world model de WoVR/RLinf (Wan2.2 con acciones, `type: wan_libero`) y lo prueba
con pesos reales: `vla-wm --smoke` con `--record` (un MP4 por secuencia imaginada, en
`slurm/logs/wm-libero-check-<JOBID>/`) y los tests heavy de `test_wm_wan.py` (LIBWM-04 y 06)
y `test_wm_from_config.py` (LIBWM-05: suites WM y WSRV contra el modelo de la config).

```bash
sbatch slurm/wm_libero_check.sbatch                                      # libero_spatial
CONFIG=configs/wm/wan_libero_goal.yaml SKIP_SYNC=1 sbatch slurm/wm_libero_check.sbatch
```

Usa su propio venv, `.venv-wm`: el extra `wan` (el fork de DiffSynth de RLinf fijado por
commit) pide un `transformers` que choca con los de `openvla` y `pi0`.

> **Primera instalación de `.venv-wm`: en el nodo de login.** Resolver e instalar tarda
> ~20 min sobre NFS. Una vez, desde la raíz del repo:
>
> ```bash
> UV_PROJECT_ENVIRONMENT=.venv-wm uv sync --package vla-wm --extra wan
> ```
>
> Trae también `pytest` y `vla-core` (grupo `dev` de `vla_wm`), que usan los tests heavy.

> **Descargar el checkpoint antes.** Son ~14 GB por suite y la QOS `debug` corta a la
> hora. Se bajan al caché del repo (`.hf_cache`) desde un nodo de cómputo sin GPU:
>
> ```bash
> srun --partition=ialab-low-unlimit --qos=debug --mem=8G --time=01:00:00 \
>      --comment="descarga del checkpoint Wan" bash -lc 'HF_HOME=$PWD/.hf_cache \
>      UV_PROJECT_ENVIRONMENT=.venv-wm uv run --no-sync python -c "from huggingface_hub \
>      import snapshot_download; snapshot_download(\"RLinf/RLinf-Wan-LIBERO-Spatial\")"'
> ```

## Logs y artefactos

- Los logs van a `slurm/logs/%x-%j.{out,err}` (nombre de job y JOBID).
- `slurm/rendezvous/` guarda los archivos de dirección y los configs generados
  de la variante en dos nodos; se limpian solos al terminar los jobs.
- Ambos directorios están en `.gitignore`.
- Los checkpoints del entrenamiento salen donde diga el `checkpoint.directory`
  del config del Learner (por defecto `checkpoints/…`, también ignorado).
