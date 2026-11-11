# Plan de implementación: World Model

Plan para implementar el diseño de [`World Model Design.md`](World%20Model%20Design.md)
y la arquitectura de [`World Model Architecture.md`](World%20Model%20Architecture.md), con
los tests de [`Test World Model.md`](Test%20World%20Model.md). Ante una duda de diseño,
mandan esos documentos. Si al implementar hace falta desviarse, se actualizan en el mismo
commit.

## Reglas de trabajo

- **Rama `WorldModel`**, creada desde `main` después de fusionar `Environment`. Las fases
  3, 4 y 7 usan `vla-env` y el contrato del Environment en `vla_common`. Si el PR de
  `Environment` no está fusionado al empezar, la rama sale de `Environment` y se rebasa
  sobre `main` cuando se fusione.
- **Un commit por fase**, al cerrarla. No se empieza una fase con la anterior en rojo.
- **Comandos de cierre de cada fase:**

  ```bash
  uv run pytest -m fast
  uv run ruff check . && uv run ruff format --check .
  uv run pyright
  ```

  Además se corre `-m slow` y/o `-m distributed` cuando la fase lo indica. En el cluster,
  `slow` y `distributed` se corren en un nodo de cómputo (`srun`/`sbatch` con
  `--comment`), no en el nodo de login.
- **Todo código nuevo llega con sus tests.** No se relaja ni se salta ningún test para que
  pase. La suite CORE del Learner y la ENV siguen verdes en todas las fases.
- **El protocolo del Learner no cambia en este plan.** `simulate` mantiene su firma; lo que
  cambia es el protocolo interno Core ↔ WorldModel (`spec`, `close`, latente extendido). Si
  una fase necesitara tocar `simulate`, se detiene y se decide aparte (ver "Fuera de este
  plan").
- **Dependencias con `uv add`**, nunca a mano; el `uv.lock` va en el commit. Las
  dependencias nuevas del extra `wan` (fase 6) **se confirman con el usuario antes de
  agregarlas**, como pide `CLAUDE.md`.
- **Pesos reales solo en `heavy` o sbatch**, nunca en la máquina de desarrollo (fases 6 y
  7).
- **Al cerrar cada fase:** se actualiza "Estado del proyecto" en `CLAUDE.md` y la columna
  "Estado" del mapa de fases de este documento.

## Mapa de fases

| Fase | Qué entrega | Toca | Marca de cierre | Dónde corre | Estado |
|---|---|---|---|---|---|
| 1 | Contrato en `vla_common` (`spec`, latente extendido, `close`) | `vla_common`, `vla_core` | `fast` + `slow` | local | ✅ `3fdd63e`; `slow` en job 37400 |
| 2 | Paquete `vla_wm` con `ReachWorldModel`, servidor y CLI | `vla_wm` (nuevo), raíz | `fast` | local | ✅ |
| 3 | Core con WorldModel por config, contra procesos `vla-wm` | `vla_core`, configs | `fast` + `distributed` | local | ✅ `distributed` en job 37422 |
| 4 | Learner → Core → `vla-wm`, de punta a punta | tests, configs | `slow` | local | ✅ `c98a126`; jobs 37429/37431 |
| 5 | Base de video: `VideoWorldModel` y sus piezas | `vla_wm` | `fast` | local | ✅ |
| 6 | Adaptador Wan para LIBERO | `vla_wm` (extra `wan`), configs, slurm | `fast` + `heavy` | local + cluster | ✅ (`fast` en job 37624; `heavy` en el cluster, job 37632) |
| 7 | Fidelidad contra LIBERO y tiempos | `scripts`, slurm, docs | sbatch | cluster | 🟡 código y WMAP-T/PERF-T (`fast`) hechos; faltan las corridas de cluster |

Las fases 1 a 5 se cierran por completo en la máquina de desarrollo (CPU, sin pesos). Las
fases 6 y 7 tienen una parte local (`fast`) y una de cluster.

```mermaid
flowchart LR
    F1[1 Contrato] --> F2[2 vla_wm + reach]
    F2 --> F3[3 Core por config]
    F3 --> F4[4 E2E Learner]
    F2 --> F5[5 Base de video]
    F5 --> F6[6 Adaptador Wan]
    F3 --> F7[7 Fidelidad y tiempos]
    F6 --> F7
```

Las fases 4 y 5 no dependen entre sí: si conviene, se hacen en paralelo.

---

## Fase 1 — Contrato en `vla_common`

**Objetivo.** Mover el contrato del WorldModel a `vla_common` y extenderlo (D1, D3, D4 del
diseño), sin cambiar lo que ve el Learner.

### Cambios

1. **`packages/vla_common/src/vla_common/world_model.py`** (nuevo):
   - `WorldModelSpec`, con validación en `__post_init__`.
   - `LatentState`, con `extras` e `info` (por defecto vacíos).
   - `WorldModel` (ABC): `spec`, `encode`, `rollout` y `close` (por defecto no hace nada).
   - `check_action_sequences`, que reutiliza `check_action_chunk`.
   - `spec_to_wire`/`spec_from_wire`, y `latent_to_wire`/`latent_from_wire`. Este último
     acepta el formato viejo, con solo `values`.
   - `handle_world_model`, con `spec`, `encode`, `rollout` y `close`.
2. **`vla_common/testing/contracts/world_model_contract.py`** (se mueve desde `vla_core` y
   se extiende): WM-01 a WM-13 con el fixture `make_world_model`. Se borra la copia de
   `vla_core/testing/contracts/` y se actualiza el `__init__` de esa carpeta.
3. **`vla_core/world_model.py`**:
   - queda con `WorldModelClient`, que gana `spec` (pedido una vez y guardado en caché) y
     `close` (best-effort);
   - reexporta el contrato desde `vla_common`, así los imports existentes no cambian.
4. **`FakeWorldModel`**:
   - gana `spec` (`action_dim=2`, `native_chunk=1`, `max_steps=MAX_STEPS`);
   - acepta en el constructor `max_steps` y `always_success`, para la fábrica de la suite;
   - su `info` trae `success`, `wm_steps` y `proprio_predicted=True` (es exacto);
   - `encode` llena `info["type"] = "fake"`.

   Su dinámica no cambia, así que E2E y SIM siguen idénticos.
5. **`Core.simulate`**: llama `check_action_sequences(sequences, wm.spec.action_dim)`
   antes de `encode`.
6. **Documentos**: `Core Design.md` (`WorldModel` con `spec`/`close` y `LatentState`
   extendido) y `Test Core.md` (la suite WM pasa a `vla_common`, como la ENV).

### Tests

| ID | Archivo | Qué verifica | Marca |
|---|---|---|---|
| WM-01…13 | `vla_common/testing/contracts/world_model_contract.py` | Contrato completo; lo heredan `TestFakeWorldModel` y `TestWorldModelClient` (cliente → servidor de prueba con el fake) en `vla_core/tests/test_world_model.py` | `fast` |
| COM-WM-01 | `vla_common/tests/test_common_world_model.py` | `check_action_sequences`: acepta lo correcto y rechaza lista vacía, secuencia vacía y dimensión distinta, nombrando la secuencia y el chunk | `fast` |
| COM-WM-02 | idem | Wire del `spec` y del latente: ida y vuelta exacta con `extras` e `info`; el formato viejo (solo `values`) se acepta | `fast` |
| COM-WM-03 | idem | `handle_world_model`: las cuatro llamadas y error en una desconocida | `fast` |
| ARCH-WM-01 | `vla_common/tests/test_common_arch.py` (se extiende) | `vla_common.world_model` no importa `zmq`, `torch` ni paquetes del harness | `fast` |
| CWM-01 | `vla_core/tests/test_core_world_model.py` | `simulate` con una acción inválida falla sin llamar a `encode` (espía) | `fast` |
| CWM-03 | idem | El latente que llega a `rollout` es el que devolvió `encode` | `fast` |
| CWM-06 | idem | Las transiciones de `simulate` no se guardan ni se reinyectan | `fast` |

### Integración verificada

- La suite SIM y la E2E (`slow`) pasan **sin cambios en sus aserciones**: el fake extendido
  se comporta igual.
- La suite CORE del Learner sigue verde.

### Cierre

`fast` + `slow` + ruff + pyright en verde. Commit:
`feat(wm): contrato del WorldModel en vla_common`.

---

## Fase 2 — Paquete `vla_wm`

**Objetivo.** El proceso `vla-wm` existe y sirve un modelo de referencia sin
dependencias, con el mismo molde que `vla-env`.

### Cambios

1. **`packages/vla_wm/pyproject.toml`**:
   - dependencias base `vla-common`, `pyzmq`, `numpy` y `pyyaml` (`uv add` desde el
     paquete);
   - script `vla-wm = "vla_wm.cli:main"`.

   En la raíz:
   - `vla-wm` en `dependencies` y en `[tool.uv.sources]`;
   - `packages/vla_wm/tests` en `testpaths`.
2. **`vla_wm/server.py`**: `WorldModelServer`, gemelo de `EnvironmentServer`. Responde
   `ok`/`error`, sigue atendiendo tras un error y `stop()` cierra el modelo.
3. **`vla_wm/reach.py`**: `ReachWorldModel`.
   - Comparte las constantes y el render de `ReachEnvironment`, pero no las importa de
     `vla_env`: `vla_wm` no depende de `vla_env`. Se copian con un test que verifica que
     coinciden (WDIST-02 en la fase 3 lo confirma de punta a punta).
   - Implementa `smoke_start()`.
4. **`vla_wm/factory.py`**:
   - `WORLD_MODEL_TYPES` con `reach`;
   - `build_world_model`, que valida claves, aplica `seed` y da un error claro con un
     `type` desconocido.
5. **`vla_wm/cli.py`**: `main` con `--config`, `--address` y `--smoke N`; `run_smoke` y
   `SmokeReport`.
6. **`vla_wm/testing/`**: `SlowWorldModel`.
7. **`configs/wm/reach.yaml`**.
8. **Documentos**:
   - `CLAUDE.md`: `packages/vla_wm` en la estructura y la marca de "fuera de alcance";
   - `world-model/README.md`: estado.

### Tests (`packages/vla_wm/tests/`, todos `fast`)

| ID | Archivo | Qué verifica |
|---|---|---|
| WM-01…13 | `test_wm_reach.py` | `TestReachWorldModel(WorldModelContract)` |
| REACH-WM-01 | idem | Las constantes y el render coinciden con los de `ReachEnvironment` (el test sí puede importar `vla_env`) |
| WSRV-01…06 | `test_wm_server.py` | El servidor por la red, con `ReachWorldModel` y `SlowWorldModel` |
| WCLI-01…03 | `test_wm_cli.py` | `--smoke`, `--address` y errores de config |
| ARCH-WM-02, 03 | `test_wm_arch.py` | `vla_wm` no importa `vla_core`, `vla_learner` ni `vla_env`; la base no importa `torch` |

### Cierre

`fast` + ruff + pyright en verde. Commit:
`feat(wm): paquete vla_wm con ReachWorldModel, servidor y CLI`.

---

## Fase 3 — Core con WorldModel por config

**Objetivo.** Core se conecta a un `vla-wm` real declarado en su YAML, lo valida al
arrancar y lo cierra al salir.

### Cambios

1. **`vla_core/builder.py`**:
   - `build_world_model_client`, con el bloque `world_model: {address}`;
   - `validate_world_model_spec`;
   - `timeouts` acepta `world_model_s`; una clave desconocida es error.
   - Sin bloque, todo queda como hoy.
   - **Desvío:** el `spec` se valida contra los ambientes en el **primer `simulate`**
     (`Core._validar_world_model`, con `validate_world_model_spec` en
     `vla_core/world_model.py`), no al arrancar, para que el orden de arranque de los
     procesos siga sin importar.
2. **`CoreServer.shutdown()`**: llama `close()` del WorldModel.
3. **Configs**: `configs/core/wm_reach.yaml` (Core + 2 `vla-env reach` + 1 `vla-wm
   reach`).
4. **`vla_core/tests/conftest.py`**: `lanzar_vla_wm`, como `lanzar_vla_env`
   (`python -m vla_wm.cli`, Core solo habla por la red). `core_con_procesos` acepta el
   WorldModel.
5. **Documentos**: `Core Design.md` (bloque `world_model:`, `timeouts.world_model_s` y
   validación del `spec`) y `Core Reference.md`.

### Tests

| ID | Archivo | Qué verifica | Marca |
|---|---|---|---|
| WCFG-01…05 | `vla_core/tests/test_core_config_wm.py` | Bloque `world_model:`, timeouts, validación del `spec` y configs de ejemplo | `fast` |
| CWM-02 | `vla_core/tests/test_core_world_model.py` | `simulate` por la red da lo mismo que en memoria | `fast` |
| CWM-04 | idem | `shutdown` manda `close` | `fast` |
| CWM-05 | idem | Timeout de `world_model_s` con `SlowWorldModel`; los ambientes siguen respondiendo | `fast` |
| WDIST-01…04 | `vla_core/tests/test_core_wm_processes.py` | Core contra procesos `vla-wm` y `vla-env` reales; imaginar = actuar en reach; caída y reconexión; `spec` incompatible | `distributed` |
| ARCH-WM-04 | `vla_core/tests/test_core_arch.py` (se extiende) | `vla_core` sigue sin `torch` | `fast` |

### Integración verificada

- `uv run vla-core --config configs/core/wm_reach.yaml`, con los procesos de la cabecera
  del YAML, responde un `simulate` desde un `reset` real (flujo manual de cuatro
  terminales, documentado en el YAML).

### Cierre

`fast` + `distributed` + ruff + pyright en verde. Commit:
`feat(core): WorldModel declarado en la config contra procesos vla-wm`.

---

## Fase 4 — Learner → Core → `vla-wm`, de punta a punta

**Objetivo.** El Learner real entrena con RL en world model contra un proceso `vla-wm`,
no contra el fake dentro de Core.

### Cambios

1. **`configs/grpo_wm_reach.yaml`** (GRPO, no PPO: el flujo de world model usa ventajas por grupo): RL en world model por Core con `configs/core/wm_reach.yaml`,
   inicios fijos de `data.env_ids` (igual que E2E-ENV-02; `start_selector: reset` sigue sin
   servir con ambientes declarados).
2. **`vla_core/tests/test_e2e_wm.py`**: reutiliza los umbrales de E2E-ENV-02 y la
   infraestructura de procesos del `conftest.py`.

### Tests (`vla_core/tests/test_e2e_wm.py`, marca `slow`)

| ID | Qué verifica |
|---|---|
| E2E-WM-01 | RL en world model contra `vla-wm reach` con inicios de `vla-env reach` alcanza los umbrales de E2E-ENV-02 |
| E2E-WM-02 | `MixedSource` de RL en ambiente y en world model contra procesos reales: avanza y cada transición trae su `source` |

### Integración verificada

El flujo manual de `configs/grpo_wm_reach.yaml` (cinco procesos) entrena y termina.

### Cierre

`fast` + `slow` + ruff + pyright en verde. Commit:
`test(wm): Learner entrena por Core contra procesos vla-wm`.

---

## Fase 5 — Base de video

**Objetivo.** Toda la lógica común de un world model de video, probada sin GPU, para que
el adaptador de la fase 6 solo tenga que implementar los ganchos.

### Cambios

1. **`vla_wm/video_model.py`**:
   - `VideoWorldModel`, con el algoritmo de ventanas, cortes, batch, semillas y canónicas
     de `World Model Architecture.md`;
   - `VideoContext` y `SequenceState`;
   - `smoke_start()` por defecto.
2. **`vla_wm/actions.py`**: `ActionStats` y `ActionAdapter`.
3. **`vla_wm/observations.py`**: `ObservationCodec`.
4. **`vla_wm/success.py`**: `SuccessDetector` y `NullSuccessDetector`.
   `ClassifierSuccessDetector` llega en la fase 6 junto con `torch`.
5. **`vla_wm/video.py`**: `RolloutRecorder`, con `imageio` perezoso.
   - `imageio` e `imageio-ffmpeg` van en un extra `video` de `vla_wm`, que también
     incluye `wan`.
   - Se conecta a `VideoWorldModel`, con `record:` y `--record`. **Desvío:** `ReachWorldModel` no graba (sus cuadros son negros de 8×8; no hay nada que mirar), y `record:` sobre él es error.
6. **`vla_wm/factory.py`**: arma las piezas desde `action:`, `cameras:`, `success:` y
   `record:`.
7. **`vla_wm/testing/`**: `FakeVideoWorldModel` y `ScriptedSuccessDetector`.

### Tests (`packages/vla_wm/tests/`, todos `fast`)

| ID | Archivo | Qué verifica |
|---|---|---|
| WM-01…13 | `test_wm_video_base.py` | `TestFakeVideoWorldModel(WorldModelContract)` |
| VWM-01…13 | idem | Reglas de la base |
| ACT-01…05 | `test_wm_actions.py` | `ActionAdapter` |
| OBS-01…04 | `test_wm_observations.py` | `ObservationCodec` |
| SUC-01, 03 | `test_wm_success.py` | Detector nulo y umbral inclusivo |
| WVID-01…05 | `test_wm_video.py` | Grabación con un escritor falso |
| WSRV-01…06 | `test_wm_server.py` (se parametriza) | También con `FakeVideoWorldModel` |
| WCLI-03 | `test_wm_cli.py` (se extiende) | `record:` sobre un modelo que no lo soporta |

### Cierre

`fast` + ruff + pyright en verde. Commit:
`feat(wm): base VideoWorldModel con ventanas, cortes y canónicas`.

---

## Fase 6 — Adaptador Wan para LIBERO

**Objetivo.** `vla-wm` sirve el world model de WoVR/RLinf para una suite de LIBERO y pasa
el contrato con pesos reales en el cluster.

### 6a. Reconocimiento (antes de escribir código)

El diseño marca cinco datos que las fuentes públicas no dejan claros. Se resuelven
leyendo el código de inferencia de RLinf y la config del checkpoint. Los resultados se
anotan en `World Model Design.md`, en "A verificar", con la fuente (archivo y commit):

1. **Ventana nativa:** cuántas acciones y cuántos cuadros por llamada.
2. **Acciones:** dimensión, orden, normalización y estadísticas (dónde viven); convención
   del gripper.
3. **Instrucción:** si condiciona al modelo de video o solo al clasificador.
4. **Cuadros:** resolución, orientación (rotados o no respecto del simulador) y
   normalización de entrada del VAE.
5. **Clasificador de éxito:** entrada, salida y si usa la tarea (`TaskEmbedResnetRewModel`).

También se decide cómo entra el código de inferencia: como dependencia (`rlinf` u otro
paquete publicado) o **vendorizado** en `vla_wm/_wan/` (solo inferencia, con el aviso de
licencia Apache-2.0). Se elige lo que instale limpio en `.venv-wm` sin arrastrar el stack
de entrenamiento de RLinf. **Las dependencias resultantes se confirman con el usuario
antes de `uv add`.**

### Estado de la fase 6 (2026-11-08), para retomar

**Hecho:**

- **6a, reconocimiento:** las respuestas están en `World Model Design.md` ("Respuestas del
  reconocimiento"). Las más importantes para el adaptador: ventana de 8 cuadros con 5 de
  condición, el contexto incluye las 5 acciones previas, acciones de 7 dimensiones sin
  normalizar, el modelo de video no usa la instrucción y el clasificador es binario.
- **Prueba de factibilidad preparada, fuera del repo**, en
  `/mnt-homes/wapol/asoto/diegoftpxd/wm_wan_exp/` (no versionada; no toca el `uv.lock`
  del harness). Su `README.md` describe el contenido:
  - `pyproject.toml`: proyecto uv propio (Python 3.11/3.12, torch 2.6 cu124, el fork de
    DiffSynth como dependencia local editable y sus dependencias); `.venv` ya sincronizado;
  - `RLinf/` y `diffsynth-studio/`: clones superficiales (commits `1bf7898` y `2a2e05f`);
  - `weights/RLinf-Wan-LIBERO-Spatial/`: pesos completos (modelo de 10 GB, VAE, `resnet_rm.pth`
    y 692 `traj*.npy` de inicio, 18 de ellos `_kir`);
  - `smoke_wan.py`: reproduce el `reset` sin KIR del backend de RLinf, genera 4 chunks
    quieto y 4 avanzando en x, mide tiempo y memoria por chunk, corre el clasificador y
    graba un MP4 por recorrido en `out/` (resumen en `out/resumen_<dtype>.json`).
- **Primer intento en GPU (job 37440):** se canceló a pedido del usuario mientras cargaba.
- **Prueba de factibilidad pasada (2026-11-08, job 37586, `hydra`, TITAN RTX de 24 GB, bf16,
  4 CPUs y 48 GB de RAM):** log en `wm_wan_exp/logs/smoke_bf16.log`, videos y resumen en
  `wm_wan_exp/out/` (`quieto_bf16.mp4`, `avance_x_bf16.mp4`, `resumen_bf16.json`,
  `contacto_bf16.png` con los cuadros 0, 8, 16, 24 y 32 de cada recorrido).
  - torch informa bf16 nativo en Turing (cc 7.5) y corre sin errores; no hizo falta fp16.
  - Carga: 139 s (lectura desde NFS); 10,7 GiB en GPU tras cargar; pico de 13,5 GiB por
    recorrido con batch 1. En una GPU de 24 GB entra el modelo con margen para batch chico.
  - Tiempo por chunk de 8 cuadros: 9,8 s el primero (calentamiento), luego 5,0–5,1 s
    (~0,63 s por cuadro imaginado).
  - Calidad: la escena se mantiene coherente 32 cuadros. En "quieto" el brazo no se mueve
    (diferencia media contra el cuadro 0 de 1,4 a 2,2 niveles de gris); en "avance_x" el
    brazo baja y avanza de forma progresiva (3,1 → 7,6). El modelo responde a la acción.
  - El clasificador dio 0 en todos los cuadros de los dos recorridos, lo esperable sin
    completar la tarea.

**Para retomar:**

1. ✅ **Dependencias del extra `wan` (decidido con el usuario, 2026-11-08):** el fork de
   DiffSynth de RLinf como **dependencia git fijada al commit**
   `2a2e05fa1f724828b243f272540989b19a6e54f8` (`[tool.uv.sources]` de `vla_wm`). Se probó
   vendorizar solo la inferencia en `vla_wm/_wan/` y se descartó a pedido del usuario. El
   fork no declara dependencias, así que el extra lista las que usa (las de su
   `requirements.txt` más `timm`, `matplotlib` y `seaborn`, que importa al cargar) y el
   extra `video`. El extra choca con `openvla` y `pi0` por `transformers` (pide
   `>=4.51,<4.58`; quedó 4.53.3): se declaran como conflictos en `[tool.uv]` de `vla_wm`
   y el proceso usa su propio venv. El lock solo agregó paquetes, no cambió ninguna
   versión existente (`fast` verde en el job 37593). **Verificado en `hydra` (job 37595):** `smoke_wan.py` corrido con el
   `python` de `.venv-wm` (diffsynth instalado desde git, torch 2.6.0+cu124) da videos
   idénticos píxel a píxel a los del job 37586 y la misma memoria (pico de 13,5 GiB). No hay extra en la raíz: se instala
   con

   ```bash
   UV_PROJECT_ENVIRONMENT=.venv-wm uv sync --package vla-wm --extra wan
   ```

   (resolver el lock tarda ~17 min y la instalación ~20 min sobre NFS; se hace en el nodo
   de login).
2. ✅ (local, `cbf5a46`) Seguir con 6b: `WanLiberoWorldModel` con los valores de 6a (`VideoContext` con cuadros y
   acciones previas), `ClassifierSuccessDetector`, configs, LIBWM y
   `slurm/wm_libero_check.sbatch`. Para el sbatch: pedir 4 CPUs y 48 GB de RAM (con 2 CPUs y
   24 GB el job anterior quedaba justo) y considerar el costo de 5 s por chunk al fijar
   `timeouts.world_model_s` (el default de 10 s no alcanza para un batch de varios chunks).
3. Para reproducir la prueba:

   ```bash
   cd /mnt-homes/wapol/asoto/diegoftpxd/wm_wan_exp
   srun --partition=ialab-low-unlimit --qos=debug --nodelist=hydra --gres=gpu:titan_rtx:1 \
        --cpus-per-task=4 --mem=48G --time=01:00:00 \
        --comment="Prueba de factibilidad del world model WoVR (Wan2.2) para LIBERO" \
        bash -lc 'cd /mnt-homes/wapol/asoto/diegoftpxd/wm_wan_exp && \
          HF_HOME=/mnt-homes/wapol/asoto/diegoftpxd/VLA-Train-Harness/.hf_cache \
          uv run --no-sync python smoke_wan.py --weights weights/RLinf-Wan-LIBERO-Spatial \
            --out out --dtype bf16 --chunks 4' 2>&1 | tee logs/smoke_bf16.log
   ```

4. ✅ **Cierre de cluster (2026-11-08, job 37632, `hydra`, TITAN RTX, bf16):**
   `wm_libero_check.sbatch` con `libero_spatial` y `SKIP_SYNC=1` pasó entero en 16 min.
   - Smoke: 1 secuencia de 280 acciones quietas (35 ventanas) en 232,7 s, ~6,6 s por
     ventana de 8 cuadros (~0,83 s por cuadro, con clasificador, grabación y
     calentamiento); `encode` 33 ms. Termina truncado en `max_steps`, como se espera sin
     completar la tarea.
   - Video (`slurm/logs/wm-libero-check-37632/`), revisado a ojo: la escena se mantiene
     coherente los 280 cuadros encadenados y el brazo queda quieto con la acción nula, sin
     degradarse. Que responde a la acción ya lo mostró la prueba de factibilidad.
   - `heavy`: 28 tests en verde (LIBWM-04, LIBWM-06 y WM-01…13 directo y por la red), en
     9,5 min. WM-11 (reproducibilidad) pasó sin tolerancia extra.
   - LIBWM-06: pico de **14,63 GiB con `max_batch: 2`** (62 % de 23,5 GiB).

**Notas:**

- Hugging Face limita las descargas sin autenticar (error 429). Bajar con
  `HF_HOME=VLA-Train-Harness/.hf_cache`, que tiene la sesión guardada.
- Las suites Object y Goal (`RLinf/RLinf-Wan-LIBERO-{Object,Goal}`) todavía no se bajaron.

### 6b. Cambios

1. ✅ **Extra `wan`** en `vla_wm`: el fork de DiffSynth fijado por commit, sus
   dependencias y el extra `video`; conflictos con `openvla` y `pi0` en `[tool.uv]`. Sin
   extra en la raíz: `.venv-wm` se sincroniza con `uv sync --package vla-wm --extra wan`
   (ver "Estado de la fase 6").
2. ✅ **`vla_wm/wan.py`**: `WanLiberoWorldModel` (los ganchos de `VideoWorldModel` y
   `smoke_start()` desde `dataset/traj*.npy`), con caché de pesos por `checkpoint` para la
   fábrica de la suite.
3. ✅ **`vla_wm/success.py`**: `ClassifierSuccessDetector`, con `torch` perezoso.
4. ✅ **`factory.py`**:
   - `wan_libero` en `WORLD_MODEL_TYPES`;
   - error con el comando de instalación si falta el extra;
   - `device` y `gpu_memory_fraction`.
5. ✅ **Configs**: `configs/wm/wan_libero_{spatial,object,goal}.yaml`, con los valores de 6a.
6. ✅ **`vla_wm/tests/test_wm_from_config.py`** (`heavy`): WM y WSRV contra el modelo que arma
   `VLA_WM_CONFIG`.
7. ✅ **`slurm/wm_libero_check.sbatch`**:
   1. sincroniza `.venv-wm`;
   2. baja el checkpoint al caché de HF;
   3. corre `vla-wm --smoke` con `--record`;
   4. corre `pytest -m heavy` de LIBWM-04…06 y `test_wm_from_config.py`.

   Pide la GPU por tipo (`titan_rtx`, en `hydra`), como los sbatch de π0.
8. ✅ **`slurm/README.md`**: cómo instalar `.venv-wm`. Si el nodo de cómputo no puede
   compilar alguna dependencia, la primera vez se instala en el nodo de login, como pasó
   con `.venv-env`. También cómo correr el chequeo.

### Tests

| ID | Archivo | Qué verifica | Marca |
|---|---|---|---|
| LIBWM-01…03 | `vla_wm/tests/test_wm_wan.py` | Mapeos en numpy con los valores de 6a; config válida sin cargar pesos | `fast` |
| SUC-02 | `vla_wm/tests/test_wm_success.py` | Clasificador con pesos aleatorios en CPU | `fast` |
| WCLI-04 | `vla_wm/tests/test_wm_cli.py` | `wan_libero` sin el extra da el comando de instalación | `fast` |
| LIBWM-04…06 | `vla_wm/tests/test_wm_wan.py` | Carga, una ventana real, contrato completo y pico de memoria | `heavy` (sbatch) |

### Cierre

- **Local:** `fast` + ruff + pyright en verde.
- **Cluster:** `wm_libero_check.sbatch` pasa entero, al menos para `libero_spatial`. Se
  anotan el número de job, el tiempo por cuadro del smoke y el pico de memoria en
  `CLAUDE.md`. Los videos del smoke se revisan a ojo: los movimientos tienen que ser
  plausibles.

Commit: `feat(wm): adaptador Wan para LIBERO`.

---

## Fase 7 — Fidelidad contra LIBERO y tiempos

**Objetivo.** Medir si lo que imagina el modelo se parece a LIBERO y fijar con datos los
valores de configuración que el diseño deja abiertos.

### Cambios

1. **`scripts/check_wm_vs_env.py`**: suite WMAP.
   - Reproduce K episodios de `data/pi0_libero` en `vla-env` y en `vla-wm` desde la misma
     observación, por Core.
   - Calcula la orientación, el PSNR contra la línea base "no moverse", el efecto de las
     acciones, el acuerdo del detector y la deriva por chunk.
   - Escribe un JSON y una tabla.
2. **`configs/core/wm_libero.yaml`**: Core + `vla-env` LIBERO + `vla-wm` Wan, con
   `timeouts.world_model_s` provisorio.
3. **`slurm/wm_libero_fidelity.sbatch`**: levanta los tres procesos por `ipc://` del job y
   corre WMAP y PERF con una suite por job (variable `SUITE`).
4. **Mediciones PERF-01…04**: un script o un modo `--perf` del mismo `check_wm_vs_env.py`.

### Estado de la fase 7 (2026-11-11)

**Hecho (local, sin GPU):**

1. ✅ `scripts/check_wm_vs_env.py`: WMAP-01…07 y PERF-02 por Core, en grupos (`replay`,
   `effect`, `neutral`, `perf`) para repartirlos en jobs de una hora. Las decisiones
   (demos rearmadas por `source_episode`, WMAP-05 sobre los éxitos del ambiente, dos
   `simulate` para dos semillas) están en `Test World Model.md`, WMAP.
2. ✅ `configs/core/wm_libero.yaml`: un `vla-env` LIBERO y un `vla-wm` Wan;
   `environment_s: 120`, `world_model_s: 1800` provisorio y `retries: 0` (reintentar un
   `simulate` vencido repite minutos de GPU).
3. ✅ `slurm/wm_libero_fidelity.sbatch`: `SUITE` y `CHECKS`; limita el `vla-env` a la
   suite, levanta los tres procesos por `ipc://` y deja `wmap.json` y `perf.json` en
   `slurm/logs/wm-libero-fidelity-<JOB>/`.
4. ✅ `scripts/perf_wm.py` (PERF-01/03/04, en proceso, en `.venv-wm`), separado de
   `check_wm_vs_env.py` porque la memoria de la GPU se mide desde el proceso que carga el
   modelo.
5. ✅ WMAP-T (`vla_core/tests/test_wm_map_check.py`) y PERF-T
   (`vla_wm/tests/test_wm_perf_script.py`), en `fast`.

**Falta (cluster, sin GPU disponible al escribirlo):** las corridas, por suite y por grupo.
Cada grupo cabe en una hora con sus valores por defecto (ver el encabezado del sbatch):

```bash
SKIP_SYNC=1 CHECKS=replay          sbatch slurm/wm_libero_fidelity.sbatch   # WMAP-01/02/03/05/07
SKIP_SYNC=1 CHECKS=effect,neutral  sbatch slurm/wm_libero_fidelity.sbatch   # WMAP-04/06 (~55 min)
SKIP_SYNC=1 CHECKS=perf            sbatch slurm/wm_libero_fidelity.sbatch   # PERF; PERF-02 puede pedir más de 1 h
```

y lo mismo con `SUITE=libero_object` y `SUITE=libero_goal` (sus checkpoints todavía no
están en `.hf_cache`: el paso 2 del sbatch los baja, ~14 GB cada uno; conviene bajarlos
antes desde el nodo de login). Con los resultados: revisar una vez los umbrales
provisorios (con número de job), fijar `max_batch`, `gpu_memory_fraction` y
`timeouts.world_model_s` en las configs, anotar el horizonte de WMAP-07 en
`World Model Design.md` y confirmar o reabrir D5.

**Riesgo conocido:** si los estados iniciales del benchmark no dejan que las demos
resuelvan la tarea, WMAP-05 no tiene episodios exitosos y no se puede medir. En ese caso
hay que reproducir las demos desde su propio estado inicial (que `lerobot/libero` no
trae) o medir el acuerdo de otra forma, y decidirlo con el usuario.

### Tests

| ID | Dónde | Qué verifica |
|---|---|---|
| WMAP-01…07 | `slurm/wm_libero_fidelity.sbatch` | Fidelidad (criterios en `Test World Model.md`) |
| PERF-01…04 | idem | Tiempos, memoria y tamaño del latente |
| WMAP-T | `vla_core/tests/test_wm_map_check.py` (`fast`) | Las métricas del script sobre arrays sintéticos con resultado conocido: PSNR, línea base, acuerdo. Así un bug del script no se confunde con un modelo malo |

### Cierre

- **WMAP-01…06** pasan en las tres suites con los umbrales de `Test World Model.md`. Si la
  primera corrida muestra que un umbral provisorio está mal planteado, se revisa **una
  vez**, se documenta con el número de job y queda fijo.
- **Fijados con datos y anotados con su número de job:**
  - `timeouts.world_model_s`, `max_batch` y `gpu_memory_fraction` en los configs;
  - el horizonte confiable (WMAP-07) en `World Model Design.md`.
- **D5 confirmada o reabierta** según PERF-04.
- **`CLAUDE.md` y este mapa de fases actualizados.**

Commit: `feat(wm): fidelidad del world model contra LIBERO`.

---

## Fuera de este plan

Se deciden cuando el componente esté cerrado. Cada uno es un cambio con su propio
documento o una adenda a este:

1. **Imaginación en lazo cerrado.** La recomendación del diseño es la opción 2: `rollout`
   devuelve el latente final y `simulate` lo acepta como inicio. Toca el protocolo del
   Learner, así que exige actualizar `CoreClient`, la suite CORE y
   `RolloutCollector.collect_world_model`.
2. **Semilla en `simulate`.** Se decide junto con el punto 1.
3. **Detector de éxito como Reward Model.** Ligado al prerrequisito 1 de RL sobre LIBERO
   (`ScoreItem` sin `info`).
4. **Adaptador VLA-RFT** (`type: vla_rft`), si hace falta un modelo liviano o
   `libero_10`. Reutiliza la base de la fase 5 y pasa WM, LIBWM análoga y WMAP.
5. **RL de π0 en el world model.** Además de lo anterior, necesita resolver que π0 no da
   log-probabilidades (prerrequisito 4 de RL sobre LIBERO).

## Riesgos por fase

| Riesgo | Fase | Mitigación |
|---|---|---|
| Mover el contrato rompe imports de Core o del Learner | 1 | Reexportar desde `vla_core.world_model`; correr `slow` y la suite CORE al cerrar |
| `ReachWorldModel` y `ReachEnvironment` divergen con el tiempo | 2, 3 | REACH-WM-01 y WDIST-02 (exacto) fallan ante cualquier diferencia |
| Lanzar procesos `vla-wm` vuelve lentos o frágiles los tests `distributed` | 3 | El mismo patrón probado de `lanzar_vla_env` (espera por `spec`, código de salida y timeout) |
| El código de Wan no instala limpio o arrastra RLinf completo | 6 | Reconocimiento 6a antes de escribir código; vendorizar solo la inferencia si hace falta; venv propio |
| Los datos de 6a no se pueden confirmar desde el código | 6, 7 | Se dejan como parámetros de config y WMAP decide (orientación, gripper); no se adivina en el código |
| El checkpoint (~14 GB) o la memoria de GPU no entran en el nodo | 6 | GPU A40 por tipo; `max_batch` chico; medir en LIBWM-06 antes de WMAP |
| WMAP sale mal y no se sabe si es el modelo o el adaptador | 7 | WMAP-T prueba las métricas; los videos de `--record` lado a lado con los de `vla-env` permiten ver el error |
| El `simulate` real excede cualquier timeout razonable | 7 | PERF-02 lo mide; si es inviable, se baja el horizonte o el número de secuencias en el Learner, no se relaja el timeout a ciegas |
