# CLAUDE.md

Harness para entrenar modelos VLA (vision-language-action) con aprendizaje supervisado y RL. El proceso **Learner ya está terminado** (primera fase del proyecto). El proceso **Core** —el gateway que conecta al Learner con los ambientes, el world model, el reward model y el dataset— también está **terminado** (las siete fases del plan, ver "Orden de implementación"). Lo que siga (componentes reales, adaptadores de datasets, evaluación) se aborda cuando se pida.

## Estado del proyecto

**En curso — Dataset y π0 (rama `Dataset`, ya fusionada en `main` por el PR #4).** Adaptadores de dataset (`fake`, `local`, `lerobot`, `openx`; ver `docs/dataset/Dataset Design.md`), el adaptador `Pi0Policy` en el Learner y la prueba E2E de dos procesos de `docs/dataset/Pi0 E2E Plan.md`. Esa prueba **pasó en el cluster** (job 35206): Core sirve `pusht` convertido a `local` (`scripts/prepare_lerobot_local.py`) y el Learner entrena π0 con BC, con `fm_mse`/`grad_norm` finitos en los 10 pasos. Se corre con `slurm/pi0_bc.sbatch` (ver `slurm/README.md`). Después de esa corrida, `Pi0Policy` pasó a normalizar acciones y estado (`mean_std`, estadísticas con `normalizer.stats: fit`, dentro de la política como pide `Learner Design.md`) y a cargar el tokenizer de PaliGemma. Está cubierto por la suite `fast` y **verificado en el cluster** (job 35229): `fm_mse` bajó de ~2500–7500 a ~0,06–0,13 y `grad_norm` de ~500–1000 a ~1–3. El tokenizer está en un repo de HF con acceso restringido: hay que autenticarse con `HF_HOME=.hf_cache` (ver `slurm/README.md`). **Segundo dataset real: LIBERO** (`lerobot/libero`, demos exitosas, 40 tareas, 2 cámaras): se convierte con `scripts/prepare_lerobot_local.py` (generalizado desde el script de pusht) y π0 entrenó sobre 200 episodios en el job 35231 (`fm_mse` 0,11–0,28). El warning `Could not remap state dict keys` es inofensivo: el `embed_tokens` que reporta faltante está atado a `lm_head` y queda cargado (job 35263, `slurm/pi0_check_embed.sbatch`). Lo que sigue (BC real sobre LIBERO, y evaluarlo con el Environment de LIBERO, EVAL-04) está en "Próximos pasos" del plan.

**En curso — Environment (rama `Environment`).** `docs/environment/Environment Design.md` define el componente:
- un paquete propio que **no depende de `vla_core`** (los dos se encuentran solo en `vla_common`, que pasa a tener el contrato `Environment`/`EnvSpec`, el protocolo `handle_environment` y la suite ENV);
- la base `GymEnvironment` para simuladores;
- `EnvironmentServer` y la CLI `vla-env` (con `--smoke` para probar un ambiente sin Core);
- el adaptador de referencia `ReachEnvironment` y el primer ambiente real, LIBERO, sobre `hf-libero`;
- las convenciones `info["success"]` e imágenes `float32` CHW en `[0, 1]`.

Se implementa siguiendo `docs/environment/Environment Implementation Plan.md`. Avance:
- ✅ **Fase 1:** contrato en `vla_common.environment` (con `check_action_chunk` y `resolve_task`), suite ENV-01…11 en `vla_common/testing/contracts/`, `FakeEnvironment` con corte a mitad de chunk y `success`, Core valida `action_dim` y reinyecta por `success`.
- ✅ **Fase 2:** paquete `packages/vla_env` (depende solo de `vla-common`, `pyzmq`, `numpy`, `pyyaml`): `GymEnvironment` + `to_canonical_image`, `ReachEnvironment` (`type: reach`, plantilla), `EnvironmentServer`, `build_environment` y la CLI `vla-env` (`--smoke`, `--save`, `--address`); `configs/env/reach.yaml`. Suites GYM, SRVE, CLI, ARCH-ENV en `fast`.
- ✅ **Fase 3:** Core arma su registro desde `environments:`/`timeouts:` (`build_environments`, sin autoregistro) y `CoreServer.shutdown()` cierra los ambientes al salir de `vla-core`; `configs/core/env_reach.yaml`. Suites CFG (`fast`) y DIST (`distributed`, contra procesos `vla-env` reales).
- ✅ **Fase 4:** el Learner real entrena por Core contra 16 procesos `vla-env` con los mismos umbrales que la E2E (`test_e2e_env.py`, `slow`): RL en ambiente, RL en world model con inicios reales y reinyección de episodios. Flujo manual de cuatro procesos en `configs/ppo_env_reach.yaml`. `start_selector: reset` no sirve con ambientes declarados (ver "Decisiones abiertas" de `Environment Design.md`).
- ✅ **Fase 5 (verificada en el cluster, job 35443):** `LiberoEnvironment` (`type: libero`, extra `libero` = `hf-libero`), mapeo en numpy (LIB-01…04, 08, 09 en `fast`), `ensure_libero_config` (evita el `input()` de LIBERO), `configs/env/libero.yaml`, `configs/core/libero.yaml`, `scripts/check_env_vs_dataset.py` (suite MAP) y el test `heavy` genérico `test_env_from_config.py`. `slurm/libero_env_check.sbatch` pasó entero: smoke (40 tareas en el `spec`, ~24 ms por paso), ENV/SRVE contra LIBERO real (23 tests) y MAP-01…05 contra `data/pi0_libero` (MAP-04 confirma la rotación de 180°: correlación 0,95/0,90 contra −0,22/−0,15 sin rotar). **Ojo al instalar:** los nodos de cómputo no tienen `cmake` y `egl-probe` (vía `hf-libero` → `robomimic`) solo viene como sdist, así que la primera vez `.venv-env` se instala en el nodo de login: `UV_PROJECT_ENVIRONMENT=.venv-env uv sync --extra libero` (el job 35442 falló por eso). Los assets de LIBERO se bajan solos de HF a `~/.cache/libero/assets`.
- 🟡 **Fase 6 (local hecha, falta el cluster):** `scripts/eval_success.py` (tasa de éxito por tarea, por Core, contando `info["success"]`; usa las estadísticas del checkpoint) y `slurm/pi0_libero_eval.sbatch`. Suite EVAL-01…03, 05 (`fast`/`slow`). **Prueba de integración con videos (VID-06) pasada en el cluster (job 35609, `hydra`, TITAN RTX):** `slurm/pi0_libero_video.sbatch` corre el π0 ya ajustado de LeRobot (`lerobot/pi0_libero_finetuned_v044`, estadísticas exportadas con `scripts/export_lerobot_stats.py`, `float32`) por Core contra 2 procesos `vla-env` LIBERO que graban un MP4 por episodio (`vla_env/video.py`, `--record`). Tasa 0,75 (6/8): spatial, object y goal 2/2; la tarea larga de `libero_10` 0/2. `Pi0Policy` carga π0 sin `torch.compile` (en Turing aborta). Los sbatch de π0 piden la GPU por tipo (`antuco` tiene AMD MI210 y torch es CUDA). **Pendiente:** EVAL-04, evaluar un π0 entrenado por nosotros (`pi0_bc.sbatch`) en LIBERO.
- ✅ **Fase 7 — ManiSkill3 (verificada en el cluster, jobs 42332 y 42333, `scylla`):** `ManiSkillEnvironment` (`type: maniskill`, `vla_env/maniskill.py`, extra `maniskill` = `mani-skill` 3.0.x + `torch`, venv `.venv-maniskill`) sobre el `CPUGymWrapper` (física en CPU, un ambiente por proceso). Tareas explícitas en la config (`instruction` + `env_id` + `kwargs` para `gym.make` + `reset_options` para `reset` + `max_steps`); las que comparten `env_id` y `kwargs` reusan el simulador. **Escenarios propios** para probar hipótesis: tareas de ManiSkill en `scenarios/maniskill/` cargadas con `scene_modules` (plantilla `pick_color_cube.py`, `HarnessPickColorCube-v1`). Configs `configs/env/maniskill.yaml` y `maniskill_color_cube.yaml`; suite MS-01…12 (`fast`, contra un ManiSkill falso); `slurm/maniskill_env_check.sbatch` pasó entero (smoke + ENV/SRVE `heavy`, 23 tests por config, ~10 ms por paso) y el escenario de ejemplo se comportó como se esperaba (job 42333). ManiSkill no corre en el login (SAPIEN se cae sin Vulkan): todo por Slurm; `ialab-low` pide `--qos=regular`. Una tarea se identifica por su instrucción: condiciones con la misma instrucción van en procesos distintos.

Todo lo local está cerrado y verificado (`fast`, `distributed`, `slow`). Lo único pendiente es la corrida de cluster de la fase 6, y las decisiones de "Prerrequisitos para RL sobre LIBERO" del plan.

**En curso — World Model (rama `WorldModel`).** Diseño en `docs/world-model/` (`World Model Design.md`, `World Model Architecture.md`, `Test World Model.md`, `World Model Implementation Plan.md`): un proceso `vla-wm` propio (paquete `vla_wm`, que no depende de `vla_core`) sirve un world model de video **preentrenado y congelado** (no se entrena en el harness). Primer modelo real: el de WoVR/RLinf sobre Wan2.2 para LIBERO. Avance:
- ✅ **Fase 1 (`slow` verde en el nodo de cómputo, job 37400):** contrato en `vla_common.world_model` (`WorldModelSpec`, `LatentState` con `extras`/`info`, `WorldModel` con `spec`/`close`, `check_action_sequences`, `handle_world_model` con `spec`/`close`); suite WM-01…13 en `vla_common/testing/contracts/` (fábrica `make_world_model`); `vla_core.world_model` reexporta y queda con `WorldModelClient`; `FakeWorldModel` con `spec`; `Core.simulate` valida las acciones antes de `encode`. Suites COM-WM, CWM-01/03/06 y ARCH-WM-01.
- ✅ **Fase 2:** paquete `packages/vla_wm` (depende solo de `vla-common`, `pyzmq`, `numpy`, `pyyaml`): `ReachWorldModel` (`type: reach`, imagina exactamente la dinámica de `ReachEnvironment`), `WorldModelServer`, `build_world_model` (valida las claves contra el constructor) y la CLI `vla-wm` (`--smoke`, `--address`); `vla_wm.testing.SlowWorldModel`; `configs/wm/reach.yaml`. Suites WM, REACH-WM-01, WSRV, WCLI y ARCH-WM-02/03 en `fast`.
- ✅ **Fase 3 (`distributed` verde en el nodo de cómputo, job 37422):** Core arma un `WorldModelClient` desde el bloque `world_model: {address}` (backend `fake`) con `timeouts.world_model_s` (claves de `timeouts:` validadas); en el primer `simulate` valida el `spec` del WorldModel contra los ambientes (`validate_world_model_spec`: mismo `action_dim`, cámaras incluidas; no al arrancar, para que el orden de arranque no importe); `Core.close()` cierra el WorldModel. `configs/core/wm_reach.yaml`; `conftest.py` con `lanzar_vla_wm` y `core_con_procesos(world_model=True)`. Suites WCFG, CWM-02/04/05 y ARCH-WM-04 (`fast`), WDIST (`distributed`).
- ✅ **Fase 4 (`slow` en el cluster, jobs 37429 y 37431):** E2E-WM-01 (GRPO en world model contra un proceso `vla-wm reach`, con los umbrales de E2E-ENV-02) y E2E-WM-02 (mezcla ambiente + world model) en `test_e2e_wm.py`; flujo manual de cinco procesos en `configs/grpo_wm_reach.yaml`. Al lanzar el flujo manual en el cluster hay que usar puertos libres: en `ventress` el 5555 estaba ocupado.
- ✅ **Fase 5 (`fast`):** base `VideoWorldModel` (`vla_wm/video_model.py`: ventanas de `native_chunk`, cortes a mitad de chunk y de ventana, batch, semilla por llamada, `missing_cameras` `hold`/`drop`, `proprio` `hold`/`zeros`), `ActionAdapter`/`ActionStats`, `ObservationCodec`, `SuccessDetector`/`NullSuccessDetector` y `RolloutRecorder` (`record:` y `--record`, solo modelos de video; extra `video`); `FakeVideoWorldModel` y `ScriptedSuccessDetector` en `vla_wm/testing` (`type: fake_video`, `configs/wm/fake_video.yaml`). Suites VWM, ACT, OBS, SUC-01/03, WVID y WM/WSRV sobre el modelo falso.
- ✅ **Fase 6 (`heavy` verde en el cluster, job 37632):** hecho el reconocimiento del código de RLinf (respuestas en `World Model Design.md`, "Respuestas del reconocimiento": ventana de 8 cuadros con 5 de condición y las 5 acciones previas en el contexto, acciones de 7 dimensiones sin normalizar, la instrucción no condiciona al modelo, clasificador binario). Prueba de factibilidad preparada fuera del repo, en `/mnt-homes/wapol/asoto/diegoftpxd/wm_wan_exp/` (entorno uv propio, pesos de `libero_spatial`, `smoke_wan.py`); **la prueba pasó en `hydra` (job 37586, TITAN RTX, bf16)**: 10,7 GiB tras cargar, pico de 13,5 GiB, ~5 s por chunk de 8 cuadros, escena coherente y el brazo responde a la acción. Cómo retomar: "Estado de la fase 6" en `World Model Implementation Plan.md`. Extra `wan` de `vla_wm`: el fork de DiffSynth de RLinf como dependencia git fijada al commit `2a2e05f`, en conflicto con `openvla`/`pi0` por `transformers`; venv propio con `UV_PROJECT_ENVIRONMENT=.venv-wm uv sync --package vla-wm --extra wan` (trae también `pytest` y `vla-core`, grupo `dev` de `vla_wm`, para los tests heavy). **6b local hecha (`fast` verde en el job 37624):** `WanLiberoWorldModel` (`vla_wm/wan.py`, reproduce `WanBackend` de RLinf: anclaje + 4 cuadros y 5 acciones previas, una semilla por batch), `ClassifierSuccessDetector`, `type: wan_libero` y `success: classifier` en la fábrica, `configs/wm/wan_libero_{spatial,object,goal}.yaml` (`rotate_180: false`, `max_batch: 2` provisorio), LIBWM-01…03/07/08 (contrato WM con un pipeline falso), SUC-02, WCLI-04 (`fast`), LIBWM-04…06 y `test_wm_from_config.py` (`heavy`). Desvío: `_advance_context` recibe también las acciones válidas. **Cierre de cluster pasado (job 37632, `hydra`, TITAN RTX, `libero_spatial`):** `slurm/wm_libero_check.sbatch` entero en 16 min; smoke de 280 acciones en 233 s (~6,6 s por ventana de 8 cuadros, ~0,83 s por cuadro), video coherente los 280 cuadros; 28 tests `heavy` en verde (LIBWM-04/06, WM y WSRV); LIBWM-06: pico de 14,63 GiB con `max_batch: 2`. Object y Goal tienen config pero no se probaron con pesos. Sigue la fase 7 (fidelidad WMAP contra LIBERO y tiempos PERF).
- 🟡 **Fase 7 (código hecho, faltan las corridas de cluster):** `scripts/check_wm_vs_env.py` (WMAP-01…07 y PERF-02 por Core, en grupos `replay`/`effect`/`neutral`/`perf` que caben en una hora cada uno), `scripts/perf_wm.py` (PERF-01/03/04 en proceso, `.venv-wm`), `configs/core/wm_libero.yaml` (`world_model_s: 1800` provisorio, `retries: 0`) y `slurm/wm_libero_fidelity.sbatch` (`SUITE`, `CHECKS`). WMAP-T y PERF-T en `fast`. No se corrió con pesos (sin GPU disponible): cómo correrlo y qué fijar con los resultados en "Estado de la fase 7" del plan. Riesgo: los estados iniciales del benchmark no son los de las demos, así que WMAP-05 puede quedar sin episodios exitosos para medir.
- ⚠️ **`test_learn05_bc_mas_rl_no_empeora` (Learner, `slow`) no es determinista:** con el mismo código da éxito RL entre 0,64 y >0,9 según la corrida (varía con `PYTHONHASHSEED` y aun con la misma semilla; jobs 37430–37433). Pasó en el job 37400 y falló en el 37429; no lo afecta el World Model (el Learner no cambió). Pendiente de decidir cómo volverlo determinista; no se relajó el umbral.

**En curso — LaST-R1 y GRPO en lazo cerrado (rama `LaST-R1`).** Plan y estado en `docs/learner/LaST-R1 Implementation Plan.md`. Local hecho y verde (`fast`): adaptador `LastR1Policy` (con `TinyLastR1Model` para los tests; `VLAPolicy.LOG_PROB_NEEDS_EXTRAS`, POL-09), recompensa de éxito en Core (`reward: {type: success}`, `ScoreItem.info`), GRPO por episodios (`group_outcome`, `env_episodes`, `world_model_episodes`) y el **lazo cerrado** en el world model: `WorldModel.rollout_step` + `Core.simulate_step` (cambio de protocolo; CORE-06/07, WM-14…18). El Qwen real (`last_r1_qwen.py`, extra `last-r1`, venv `.venv-last`) está escrito pero falta verificarlo en el cluster: `slurm/last_r1_full.sbatch` lo hace todo en un job (tests heavy, evaluación en LIBERO, fidelidad del WM, GRPO en el WM y evaluación del checkpoint) y guarda lo necesario para depurar en `slurm/logs/last-r1-full-<JOB>/`.

**Terminado — Core (`packages/vla_core`).** Las siete fases del plan: diseño y transporte (`CoreServer`/`dispatch_request`), componentes y clientes `DEALER` (Environment, WorldModel, Reward Model, Dataset, EpisodeStore) con sus fakes, el gateway `Core` (`reset`/`step`/`simulate`/`sample_supervised`/`get_episode`), el gancho de episodios exitosos, el manejo de fallas (timeouts, reconexión, parada de seguridad, multi-ambiente), la CLI `vla-core` con configs de ejemplo y la integración extremo a extremo con el Learner real. Pasa las suites de contrato (`fast`), `distributed` y la E2E (`slow`).

**Terminado — Learner (`packages/vla_learner`).** Todas las clases de `Learner Design.md`: interfaces del modelo, `ComposedPolicy`, cabezas, normalizador, `BehaviorCloning`, `PPO`, `GRPO`, estimadores de ventaja, fuentes de datos, `CoreClient`, infraestructura, `Learner`, `Registry`, CLI, y el adaptador real `OpenVLAPolicy`. Pasa sus suites de contrato (`fast`) y los tests de aprendizaje (`slow`). **No se reescribe**; se toca solo si Core obliga a cambiar el protocolo.

**Terminado — `vla_common`.** Tipos compartidos (`Observation`, `Action`, `ActionChunk`, `StepResult`, `Transition`), serialización ZeroMQ sin pickle (`serialization.py`) y las conversiones de wire (`wire.py`). **Core reutiliza esto tal cual**; no se duplican tipos ni conversiones.

**Punto de partida de Core.** El `CoreClient` del Learner (`vla_learner/data/core_client.py`) y la herramienta de prueba `FakeCoreServer` (`vla_learner/testing/fake_core_server.py`) **ya fijan el protocolo** que Core debe hablar: socket `ROUTER`, mensajes con clave `"call"` (`reset`, `step`, `simulate`, `sample_supervised`, `get_episode`, `close`), respuesta con `ok`/`error`. `FakeCoreServer` es el patrón precursor: Core generaliza ese despacho, pero respaldado por componentes reales (vía fakes) en vez de `FakeCoreClient`.

## Documentos de diseño (fuente de verdad)

Léelos antes de empezar cualquier tarea. Ante cualquier duda, manda el documento.

- `docs/Architecture.md`: **la especificación de Core.** Procesos, responsabilidades de Core, interfaz hacia el Learner, interfaces que Core consume (Environment, WorldModel, Reward Model, Dataset, almacén de episodios), protocolo ZeroMQ y flujos principales.
- `docs/core/Core Design.md`: **a escribir en la Fase 1.** Clases e interfaces internas de Core, derivadas de `Architecture.md`, al nivel de detalle que tiene `Learner Design.md`. Es la especificación a implementar.
- `docs/core/Test Core.md`: **a escribir en la Fase 1.** Suites de contrato que toda implementación de Core y de sus componentes debe pasar, al estilo de `Test Learners.md`.
- `docs/learner/Learner Design.md` y `docs/learner/Test Learners.md`: referencia. Core debe honrar el `CoreClientProtocol` y el formato de wire que estos describen; no los contradigas.
- `docs/environment/Environment Design.md`: **la especificación del componente Environment** (paquete `vla_env`, contrato en `vla_common`, convenciones, cómo agregar un ambiente o un robot, LIBERO).
- `docs/environment/Test Environment.md`: **suites que todo ambiente debe pasar** (ENV, GYM, SRVE, CLI, MAP, ROBOT, ARCH) y cuáles corresponden a cada tipo de implementación.
- `docs/environment/Environment Implementation Plan.md`: **el plan para implementarlo**, fase por fase: archivos, tests con su ID, integración con Core/Learner/Dataset/WorldModel/Reward Model, criterio de cierre y riesgos.
- `docs/learner/LaST-R1 Implementation Plan.md`: **plan (no implementado)** para LaST-R1 (Qwen3-VL-4B con CoT latente) como `VLAPolicy` con `LOG_PROB`/`VALUE`, y GRPO por episodios en LIBERO y luego en el world model en lazo cerrado.
- `docs/probe/Probe Design.md`: **implementado (falta el análisis)**. Sonda de embeddings de π0: banco de escenas congeladas de ManiSkill (`tabletop`), grilla escenas × instrucciones y `RecordingPolicy`, que guarda por inferencia la imagen, la instrucción, los embeddings del backbone visión-lenguaje y de una capa intermedia, y la acción. Corrida con π0 base (job 42363) y con un π0 ajustado a LIBERO de openpi (job 43219), y ambos también sobre escenas de LIBERO (jobs 43366 y 43367) y sobre las cuatro perturbaciones de LIBERO-PRO (jobs 43527–43534, `yodaxico`; LIBERO-PRO fijado fuera de uv en `.libero_pro/`, `scripts/probe_libero_pro.py`). Datos en `results/`, análisis en `notebooks/`. **Desde el 4 de diciembre, CUDA no arranca en `scylla` ni en `hydra` (`cuInit` 999); π0 no cabe en `ventress`: usar `yodaxico` (1080 Ti).** **Para comparar con π0 base no usar `lerobot/pi0_libero_finetuned_v044`:** sus pesos no parecen descender de él (ver "Resultados").
- Cada componente tiene su carpeta en `docs/` (`docs/core/`, `docs/learner/`, `docs/environment/`, `docs/world-model/`, `docs/reward-model/`, `docs/dataset/`), con un `README.md` que lo resume y apunta a su sección de `Architecture.md`. `Architecture.md` queda en la raíz de `docs/` porque es transversal.

Si al implementar necesitas desviarte del diseño (una firma, un tipo, una clase nueva), actualiza el documento en el mismo cambio y explica el motivo en tu resumen. No dejes código y documento en desacuerdo. **Si el cambio toca el protocolo, actualiza también el `CoreClient` del Learner y su suite CORE**: el cliente y el servidor no pueden divergir.

## Alcance

**Dentro:**

- **El proceso Core** (`packages/vla_core`): servidor ZeroMQ `ROUTER` que expone la interfaz del Learner; despacho de llamadas; registro de ambientes (`env_id`, disponibilidad, espacio de acciones y cámaras declarados al registrarse); estado por episodio (paso actual, observación anterior); agregación de recompensa (`with_reward`); servicio de datos supervisados desde el Dataset; almacén de episodios (`append`/`get`); manejo de fallas (timeouts, caídas, reintentos, parada de seguridad).
- **El componente Environment** (`packages/vla_env`): la base `GymEnvironment`, los adaptadores (`reach`, `libero`), `EnvironmentServer` y la CLI `vla-env`. Su contrato y su protocolo viven en `vla_common`; ver `docs/environment/`.
- **Clientes hacia abajo de Core**: cómo Core llama por ZeroMQ (`DEALER`) a Environment (`reset`/`step`/`close`), WorldModel (`encode`/`rollout`), Reward Model (`score`) y cómo accede al Dataset y al almacén de episodios.
- **Herramientas de prueba de Core** (análogas a las del Learner): fakes en memoria y servidores ZeroMQ fake de Environment, WorldModel y Reward Model; un Dataset fake y un almacén de episodios de prueba; generadores de datos; y las suites de contrato en `testing/contracts/`.
- **CLI** `vla-core` y configs YAML de ejemplo.
- **Integración extremo a extremo**: el Learner real conduciendo un Core real con componentes fake, por los tres flujos (supervisado, RL en ambiente, RL en world model).

**Fuera (no implementar sin que se pida):**

- Memoria compartida para imágenes, migración a Ray o gRPC: solo si una medición lo justifica (ver `Architecture.md`).

## Hardware: Core es CPU; cuidado con los pesos

- **Core no tiene GPU ni modelo.** Todo su código corre en CPU y solo enruta mensajes y arrays de numpy. `vla_core` **no depende de `torch`** (igual que `vla_common`).
- Los componentes con GPU (WorldModel, Reward Model) son procesos aparte.
- La máquina de desarrollo (si estás en windows) tiene una **RTX 2050 con 4 GB de VRAM**. **Nunca descargues ni cargues pesos de modelos reales** (OpenVLA 7B, PaliGemma 3B, π0, world models, VLM jueces). No caben y no hacen falta para construir funcionalidades.
- Un test no debe usar más de ~2 GB de VRAM y el dispositivo por defecto es **CPU**. La GPU solo en tests marcados `gpu`.

## Reproducibilidad con uv

**Todo proceso del harness debe poder levantarse con `uv`.** No uses `pip`, `conda` ni entornos creados a mano.

- El repositorio es un **workspace de uv**. `uv.lock` y `.python-version` van en el control de versiones. `packages/vla_core` entra como nuevo miembro (el glob `packages/*` lo toma solo).
- Dependencias: siempre con `uv add` (o `uv add --dev`, o `uv add --optional <grupo>`). Nunca edites versiones a mano sin regenerar el lock. Pregunta antes de agregar una dependencia que no esté implícita en los documentos.
- Cada proceso tiene un punto de entrada en `[project.scripts]`. Core se levanta así:

  ```bash
  uv run vla-core --config configs/core/<archivo>.yaml
  ```

  El Learner sigue igual (`uv run vla-learner --config ...`).
- Dependencias pesadas o específicas de un componente van en grupos opcionales (por ejemplo `openvla`, `lerobot`, `eval`), para que la instalación base sea liviana. Core base debe ser liviano: ZeroMQ, msgpack y numpy; nada de torch.
- Cada corrida es reproducible: la configuración incluye `seed`, y Core registra el commit de git y el hash de `uv.lock` junto con los episodios que guarda.

## Estructura del repositorio

```
pyproject.toml              # raíz del workspace
uv.lock
.python-version
docs/                       # documentos de diseño, una carpeta por componente
  Architecture.md           # visión general, transversal a todos los componentes
  core/                     # Core Design.md, Test Core.md (Fase 1) + README
  learner/                  # Learner Design.md, Test Learners.md + README
  environment/              # Environment Design.md, Test Environment.md, Environment Implementation Plan.md + README
  world-model/              # README (componente fuera de alcance; se usa un fake)
  reward-model/             # README (idem)
  dataset/                  # README (vive dentro de Core en v1)
configs/                    # YAML de ejemplo
  core/                     # configs de Core (nuevos)
  env/                      # configs de procesos vla-env
  wm/                       # configs de procesos vla-wm
packages/
  vla_common/               # tipos compartidos, protocolo y contrato del Environment (SIN torch, SIN zmq)
  vla_env/                  # procesos Environment: GymEnvironment, adaptadores, EnvironmentServer, CLI vla-env (NO depende de vla_core)
  vla_wm/                   # procesos WorldModel: ReachWorldModel, WorldModelServer, CLI vla-wm (NO depende de vla_core)
  vla_learner/              # proceso Learner (TERMINADO)
  vla_core/                 # proceso Core (TERMINADO)
    src/vla_core/
      server.py             # CoreServer (ROUTER): recibe del Learner, despacha, responde; shutdown
      core.py               # Core (gateway): enruta, valida acciones, agrega recompensa, registra
      environments.py       # EnvironmentRegistry y EnvironmentClient (DEALER hacia vla-env)
      world_model.py        # WorldModel (ABC) y su cliente
      reward.py             # RewardModel (ABC), su cliente y RewardScorer
      episodes.py           # estado por episodio y almacén de episodios (append/get)
      dataset/              # Dataset dentro de Core: fake, local, lerobot, openx
      rpc.py                # RpcChannel (DEALER + timeout + reintentos), RouterServer
      builder.py            # build_core, build_environments (bloques environments/timeouts)
      cli.py
      testing/              # fakes (Environment/WorldModel/RewardModel/Dataset), suites de contrato
    tests/                  # conftest.py lanza procesos vla-env para distributed/slow
scenarios/                  # escenarios propios de simuladores (maniskill/: tareas de ManiSkill3 para hipótesis)
scripts/                    # prepare_lerobot_local, check_env_vs_dataset (MAP), eval_success
slurm/                      # sbatch del cluster (π0, chequeo de LIBERO, evaluación)
```

`vla_common` existe porque Core y el Learner usan los mismos tipos y el mismo protocolo. **Nada de `vla_common` puede depender de `torch`.** Las suites de contrato de Core viven en `vla_core/src/vla_core/testing/contracts/`, no en `tests/`, porque implementaciones futuras (un Dataset real, un WorldModel real) las importan. La suite ENV es la excepción: vive en `vla_common/src/vla_common/testing/contracts/`, porque la importan `vla_core` y `vla_env`, y ninguno de los dos depende del otro.

## Protocolo: reglas que Core no puede romper

- **Reutiliza `vla_common`.** Los mensajes se arman con `vla_common.wire` + `vla_common.serialization`. No inventes un formato nuevo ni dupliques las conversiones.
- **Nada de `pickle` entre procesos.** El encabezado va en msgpack; los arrays van como buffers crudos (`dtype`/`shape` en el encabezado, `np.frombuffer` al recibir).
- **El esquema de request/response es el que ya consume `CoreClient`.** Core responde `{"ok": True, ...}` o `{"ok": False, "error": ...}`. Core debe pasar la **misma suite CORE** que hoy corre contra `FakeCoreServer`, ahora respaldada por el Core real con componentes fake.
- **Sockets.** Core expone `ROUTER` al Learner; se conecta como `DEALER` a Environment, WorldModel y Reward Model. `ipc://` en la misma máquina, `tcp://` entre máquinas. Timeouts y reintentos sin reiniciar el socket (por eso `DEALER`/`ROUTER` y no `REQ`/`REP`).
- **Core no decide cuándo actuar.** Es un gateway: atiende pedidos, reenvía, agrega recompensa si se pidió y registra. El loop lo conduce el Learner.
- **Una llamada a `score` por paso del loop.** Core junta las transiciones de todos los ambientes y las manda al Reward Model en un solo batch.
- **Reglas de episodio.** Un `step` sobre un ambiente con `terminated`/`truncated` es un error hasta el próximo `reset`. Si el episodio termina a mitad de un chunk, se corta y se devuelve la observación en ese punto. El chunk cuenta como un solo paso: una transición y una recompensa por chunk.

## Tests

Marcas registradas en `pyproject.toml` con `--strict-markers`:

| Marca | Qué incluye | ¿Correr en esta máquina? |
|---|---|---|
| `fast` | Contratos de Core y componentes con fakes CPU | Siempre, antes de terminar cualquier tarea |
| `slow` | Integración extremo a extremo Learner↔Core (los tres flujos) | Sí, al cerrar cada fase. Puede tardar |
| `gpu` | Solo si algún componente de prueba usa GPU (excepcional en Core) | Solo si aplica |
| `distributed` | Varios Environment en paralelo atendidos por un Core | Sí, cuando toques el enrutamiento multi-ambiente |
| `heavy` | Pesos reales o componentes reales con GPU grande | **No.** Se escriben, pero no se corren aquí |

Comandos:

```bash
uv run pytest -m fast                     # siempre
uv run pytest -m slow                     # al cerrar una fase
uv run ruff check . && uv run ruff format --check .
uv run pyright
```

La configuración por defecto de pytest excluye `heavy`, `gpu` y `distributed` para que `uv run pytest` sea seguro de correr sin pensar.

Reglas:

- **No desactives, saltes ni relajes un test para que pase.** Si un test de contrato parece incorrecto, detente y explica por qué en vez de cambiarlo.
- Las tolerancias son las de `Test Core.md` (y `Test Learners.md` para lo del protocolo). No las cambies sin actualizar el documento.
- Todo código nuevo llega con sus tests. Toda implementación de una interfaz (Environment, WorldModel, Reward Model, Dataset) hereda su suite de contrato.
- **La suite CORE del Learner debe seguir verde**: es el contrato del protocolo y ahora el Core real es otra implementación que debe pasarla.

## Orden de implementación

Cada fase termina con `uv run pytest -m fast`, ruff y pyright en verde, y un commit. No empieces una fase con la anterior en rojo. Core se hizo en la rama `Core`; el Environment va en la rama `Environment` con su propio plan (`docs/environment/Environment Implementation Plan.md`).

1. ✅ **Diseño y base.** `docs/core/Core Design.md` y `docs/core/Test Core.md`. Paquete `vla_core` (CLI `vla-core`, sin torch). Servidor `ROUTER` que reutiliza `vla_common` y responde `ok`/`error`, con round-trips contra el `CoreClient` real. Suite SRV.
2. ✅ **Componentes y clientes hacia abajo.** Interfaces que Core consume (Environment, WorldModel, Reward Model, Dataset, almacén de episodios) y sus clientes `DEALER`. Fakes en memoria y como servidores ZeroMQ. Registro de ambientes. Incluyó `EpisodeManager`/`EpisodeStore` (adelantados) y las suites ENV/WM/RM/DSET/STORE/EP.
3. ✅ **Gateway Core: ciclo de episodios.** `Core.reset`, `Core.step` (enruta por ambiente, respeta la regla de episodio terminado, batchea `score` una vez, registra transiciones con `source="env"`) y `Core.get_episode`. Absorbió el `reset`/`step` que el plan tenía aparte. La suite CORE del Learner se reusa contra el Core real (incluye CORE-03, episodio terminado).
4. ✅ **`simulate` sobre el WorldModel.** `Core.simulate` resuelve el inicio (observación o `(episode_id, step)`), `WorldModel.encode` + `rollout` (devuelve `StepResult` por chunk, con terminación), puntúa con el mismo Reward Model en una sola llamada. `rollout` se ajustó para devolver `StepResult` (ver `Core Design.md`). Suite SIM (directa y por la red).
5. ✅ **Dataset supervisado.** `Core.sample_supervised(n, filters?)` delega en el Dataset (`source="dataset"`, acciones en unidades reales, filtro `task`). El gancho `Core.ingest_episode` reinyecta episodios exitosos (hoy por `info["success"]`, desde la fase 1 del Environment) sobre `AppendableDataset` (`DatasetNotAppendable` si no lo es). Suite DSET a nivel de Core (incluye round-trip por la red).
6. ✅ **Fallas y robustez.** `RpcChannel` con timeout + reintentos + reconexión (`DownstreamTimeout`); `Core` escala la caída de un ambiente a `DownstreamUnavailable`, lo marca no disponible e invoca su parada de seguridad sin romper al resto; timeouts/reintentos por componente fijados y configurables (`Core Design.md`, "Manejo de fallas"). Suites FAIL (`fast`) y el test `distributed` (multi-ambiente por la red).
7. ✅ **Integración extremo a extremo.** `vla-core` con configs de ejemplo (`configs/core/*.yaml`, validados por un test `fast`) y el Learner real conduciendo un Core real con fakes por ZeroMQ en los tres flujos. Suite E2E (`slow`): el entrenamiento avanza en supervisado, RL en ambiente y RL en world model.

## Decisiones abiertas (de `Architecture.md`)

- ~~**Timeouts y política de reintentos de Core por componente.**~~ **Resuelto (Fase 6):** fijados con su motivo y configurables en `Core Design.md` ("Manejo de fallas"): Environment 5 s / 1 reintento; WorldModel y Reward Model 10 s / 1 reintento.
- **Recompensas sobre el WorldModel.** Para `simulate`, Core decodifica o recibe observaciones predichas y las pasa al mismo Reward Model, para que las escalas de recompensa real e imaginada coincidan. Define en el diseño dónde ocurre la decodificación.
- **Memoria de WorldModel y Reward Model en la misma GPU.** Fuera de alcance mientras sean fakes; dejar anotado para cuando entren los reales.

## Estilo de código

- Python con type hints completos. Dataclasses para los tipos de datos; `ABC` para las interfaces.
- Nombres de clases y métodos exactamente como en el documento de diseño.
- Nada de `pickle` entre procesos (ver protocolo en `Architecture.md`).
- `vla_common` y `vla_core` no importan `torch`. Dentro del Learner, solo `CoreClient` importa `zmq` y solo `OptimizerManager` llama a `backward()`/`step()` (lo verifican los tests ARCH).
- Docstrings y comentarios en español; identificadores en inglés.
