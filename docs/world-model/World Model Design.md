# World Model Design

Diseño del componente **WorldModel**: el proceso que, dado un punto de partida y varias
secuencias de acciones, **imagina** cómo seguiría el episodio. Core lo usa en `simulate`
para que el Learner haga RL sin tocar el simulador ni el robot.

Este documento explica el componente: qué hace, qué no hace, sus interfaces, sus partes
y cómo se integra con Core, el Learner, el Environment y el Reward Model. El detalle de
cada clase (atributos, métodos, errores y colaboradores) está en
[`World Model Architecture.md`](World%20Model%20Architecture.md).

Fuentes de verdad que este diseño respeta: [`../Architecture.md`](../Architecture.md)
(sección "Environment, WorldModel, Reward Model y Dataset") y
[`../core/Core Design.md`](../core/Core%20Design.md) (`WorldModel`, `WorldModelClient`,
`Core.simulate`).

---

## Alcance

**Dentro:**

- Un paquete propio, `packages/vla_wm`, con el proceso `vla-wm`, que sirve un world model
  **preentrenado y congelado** por ZeroMQ.
- El contrato del WorldModel en `vla_common`: interfaz, `WorldModelSpec`, protocolo y
  suite de contrato. Es el mismo movimiento que se hizo con el Environment.
- Una base para modelos de video, `VideoWorldModel`. Hace lo que todo modelo de video
  necesita y que no conviene repetir en cada adaptador:
  - traducir acciones;
  - partir los chunks en ventanas;
  - detectar el éxito y cortar la secuencia;
  - llevar las imágenes a la convención canónica;
  - batchear;
  - grabar videos.
- Un modelo de referencia sin dependencias (`ReachWorldModel`) que sirve de plantilla y de
  base de la suite.
- El primer modelo real: el world model de video de **WoVR** para LIBERO, publicado por
  RLinf sobre Wan2.2-TI2V-5B (`type: wan_libero`).
- La conexión de Core con un `vla-wm` real desde la config: bloque `world_model:` y
  timeout propio.
- Una prueba de fidelidad contra el simulador, el equivalente de la suite MAP del
  Environment: ¿lo que imagina el modelo se parece a lo que pasa en LIBERO?

**Fuera:**

- **Entrenar o ajustar el world model.** Se mantiene lo que dice `Architecture.md`: el
  harness lo carga ya entrenado y no le cambia los pesos.
- El Reward Model real. El detector de éxito del world model se reutiliza en `rollout`
  para decidir la terminación (ver "Terminación y éxito"), pero no reemplaza al Reward
  Model.
- La imaginación en lazo cerrado. Necesita un cambio de protocolo; ver "Decisiones
  abiertas".

---

## Qué hace el componente

El WorldModel tiene dos operaciones, las mismas que ya consume Core:

| Operación | Entrada | Salida |
|---|---|---|
| `encode(observation)` | Una `Observation` real (imágenes canónicas, `proprio`, instrucción) | Un `LatentState`: el contexto que el modelo necesita para seguir desde ahí |
| `rollout(latent, action_sequences)` | El latente y N secuencias de `ActionChunk` | N listas de `StepResult`, una por chunk, con `reward=None` |

`simulate` en Core es siempre `encode` → `rollout` → `score` (ver `Core Design.md`). Core
no mira el latente: lo recibe de `encode` y lo devuelve en `rollout`.

Cada `StepResult` predicho se comporta como el de un ambiente real:

- `observation`: la observación imaginada al **final del chunk** (o donde se cortó), con
  imágenes `float32` CHW en `[0, 1]` y los mismos nombres de cámara que el ambiente.
- `terminated`: el detector de éxito del modelo dio éxito dentro del chunk. La secuencia
  se corta ahí, igual que en el Environment.
- `truncated`: se llegó a `max_steps` acciones de bajo nivel desde el inicio.
- `info`: `success`, `success_prob`, `wm_steps` (acciones de bajo nivel imaginadas) y
  `proprio_predicted` (si el `proprio` es predicho o copiado; ver "Convenciones").
- `reward`: siempre `None`; la recompensa la agrega Core con el Reward Model.

---

## Principio rector

**El WorldModel es un ambiente imaginado: habla el mismo idioma que el Environment.**

Cada pieza de este diseño sale de esa regla:

- **Mismas convenciones de observación.** Usa los nombres de cámara del dataset con que se
  entrenó la política, las imágenes `float32` CHW en `[0, 1]` y la rotación de LIBERO ya
  aplicada. Así la política y el Reward Model no distinguen un paso real de uno imaginado,
  salvo por `source="world_model"`.
- **Mismas reglas de episodio.** La secuencia se corta a mitad de chunk si termina; un
  chunk es un paso; `max_steps` se cuenta en acciones de bajo nivel, igual que en
  LIBERO.
- **Mismas unidades de acción.** El WorldModel recibe acciones en unidades del ambiente,
  tal como las devuelve la política y como las guarda el dataset. Si el modelo las
  necesita normalizadas o con otra convención de gripper, lo resuelve un `ActionAdapter`
  dentro del proceso. Ni Core ni el Learner se enteran.
- **Mismo tipo de proceso.** Un paquete que no depende de `vla_core`, un servidor
  `ROUTER`, una CLI con `--smoke` y `--record`, y una config YAML con `type:`. Se arma con
  la factory, y cada pieza tiene su espejo en `vla_env`.

---

## Decisiones

| # | Decisión | Motivo |
|---|---|---|
| D1 | El contrato (`WorldModel`, `LatentState`, `WorldModelSpec`, `handle_world_model`, suite WM) **se mueve de `vla_core` a `vla_common`**. `vla_core.world_model` lo reexporta y conserva solo `WorldModelClient`. | `vla_wm` no puede depender de `vla_core`, y los dos tienen que hablar el mismo protocolo. Es lo mismo que se hizo con `Environment` (fase 1 del Environment). |
| D2 | **Paquete `vla_wm` separado, con venv propio en el cluster** (`.venv-wm`). Sus dependencias pesadas van en extras (`wan`). | Torch y el código de Wan no pueden ensuciar Core ni chocar con los extras `pi0`/`libero`. La base de `vla_wm` queda liviana: `vla-common`, `pyzmq`, `numpy`, `pyyaml`. |
| D3 | Se agrega la llamada **`spec`** al protocolo del WorldModel. Devuelve `action_dim`, `cameras`, `max_steps`, `native_chunk` y `image_size`. | Core valida `action_dim` antes de mandar trabajo pesado, como ya hace con `EnvSpec`, y puede rechazar una config cuyas cámaras no coinciden con las del ambiente. |
| D4 | `LatentState` gana dos campos opcionales: **`extras: dict[str, Array]`** e **`info: dict[str, Any]`**. Es un cambio aditivo del wire. | Un modelo de video necesita más que un array: los cuadros de contexto, la instrucción, el número de paso y el `proprio` inicial. Core sigue sin mirar el latente. |
| D5 | **El latente viaja completo** entre `vla-wm` y Core. No hay un caché del lado del servidor. | Es lo más simple y no deja estado escondido en el proceso: `vla-wm` puede reiniciarse entre `encode` y `rollout`. En Wan el latente son unos pocos cuadros comprimidos por el VAE. Si una medición muestra que pesa, se agrega `LatentCache` sin cambiar la interfaz (ver Architecture). |
| D6 | Un modelo de video hereda de **`VideoWorldModel`**. El adaptador implementa solo tres cosas: cargar los pesos, codificar el contexto y predecir una ventana. | Es el rol que `GymEnvironment` cumple en el Environment: la lógica delicada (cortes, conteo de pasos, canónicas, batch) se escribe y se prueba una sola vez. |
| D7 | **Primer modelo real: el world model de WoVR para LIBERO** (`RLinf/RLinf-Wan-LIBERO-{Spatial,Object,Goal}`). Queda como segunda opción el de VLA-RFT. | Ver "Modelo real: por qué WoVR". |
| D8 | **La terminación la decide el detector de éxito del modelo**, que es parte del proceso `vla-wm`. | `Core Design.md` ya fijó que la terminación es parte de la dinámica que conoce el WorldModel. Un modelo de video no tiene un `done` propio. WoVR publica un clasificador de éxito junto a los pesos. |
| D9 | `rollout` sigue sin semilla en el protocolo. El proceso usa `seed` de la config más un contador de llamadas. | Con eso, una misma corrida es reproducible y no se toca el protocolo ahora. Agregar `seed` a `simulate` es una decisión abierta. |

---

## Convenciones canónicas

Son las del Environment (`Environment Design.md`, "Convenciones canónicas"), más tres
propias del World Model.

**Imágenes.** Cada entrada de `observation.images` es `float32`, CHW, de 3 canales y con
valores en `[0, 1]`. Las cámaras tienen los nombres canónicos de la config, que son los
del dataset de la política. El modelo trabaja en su propia resolución y orientación;
`ObservationCodec` convierte en las dos direcciones:

- **canónica → nativa** en `encode`: reescala, invierte la rotación de 180° si el modelo
  se entrenó con las imágenes crudas de LIBERO y pasa a `uint8` o a la normalización del
  modelo;
- **nativa → canónica** en `rollout`.

**Cámaras que el modelo no predice.** Un world model puede predecir menos cámaras que las
que tiene el ambiente; por ejemplo, WoVR no predice la de muñeca. La config dice qué hacer
con cada cámara canónica que falta (`missing_cameras`):

- **`hold`** (por defecto): repite la imagen de esa cámara en el punto de partida;
- **`drop`**: no la incluye en la observación.

En ambos casos, `info["predicted_cameras"]` lista las cámaras realmente predichas, así el
Reward Model y el análisis saben en qué confiar.

**`proprio`.** Un modelo de video no predice el estado del robot. La config elige
(`proprio`):

- **`hold`** (por defecto): copia el `proprio` del inicio;
- **`zeros`**: lo pone en ceros;
- **`predicted`**: para un modelo que sí lo predice; no existe todavía (llega con el primero que lo haga).

`info["proprio_predicted"]` dice cuál se usó. Hoy esto no cambia el entrenamiento, porque
el Learner decide todas las acciones mirando solo la observación de partida
(`RolloutCollector.collect_world_model`), pero sí importa para la imaginación en lazo
cerrado.

**Acciones.** Entran en unidades del ambiente: en LIBERO, 7 dimensiones (delta de efector
y gripper, con −1 abierto y 1 cerrado), igual que en el dataset `data/pi0_libero`.
`ActionAdapter` las lleva a lo que espera el modelo:

- normalización con estadísticas del modelo;
- signo o rango del gripper;
- reordenar o recortar dimensiones.

Una acción con otra dimensión que `spec.action_dim` es error antes de tocar la GPU
(`check_action_sequences`).

---

## Interfaz (en `vla_common/world_model.py`)

Resumen; las firmas completas están en Architecture.

```python
@dataclass
class WorldModelSpec:
    action_dim: int
    cameras: list[str]          # nombres canónicos que devuelve en sus observaciones
    max_steps: int              # acciones de bajo nivel antes de truncar
    native_chunk: int           # acciones por ventana nativa del modelo (1 si no aplica)
    image_size: int             # lado de las imágenes canónicas que devuelve

@dataclass
class LatentState:
    values: Array
    extras: dict[str, Array] = field(default_factory=dict)   # nuevo (D4)
    info: dict[str, Any] = field(default_factory=dict)       # nuevo (D4)

class WorldModel(ABC):
    @property
    @abstractmethod
    def spec(self) -> WorldModelSpec: ...                     # nuevo (D3)
    @abstractmethod
    def encode(self, observation: Observation) -> LatentState: ...
    @abstractmethod
    def rollout(self, latent: LatentState,
                action_sequences: list[list[ActionChunk]]) -> list[list[StepResult]]: ...
    def close(self) -> None: ...                              # nuevo: libera la GPU
```

**Protocolo ZeroMQ** (`handle_world_model`), con el mismo esquema `call` → `ok`/`error`
del resto del harness:

| `call` | Pedido | Respuesta |
|---|---|---|
| `spec` | — | `{"spec": {...}}` |
| `encode` | `observation` | `{"latent": {...}}` |
| `rollout` | `latent`, `action_sequences` | `{"sequences": [[step_result, ...], ...]}` |
| `close` | — | `{}` |

Nada de pickle: el latente, las observaciones y las acciones viajan con `vla_common.wire` y
`vla_common.serialization`, como todo lo demás.

---

## Partes principales

```mermaid
flowchart LR
    subgraph Core["Core (CPU)"]
        S[Core.simulate] --> C[WorldModelClient<br/>DEALER]
    end
    subgraph WM["Proceso vla-wm (GPU)"]
        Srv[WorldModelServer<br/>ROUTER] --> M[WorldModel]
        M -.hereda.-> V[VideoWorldModel]
        V --> AA[ActionAdapter]
        V --> OC[ObservationCodec]
        V --> SD[SuccessDetector]
        V --> R[RolloutRecorder]
        V -.implementa.-> W[WanLiberoWorldModel]
    end
    C <-- "spec / encode / rollout / close" --> Srv
```

| Parte | Dónde | Qué hace |
|---|---|---|
| Contrato | `vla_common.world_model` | Tipos, ABC, validación de acciones, protocolo y wire. |
| Suite WM | `vla_common.testing.contracts` | Lo que todo world model debe cumplir. La heredan el fake de Core, el modelo de referencia y cada adaptador. |
| `WorldModelClient` | `vla_core.world_model` | El `DEALER` de Core, con timeout y reintentos (`RpcChannel`). Ya existe; gana `spec` y `close`. |
| `WorldModelServer` | `vla_wm.server` | Atiende el `ROUTER`, despacha a `handle_world_model` y responde con `ok`/`error`. Un pedido a la vez, porque la GPU es una sola. |
| `build_world_model` | `vla_wm.factory` | Arma el modelo desde la config (`type:` → clase) y sus piezas (`action`, `observation`, `success`, `record`). |
| CLI `vla-wm` | `vla_wm.cli` | Levanta el servidor, o con `--smoke` corre un rollout sin Core y graba el resultado. |
| `ReachWorldModel` | `vla_wm.reach` | Modelo de referencia analítico (la dinámica reach). Plantilla y base de las suites; sin GPU. |
| `VideoWorldModel` | `vla_wm.video_model` | Base de los modelos de video: ventanas, cortes, conteo de pasos, batch, canónicas, detector y grabación. |
| `ActionAdapter` | `vla_wm.actions` | Unidades del ambiente → entrada del modelo. |
| `ObservationCodec` | `vla_wm.observations` | Imágenes canónicas ↔ cuadros nativos; arma la `Observation` predicha. |
| `SuccessDetector` | `vla_wm.success` | Decide el éxito sobre los cuadros predichos. Hay un clasificador para WoVR, un umbral para `reach` y uno nulo. |
| `RolloutRecorder` | `vla_wm.video` | Un MP4 por secuencia imaginada, como `--record` en `vla-env`. |
| `WanLiberoWorldModel` | `vla_wm.wan` (extra `wan`) | El adaptador de WoVR/RLinf para LIBERO. |

---

## Ventanas y chunks

La política y el modelo no tienen por qué usar el mismo largo de chunk. π0 manda chunks
de 50 acciones; el modelo de WoVR predice ventanas cortas (la política de RLinf usa chunks
de 8; el largo exacto de la ventana del modelo se confirma al implementar el adaptador).
`VideoWorldModel` resuelve el desajuste con este procedimiento:

1. Parte cada `ActionChunk` en ventanas de `native_chunk` acciones. La última ventana
   incompleta se rellena repitiendo la última acción; los cuadros de relleno se descartan.
2. Predice las ventanas en orden, encadenando el contexto (los últimos cuadros predichos
   pasan a ser el contexto de la siguiente).
3. Después de cada cuadro, aplica el detector de éxito. Si da éxito, la secuencia se corta
   en esa acción: el `StepResult` del chunk lleva esa observación y `terminated=True`.
4. Cuenta las acciones de bajo nivel; al llegar a `max_steps` corta con `truncated=True`.
5. Las N secuencias de un `rollout` avanzan **en batch** (hasta `max_batch`). Las que ya
   terminaron salen del batch.

El resultado es un `StepResult` por chunk, igual que en el Environment, y una secuencia
que termina antes de tiempo tiene menos pasos (WM-02).

---

## Terminación y éxito

`Core Design.md` fijó que `rollout` devuelve `StepResult` con terminación porque Core no
puede inferirla. En un modelo de video, la terminación sale de un `SuccessDetector`:

- **WoVR** publica un clasificador ResNet de éxito (`resnet_rm.pth`). Según la
  documentación de RLinf, da una probabilidad en `[0, 1]` sobre el cuadro predicho, y el
  paper la binariza en 0,5. Se envuelve como `ClassifierSuccessDetector` con `threshold`
  configurable.
- **`ReachWorldModel`** no es un modelo de video: decide el éxito con el umbral de
  distancia de su propia dinámica, igual que el fake de Core.
- **`NullSuccessDetector`** nunca da éxito: solo trunca. Es para modelos sin detector.

`info["success"]` del paso predicho sale de ese detector. Es la misma clave que usa el
Environment, así que `Core.ingest_episode` no reinyecta episodios imaginados (las
transiciones de `simulate` no se guardan en el almacén; `Core Design.md`).

**Relación con el Reward Model.** El detector decide **cuándo termina** un episodio
imaginado. La **recompensa** sigue saliendo del Reward Model, con una llamada a `score`
por `simulate`, para que la escala real y la imaginada coincidan (`Architecture.md`). Si se
decide que el Reward Model para LIBERO sea "éxito del simulador" (prerrequisito 1 de RL
sobre LIBERO, en el plan del Environment), el mismo clasificador puede servirse como
Reward Model en su propio proceso. Esa decisión no es de este documento.

---

## Modelo real: por qué WoVR

Se compararon los dos world models de video con pesos publicados para LIBERO:

| | **WoVR / RLinf (Wan2.2)** | **VLA-RFT** |
|---|---|---|
| Arquitectura | Difusión de video, Wan2.2-TI2V-5B (~5B) | Autoregresivo tipo LLaMA sobre tokens de imagen (138M) más tokenizer tipo VQGAN |
| Pesos publicados | `RLinf/RLinf-Wan-LIBERO-{Spatial,Object,Goal}` (sin `libero_10`), ~14 GB por suite | `VLA-RFT/WorldModel-Libero-{Spatial,Object,Goal,10}` y `WorldModel-Tokenizer` (0,1B c/u) |
| Licencia | Apache-2.0 (ficha de HF) | MIT |
| Entrada | Cuadros RGB de 256×256 de la cámara de terceros, acciones de 7 dimensiones, contexto de 5 cuadros | Cuadro inicial y acciones de 7 dimensiones; resolución y cámaras no documentadas |
| Detector de éxito | Sí: clasificador ResNet incluido | No: su recompensa compara contra cuadros del dataset, no sirve para episodios nuevos |
| Código de inferencia | Documentado como ambiente en RLinf (`env_type: world_model`, `backend: wan`, 5 pasos de difusión) | No documentado fuera de su pipeline de entrenamiento (VERL) |
| Costo | GPU grande (~5B en bf16 + VAE); a medir | Liviano; cabe en cualquier GPU del cluster |

Se elige **WoVR** por tres motivos:

1. **Trae detector de éxito**, que es lo que el contrato de `rollout` necesita para
   `terminated`. VLA-RFT no tiene cómo decidir el éxito de un episodio que no está en el
   dataset.
2. **Su uso como ambiente está documentado**, con parámetros concretos.
3. **Ya lo usaron para RL de una VLA en LIBERO.**

Sus costos se aceptan con mitigación:

- **Sin `libero_10`:** se evalúa sobre las tres suites que hay.
- **Una sola cámara:** se aplica `missing_cameras: hold`.
- **Peso:** se usa el venv propio y una GPU A40 (ver "Riesgos").

VLA-RFT queda como **segundo adaptador** (`type: vla_rft`) para cuando haga falta un modelo
liviano o `libero_10`, con un `NullSuccessDetector` o el clasificador de WoVR aplicado a sus
cuadros.

**A verificar al implementar el adaptador** (las fuentes públicas no lo dejan claro):

- largo exacto de la ventana nativa;
- normalización y rango de las acciones;
- convención del gripper;
- si el modelo usa la instrucción (la documentación de RLinf y el paper se contradicen);
- orientación de los cuadros (rotados o no, como en MAP-04);
- latencia real por cuadro en nuestras GPUs.

Cada punto tiene un test en la suite WMAP o en LIBWM (ver "Tests").

**Respuestas del reconocimiento (fase 6a, 2026-11-07).** Leídas en el código de RLinf
(`rlinf/envs/sim/world_model/backend/wan.py` y `env.py`, commit `1bf7898`), en su fork de
DiffSynth-Studio (`RLinf/diffsynth-studio`, commit `2a2e05f`) y en
`examples/embodiment/config/env/wan_libero_spatial.yaml`:

| Punto | Respuesta | Consecuencia para el adaptador |
|---|---|---|
| Ventana nativa | 8 cuadros nuevos por llamada (`chunk: 8`), con 5 de condición (`condition_frame_length: 5`, `num_frames: 13`), a 256×256, 5 pasos de difusión, `cfg_scale=1` y **una sola semilla por batch** | `native_chunk=8`; el batch comparte la semilla (encaja con la re-siembra por llamada de D9) |
| Contexto | El cuadro de anclaje (`input_image`) más los 4 últimos (`input_image4`), y además **las 5 acciones previas**, que se anteponen a las del chunk (`retain_action`) | `VideoContext` guarda cuadros **y** acciones; `_advance_context` desplaza las dos cosas |
| Acciones | 7 dimensiones, **sin normalización** en el código (el DiT tiene `Linear(7, …)`) | `ActionAdapter(mode="identity")`, salvo que WMAP muestre otra cosa |
| Gripper | En el `reset`, las acciones previas van en cero con el gripper en −1 (abierto en LIBERO) | `gripper: identity`; el contexto inicial usa −1 |
| Instrucción | **No** condiciona al modelo de video (no carga el codificador de texto); solo la usa `TaskEmbedResnetRewModel` | El modelo ignora `instruction`; el clasificador por tarea es opcional |
| Orientación | El código no rota ni voltea; los cuadros de inicio salen de `dataset/traj*.npy` (arrays de objetos con dicts por cuadro; `image` en HWC `uint8`, leídos con `allow_pickle`) | **Fase 6b:** los cuadros de los `traj*.npy` se ven derechos (robot arriba, mesa abajo), como nuestras canónicas (que `vla-env` ya rota 180° desde el simulador): `rotate_180: false`. WMAP-02 lo confirma |
| Clasificador | `ResnetRewModel`: imagen 256×256 en `[-1, 1]`, `float32`; la salida se **redondea** a 0/1. El ambiente de RLinf marca éxito si el máximo del chunk es ≥ 0,9 | `ClassifierSuccessDetector` binario; `threshold` 0,5 o 0,9 dan lo mismo |
| Precisión | El pipeline corre en bf16 con `autocast`; el clasificador en `float32`. flash-attn es **opcional** (si falta, usa `scaled_dot_product_attention`) | En Turing (TITAN RTX), sin bf16 nativo, hay que probar bf16 y, si falla, fp16 |
| Dependencias | El fork de DiffSynth (sin versión publicada) más `modelscope`, `timm`, `einops`, `transformers`, `accelerate`, `peft`, `safetensors`, etc. RLinf fija torch 2.11; con torch 2.6 funciona (job 37586) | **Decidido:** el fork como dependencia git fijada al commit `2a2e05f` en el extra `wan` de `vla_wm`, con sus dependencias listadas; conflicto con `openvla`/`pi0`; venv propio `.venv-wm` |
| Latencia | En una TITAN RTX, bf16, batch 1 (job 37586): carga de 139 s, ~5 s por ventana de 8 cuadros (~0,63 s por cuadro) y pico de 13,5 GiB. En el harness (job 37632): ~6,6 s por ventana con clasificador y pico de 14,63 GiB con batch 2 | `max_batch: 2` provisorio; `timeouts.world_model_s` y `max_batch` se fijan con PERF (fase 7) |

---

## Cómo lo consume Core

Hoy Core solo arma un WorldModel fake (`backend`). Hay que agregar lo siguiente, sin tocar
el protocolo del Learner:

```yaml
# configs/core/wm_libero.yaml
world_model: { address: "ipc:///tmp/vla-wm.ipc" }
timeouts: { environment_s: 30, world_model_s: 600, retries: 1 }
```

- `build_core` arma un `WorldModelClient` si existe el bloque `world_model:`. Si no
  existe, usa el fake como hasta ahora. El bloque necesita el backend `fake` (el
  gateway), y una clave desconocida en `world_model:` o en `timeouts:` es error.
- **En el primer `simulate`, Core pide el `spec`** y verifica, contra cada ambiente
  disponible:
  - que el `action_dim` coincida;
  - que el ambiente tenga todas las cámaras que el world model predice.

  Un desacuerdo es error de config y se repite en cada `simulate` hasta corregirlo.
  **Desvío del borrador** (que validaba al arrancar): los clientes de Core conectan al
  primer uso, así que el orden de arranque de `vla-core`, `vla-env` y `vla-wm` no
  importa. Validar al arrancar habría obligado a levantar los otros procesos antes.
- **`timeouts.world_model_s`** pasa a ser configurable. Los 10 s de hoy sirven para el
  fake, no para un modelo de difusión. Como referencia, el paper de WoVR reporta del orden
  de 23 cuadros por segundo, con un hardware no especificado. Un `simulate` de 16
  secuencias × 10 chunks × 50 acciones son 8000 cuadros: minutos, no segundos. El valor
  se fija midiendo en la fase 7.
- `CoreServer.shutdown()` manda `close` al WorldModel, como ya hace con los ambientes.

**Inicio de la imaginación.** `simulate` acepta una `Observation` o un `(episode_id,
step)`. Con LIBERO, el inicio natural es una observación real de `vla-env`, que ya sale en
convenciones canónicas: `ObservationCodec` la lleva a lo que espera el modelo. WoVR también
trae cuadros de inicio propios (`dataset/traj*.npy`); el adaptador **no** los usa en
`encode`, porque el inicio lo decide el Learner, pero `vla-wm --smoke` puede usarlos para
probar el modelo sin ambiente.

---

## Cómo lo usa el Learner hoy (y su límite)

`RolloutCollector.collect_world_model` **decide toda la secuencia mirando solo la
observación de partida**: llama `policy.act` `horizon` veces sobre la misma entrada y
manda las secuencias juntas a `simulate`. Eso es imaginación en **lazo abierto**:

- **Sirve** para el flujo de hoy (GRPO sobre grupos que parten del mismo estado) y no exige
  cambios para probar el componente de punta a punta.
- **No aprovecha** un world model de video: la política nunca ve los cuadros imaginados,
  así que no puede corregir el rumbo. Con chunks de 50 acciones y episodios de 6 a 11
  chunks, el lazo abierto se aleja mucho de cómo actúa la política en el ambiente.

El lazo cerrado (la política ve cada observación imaginada antes de decidir el chunk
siguiente) necesita poder seguir un rollout desde donde quedó. Las opciones están en
"Decisiones abiertas". Este diseño deja el componente listo para cualquiera de ellas: el
`LatentState` es serializable y autocontenido (D4, D5).

---

## El proceso: CLI `vla-wm`

```bash
uv run vla-wm --config configs/wm/reach.yaml --address tcp://127.0.0.1:5701   # servir
uv run vla-wm --config configs/wm/reach.yaml --smoke 3 --record out/wm        # probar sin Core
UV_PROJECT_ENVIRONMENT=.venv-wm uv run --no-sync \
    vla-wm --config configs/wm/wan_libero_spatial.yaml --address ipc:///tmp/vla-wm.ipc
```

```yaml
# configs/wm/wan_libero_spatial.yaml (resumen; el archivo comenta cada valor)
server: { address: "tcp://127.0.0.1:5701" }
world_model:
  type: wan_libero
  checkpoint: RLinf/RLinf-Wan-LIBERO-Spatial
  device: cuda
  dtype: bfloat16
  gpu_memory_fraction: null       # PERF-03 (fase 7); comparte GPU con el Reward Model
  native_chunk: 8                 # 6a: 8 cuadros nuevos por llamada
  num_inference_steps: 5
  max_steps: 280                  # el mismo límite que vla-env para libero_spatial
  max_batch: 2                    # PERF-01 (fase 7)
  initial_gripper: -1.0           # 6a: acciones previas del inicio con el gripper abierto
  missing_cameras: hold           # la de muñeca se repite
  proprio: hold
  action: { env_action_dim: 7, mode: identity, gripper: identity }   # 6a: sin normalizar
  observation:
    cameras: { observation.images.base_0_rgb: agentview }
    native_size: 256
    canonical_size: 256           # igual que configs/env/libero.yaml
    rotate_180: false             # WMAP-02 lo confirma
    all_cameras: [observation.images.base_0_rgb, observation.images.left_wrist_0_rgb]
  success: { type: classifier, weights: resnet_rm.pth, threshold: 0.5 }
  record: { dir: out/wm_videos, fps: 20 }   # opcional
```

`--smoke N` corre N secuencias de acciones fijas (`smoke_action`), con un inicio sintético
o uno de los cuadros de inicio del modelo, y muestra el tiempo por cuadro y por chunk.
Con `--record`, el resultado se puede ver.

---

## Tests

Definidos en [`Test World Model.md`](Test%20World%20Model.md), con sus IDs, criterios y
qué suites pasa cada implementación. En resumen:

| Suite | Qué verifica | Marca |
|---|---|---|
| **WM** (en `vla_common`) | El contrato: `spec`, formas, canónicas, `reward=None`, cortes por éxito y por `max_steps`, validación de acciones, latente intacto y por el wire, reproducibilidad | `fast` (`heavy` para Wan) |
| **VWM** | La base `VideoWorldModel` con un modelo falso determinista: ventanas, relleno, contexto, cortes a mitad de chunk y de ventana, batch, `missing_cameras`, `proprio` | `fast` |
| **ACT**, **OBS**, **SUC**, **WVID** | `ActionAdapter`, `ObservationCodec`, `SuccessDetector` y `RolloutRecorder` | `fast` |
| **WSRV**, **WCLI** | El modelo servido por `vla-wm` y la CLI | `fast` |
| **CWM**, **WCFG** | Core con un WorldModel real: validación antes de `encode`, latente intacto, timeout, `close`, bloque `world_model:` y validación del `spec` | `fast` |
| **WDIST** | Core contra procesos `vla-wm` y `vla-env` reales; en reach, imaginar = actuar | `distributed` |
| **E2E-WM** | El Learner entrena por Core contra `vla-wm reach` | `slow` |
| **LIBWM** | El adaptador de Wan: mapeos en numpy y carga con pesos | `fast` + `heavy` |
| **WMAP** | Fidelidad contra LIBERO: orientación, mejor que no moverse, efecto de las acciones, acuerdo del detector de éxito y deriva | cluster |
| **PERF** | Tiempos, memoria y tamaño del latente, que fijan `world_model_s`, `max_batch` y `gpu_memory_fraction` | cluster |
| **ARCH-WM** | `vla_wm` no importa `vla_core`; `vla_common` y `vla_core` siguen sin `torch` | `fast` |

`FakeWorldModel` (Core) y `ReachWorldModel` (`vla_wm`) pasan la misma suite WM, como el
`FakeEnvironment` y el `ReachEnvironment` pasan la ENV.

---

## Plan por fases

El detalle (archivos, tests, integración verificada y criterio de cierre de cada fase)
está en [`World Model Implementation Plan.md`](World%20Model%20Implementation%20Plan.md).

| Fase | Entrega | Cierre |
|---|---|---|
| 1 | Contrato en `vla_common` (D1, D3, D4) y suite WM extendida. Core reexporta y su `FakeWorldModel` pasa la suite | `fast` + `slow` |
| 2 | Paquete `vla_wm`: servidor, factory, CLI, `ReachWorldModel` y configs | `fast` |
| 3 | Core con `world_model:` y `timeouts.world_model_s`, validación del `spec`, `close` al salir | `fast` + `distributed` |
| 4 | Learner → Core → `vla-wm reach` de punta a punta (E2E-WM) | `slow` |
| 5 | Base de video: `VideoWorldModel`, `ActionAdapter`, `ObservationCodec`, `SuccessDetector` y `RolloutRecorder` | `fast` |
| 6 | Adaptador `wan_libero`, precedido de un reconocimiento del código de RLinf; chequeo en el cluster | `fast` + `heavy` + cluster |
| 7 | Fidelidad WMAP contra LIBERO y tiempos PERF, que fijan `world_model_s`, `max_batch` y `gpu_memory_fraction` | cluster |

---

## Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| El código de Wan/RLinf no es instalable como dependencia limpia | Extra `wan` en un venv propio; si hace falta, se vendoriza solo la inferencia (sin el entrenamiento de RLinf), respetando la licencia Apache-2.0 |
| Un `simulate` real tarda minutos y vence el timeout | `timeouts.world_model_s` configurable; `max_batch`; la fase 7 mide y fija el valor |
| WM y Reward Model no caben juntos en una GPU | `gpu_memory_fraction` por proceso (`Architecture.md`); si no alcanza, el Reward Model va a otra GPU sin cambiar interfaces |
| Cuadros imaginados con otra orientación, escala o cámara que los reales: la política y el Reward Model ven otra cosa | `ObservationCodec` con la rotación explícita y la suite WMAP como requisito de cierre (como MAP-04 en el Environment) |
| Acciones mal normalizadas: el modelo imagina movimientos que no corresponden | `ActionAdapter` probado en numpy (LIBWM) y WMAP con acciones reales del dataset |
| El detector de éxito se equivoca en cuadros imaginados (falsos positivos cortan episodios) | WMAP mide el acuerdo con `info["success"]` del simulador; el `threshold` es configurable |
| Deriva en horizontes largos (los cuadros se degradan después de muchos chunks) | WMAP mide la calidad por paso; `max_steps` del WM puede ser menor que el del ambiente |
| El lazo abierto del Learner hace que el modelo aporte poco | Es una limitación conocida; se decide aparte (ver "Decisiones abiertas") |

---

## Decisiones abiertas

- ~~**Imaginación en lazo cerrado.**~~ **Resuelto (plan de LaST-R1, fase 4):** una variante
  batcheada de la opción 2. `WorldModel.rollout_step(latents, chunks)` avanza **un chunk desde
  cada latente** y devuelve `(StepResult, LatentState)`; Core lo expone como
  `simulate_step(observations, latents, actions, with_reward)`. La opción 2 tal como estaba
  (un latente de partida por `simulate`) no alcanzaba: en un grupo GRPO cada secuencia
  diverge desde el primer chunk, así que hace falta un paso sobre latentes distintos en un
  solo lote. Core sigue sin estado del WorldModel (el latente viaja con el Learner), el
  latente lleva `info["step"]` y `info["done"]`, y encadenar pasos equivale a `rollout`
  (WM-14, salvo el ruido por llamada de los modelos de video). Suites WM-14…18, CORE-06/07,
  SIMS. Las opciones que se habían considerado:
  1. **Sin cambiar el protocolo:** el Learner encadena `simulate` de un chunk, partiendo
     de la última observación predicha. Pierde el contexto de varios cuadros del modelo,
     porque cada `encode` arranca de una sola imagen.
  2. **Agregar a `simulate` un inicio de tipo "latente devuelto":** `rollout` devuelve el
     latente final de cada secuencia y `simulate` lo acepta como `start`.
  3. **Episodios imaginados con estado en Core** (`wm_reset`/`wm_step`, espejo de
     `reset`/`step`).

  Recomendación: **la 2**. Es aditiva y deja a Core sin estado del WorldModel. Toca el
  protocolo, así que, según `CLAUDE.md`, exige actualizar `CoreClient` y la suite CORE.
- **Semilla en `simulate`.** Agregarla (opcional) haría reproducible cada llamada y no solo
  la corrida (D9). Es un cambio de protocolo; se decide junto con el lazo cerrado.
- ~~**Detector de éxito como Reward Model.**~~ **Resuelto:** `ScoreItem` lleva `info` y
  `SuccessRewardModel` puntúa con `info["success"]`, que pone el `SuccessDetector` del
  modelo (ver `Core Design.md`).
- **`libero_10`.** WoVR no lo cubre. Si hace falta, se agrega el adaptador de VLA-RFT.

---

## Cambios en otros documentos (al implementar)

- `Architecture.md`: el WorldModel tiene paquete y proceso propios (`vla-wm`), y su
  contrato vive en `vla_common`. Se mantiene "se entrena fuera del harness".
- `core/Core Design.md`:
  - `WorldModel` con `spec` y `close`;
  - `LatentState` con `extras`/`info`;
  - bloque `world_model:` y `timeouts.world_model_s`;
  - la suite WM pasa a `vla_common` (excepción, como la ENV).
- `core/Test Core.md`: la suite WM se mueve y se extiende.
- `world-model/README.md`: deja de decir "fuera de alcance".
- `CLAUDE.md`:
  - `packages/vla_wm` en la estructura;
  - el componente en "Estado del proyecto";
  - la marca de "fuera de alcance".

---

## Referencias

- WoVR: *World Models as Reliable Simulators for Post-Training VLA Policies with RL*,
  [arXiv:2602.13977](https://arxiv.org/abs/2602.13977).
- RLinf, "RL with Wan World Model":
  [documentación](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/wan.html)
  y pesos [`RLinf/RLinf-Wan-LIBERO-Spatial`](https://huggingface.co/RLinf/RLinf-Wan-LIBERO-Spatial).
- VLA-RFT: [arXiv:2510.00406](https://arxiv.org/abs/2510.00406),
  [código](https://github.com/OpenHelix-Team/VLA-RFT) y
  [pesos](https://huggingface.co/VLA-RFT).
