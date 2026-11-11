# World Model Architecture

Detalle de **cada clase** del componente WorldModel: qué responsabilidad tiene, qué datos
guarda, qué métodos expone, con quién colabora y qué errores levanta. El *por qué* de cada
decisión está en [`World Model Design.md`](World%20Model%20Design.md); las referencias
`D1`…`D9` apuntan a su tabla de decisiones.

Las firmas son la especificación a implementar, igual que en `Core Design.md` y
`Learner Design.md`. Si al implementar hace falta desviarse, se actualiza este documento
en el mismo cambio.

---

## Mapa de módulos

```
packages/vla_common/src/vla_common/
  world_model.py                 # contrato: WorldModelSpec, LatentState, WorldModel,
                                 # check_action_sequences, wire del spec y del latente,
                                 # handle_world_model
  testing/contracts/
    world_model_contract.py      # suite WM (se mueve desde vla_core y se extiende)

packages/vla_core/src/vla_core/
  world_model.py                 # WorldModelClient (+ reexporta el contrato)
  builder.py                     # build_world_model_client, timeouts.world_model_s
  world_model.py                 # WorldModelClient, validate_world_model_spec
  testing/fakes.py               # FakeWorldModel (gana spec)

packages/vla_wm/                 # paquete nuevo; NO depende de vla_core
  pyproject.toml                 # base: vla-common, pyzmq, numpy, pyyaml
                                 # extra wan: torch, el fork de DiffSynth de RLinf (git, fijado), imageio
                                 # grupo dev: pytest y vla-core (los tests heavy corren en .venv-wm)
  src/vla_wm/
    server.py                    # WorldModelServer
    factory.py                   # build_world_model, WORLD_MODEL_TYPES
    cli.py                       # main (vla-wm), run_smoke
    reach.py                     # ReachWorldModel (referencia, sin GPU)
    video_model.py               # VideoWorldModel, VideoContext, SequenceState
    actions.py                   # ActionStats, ActionAdapter
    observations.py              # ObservationCodec
    success.py                   # SuccessDetector, ClassifierSuccessDetector, NullSuccessDetector
    video.py                     # RolloutRecorder
    wan.py                       # WanLiberoWorldModel (extra wan; import perezoso)
    testing/                     # FakeVideoWorldModel, ScriptedSuccessDetector, SlowWorldModel
  tests/                         # incluye test_wm_from_config.py (heavy, por VLA_WM_CONFIG)
configs/wm/                      # reach.yaml, wan_libero_{spatial,object,goal}.yaml
configs/core/wm_reach.yaml       # Core + vla-wm reach
configs/core/wm_libero.yaml      # Core + vla-env LIBERO + vla-wm Wan
scripts/check_wm_vs_env.py       # suite WMAP y PERF-02 (fidelidad contra LIBERO, por Core)
scripts/perf_wm.py               # PERF-01/03/04 (tiempos, memoria y latente, en proceso)
slurm/wm_libero_check.sbatch     # smoke + LIBWM heavy en el cluster (fase 6)
slurm/wm_libero_fidelity.sbatch  # WMAP y PERF en el cluster (fase 7)
```

**Reglas de dependencia** (las verifica ARCH-WM):

- `vla_common.world_model` no importa `torch` ni `zmq`.
- `vla_wm` importa `vla_common`, nunca `vla_core` ni `vla_learner`.
- `vla_wm.wan` es el único módulo que importa `torch` y el código de Wan, y lo hace dentro
  de funciones, para que `import vla_wm` funcione sin el extra `wan`.

---

## Diagrama de clases

```mermaid
classDiagram
    class WorldModel {
        <<abstract>>
        +spec WorldModelSpec
        +encode(observation) LatentState
        +rollout(latent, action_sequences) list~list~StepResult~~
        +close()
    }
    class WorldModelSpec {
        +action_dim int
        +cameras list~str~
        +max_steps int
        +native_chunk int
        +image_size int
    }
    class LatentState {
        +values Array
        +extras dict~str, Array~
        +info dict~str, Any~
    }
    class WorldModelClient
    class FakeWorldModel
    class ReachWorldModel
    class VideoWorldModel {
        <<abstract>>
        #_load()
        #_encode_context(frames, observation) VideoContext
        #_predict_window(contexts, actions) Array
        #_advance_context(context, frames, actions) VideoContext
    }
    class WanLiberoWorldModel
    class ActionAdapter
    class ObservationCodec
    class SuccessDetector {
        <<abstract>>
        +probability(frames, instructions) Array
    }
    class ClassifierSuccessDetector
    class NullSuccessDetector
    class RolloutRecorder
    class WorldModelServer

    WorldModel <|-- WorldModelClient
    WorldModel <|-- FakeWorldModel
    WorldModel <|-- ReachWorldModel
    WorldModel <|-- VideoWorldModel
    VideoWorldModel <|-- WanLiberoWorldModel
    VideoWorldModel --> ActionAdapter
    VideoWorldModel --> ObservationCodec
    VideoWorldModel --> SuccessDetector
    VideoWorldModel --> RolloutRecorder
    SuccessDetector <|-- ClassifierSuccessDetector
    SuccessDetector <|-- NullSuccessDetector
    WorldModelServer --> WorldModel
    WorldModel ..> WorldModelSpec
    WorldModel ..> LatentState
```

---

## 1. Contrato — `vla_common/world_model.py`

### `WorldModelSpec` (dataclass)

**Responsabilidad:** lo que un world model declara de sí mismo, para que Core valide la
configuración antes de mandar trabajo (D3). Es el análogo de `EnvSpec`.

| Campo | Tipo | Significado |
|---|---|---|
| `action_dim` | `int` | Dimensión de cada acción **en unidades del ambiente** (no la nativa del modelo). En LIBERO, 7. |
| `cameras` | `list[str]` | Nombres canónicos de las cámaras que trae cada observación predicha. Incluye las que se repiten con `missing_cameras: hold`. |
| `max_steps` | `int` | Acciones de bajo nivel desde el inicio antes de `truncated=True`. |
| `native_chunk` | `int` | Acciones por ventana nativa del modelo. `1` en modelos sin ventanas (reach). Es informativo: las secuencias aceptan chunks de cualquier largo. |
| `image_size` | `int` | Lado de las imágenes canónicas que devuelve (cuadradas). |

**Validación en `__post_init__`:** todos los enteros deben ser `> 0` y `cameras` no puede
tener nombres repetidos; si no, `ValueError`.

### `LatentState` (dataclass)

**Responsabilidad:** el contexto opaco desde el que el modelo puede seguir imaginando.
Core lo transporta sin mirarlo (D4, D5).

| Campo | Tipo | Significado |
|---|---|---|
| `values` | `Array` | El latente principal. En reach, `[pos, goal]`. En Wan, las latentes del VAE de los cuadros de contexto. |
| `extras` | `dict[str, Array]` | Arrays adicionales del modelo; por ejemplo, el `proprio` y las imágenes canónicas del inicio, que hacen falta para `missing_cameras: hold` y `proprio: hold`. Vacío por defecto. |
| `info` | `dict[str, Any]` | Metadatos serializables por msgpack: la `instruction`, el paso de bajo nivel en que está (`step`) y el `type` del modelo que lo creó. Vacío por defecto. |

**Regla:** un latente creado por un modelo de un tipo no se acepta en otro.
`VideoWorldModel.rollout` compara `info["type"]` y levanta `ValueError` si no coincide.

### `WorldModel` (ABC)

**Responsabilidad:** la interfaz que consume Core. La implementan el cliente de red, el
fake de Core y todo modelo de `vla_wm`.

| Miembro | Firma | Contrato |
|---|---|---|
| `spec` | `@property @abstractmethod spec -> WorldModelSpec` | Constante durante la vida del objeto. |
| `encode` | `@abstractmethod encode(observation: Observation) -> LatentState` | No modifica la observación. Una observación sin alguna de las cámaras de entrada del modelo es `ValueError`. |
| `rollout` | `@abstractmethod rollout(latent: LatentState, action_sequences: list[list[ActionChunk]]) -> list[list[StepResult]]` | Devuelve una lista por secuencia y un `StepResult` por chunk, con `reward=None`. Una secuencia se corta en el paso que termina o trunca, así que puede tener menos pasos que chunks. Valida todas las acciones con `check_action_sequences` **antes** de predecir. No modifica `latent`. |
| `close` | `close() -> None` | Libera recursos (GPU, archivos de video abiertos). Idempotente. Por defecto no hace nada. |

### `check_action_sequences(action_sequences, action_dim) -> None`

Única definición de la regla de forma para el WorldModel; reutiliza `check_action_chunk`
del Environment. Levanta `ValueError` si:

- la lista de secuencias está vacía;
- alguna secuencia está vacía;
- algún chunk no cumple `check_action_chunk`.

Indica en el mensaje qué secuencia y qué chunk fallaron. La usan `VideoWorldModel`,
`ReachWorldModel` y Core (`Core.simulate`, antes de llamar al WorldModel).

### Funciones de wire

- **`spec_to_wire(spec) -> dict` y `spec_from_wire(data) -> WorldModelSpec`:** solo tipos
  de msgpack.
- **`latent_to_wire(latent) -> dict` y `latent_from_wire(data) -> LatentState`:**
  - `values` y `extras` viajan como arrays de `vla_common.serialization`, sin pickle;
  - `info` va tal cual en el encabezado;
  - `latent_from_wire` acepta el formato viejo (solo `values`), para compatibilidad con
    servidores de prueba existentes.

### `handle_world_model(request, model) -> dict`

**Responsabilidad:** la única definición del protocolo del lado servidor. La usan el
`WorldModelServer` de `vla_wm` y los servidores de prueba de Core.

| `call` | Hace | Devuelve |
|---|---|---|
| `spec` | `model.spec` | `{"spec": spec_to_wire(...)}` |
| `encode` | `model.encode(observation_from_wire(...))` | `{"latent": latent_to_wire(...)}` |
| `rollout` | Convierte latente y chunks, llama `model.rollout` | `{"sequences": [[step_result_to_wire(r), ...], ...]}` |
| `close` | `model.close()` | `{}` |

Una llamada desconocida es `ValueError`. Las excepciones no se atrapan aquí: las convierte
en `{"ok": False, "error": ...}` el servidor que la usa.

### `WorldModelContract` — `vla_common/testing/contracts/world_model_contract.py`

**Responsabilidad:** la suite WM, una clase base de pytest que cada implementación hereda
entregando tres fixtures:

| Fixture | Qué entrega |
|---|---|
| `make_world_model` | Una fábrica `make_world_model(max_steps=None, always_success=False) -> WorldModel`. `always_success=True` construye el modelo con el umbral del detector en `0.0`, así la terminación se puede probar en cualquier modelo sin saltar tests. Los modelos con pesos reutilizan los ya cargados. |
| `sample_observation` | Una observación válida para él. |
| `sample_chunk` | Un chunk válido. |

**Tests:** WM-01 a WM-13, definidos en [`Test World Model.md`](Test%20World%20Model.md).

---

## 2. Lado Core — `vla_core`

### `WorldModelClient` — `vla_core/world_model.py`

**Responsabilidad:** el `DEALER` de Core hacia `vla-wm`. Implementa `WorldModel` hablando
el protocolo por `RpcChannel` (timeout, reintentos y reconexión ya existentes).

| Miembro | Comportamiento |
|---|---|
| `__init__(address, timeout_s=10.0, retries=1)` | Abre el `RpcChannel`. No contacta al servidor. |
| `spec` | Pide `spec` en el primer acceso y lo guarda en caché. |
| `encode`, `rollout` | Como hoy, con el wire extendido del latente. |
| `close()` | Manda `close` (best-effort: un timeout no se propaga) y cierra el canal. |

**Errores:** `DownstreamTimeout` si se agotan el timeout y los reintentos. Un `ok: False`
del servidor llega como el error de dominio que ya traduce `RpcChannel`.

El módulo reexporta `WorldModel`, `LatentState`, `WorldModelSpec` y `handle_world_model`
desde `vla_common`, para que el código existente de Core que los importa de
`vla_core.world_model` no cambie (D1).

### `build_world_model_client(config, timeouts) -> WorldModelClient` — `vla_core/builder.py`

**Responsabilidad:** armar el cliente del WorldModel desde el bloque `world_model:`.

- Devuelve un `WorldModelClient` con `timeouts.world_model_s` (por defecto 10) y
  `timeouts.retries` (por defecto 1; la misma clave vale para los ambientes).
- Conecta perezosamente: no contacta al proceso hasta el primer `simulate`.
- **Una clave desconocida en el bloque, o la falta de `address`,** es `ValueError`.
- `build_core` la llama solo si existe el bloque; sin él, Core usa el `FakeWorldModel`.
  `build_core` también valida las claves de `timeouts:` (`environment_s`,
  `world_model_s`, `retries`) y rechaza `world_model:` con el backend `static`.

### `validate_world_model_spec(wm_spec, env_specs) -> None` — `vla_core/world_model.py`

**Responsabilidad:** detectar una combinación de ambiente y world model que no calza.
Recibe `env_specs: dict[str, EnvSpec]` y levanta `ValueError` con el detalle si, para
algún ambiente:

- `wm_spec.action_dim` es distinto de su `action_dim`;
- alguna de `wm_spec.cameras` no está entre sus cámaras.

Sin ambientes no hay nada que comparar. La llama `Core` en el primer `simulate` (ver
abajo); vive junto al cliente porque es una regla del WorldModel, no de la config.

### `FakeWorldModel` — `vla_core/testing/fakes.py`

Sin cambios de dinámica. Gana `spec`
(`action_dim=2`, `cameras` del fake, `max_steps=MAX_STEPS`, `native_chunk=1`) y pasa la
suite WM extendida.

### `Core.simulate` y `CoreServer.shutdown`

- **`Core.simulate`** no cambia de forma:
  - en el primer llamado, `_validar_world_model` compara el `spec` del WorldModel con
    el de cada ambiente registrado y disponible (`validate_world_model_spec`); si
    coinciden no se vuelve a mirar, y si no, el error se repite hasta corregir la config;
  - llama `check_action_sequences` con el `spec.action_dim` del WorldModel antes de
    `encode`, para que una secuencia mal formada falle sin gastar GPU.
- **`Core.close()`** (lo llama `CoreServer.shutdown()`) cierra el WorldModel, además de
  los ambientes.

---

## 3. Proceso — `vla_wm`

### `WorldModelServer` — `vla_wm/server.py`

**Responsabilidad:** exponer un `WorldModel` en un socket `ROUTER`. Es el gemelo de
`EnvironmentServer`.

| Miembro | Comportamiento |
|---|---|
| `__init__(model: WorldModel, address: str = "tcp://127.0.0.1:0")` | Guarda el modelo y la dirección. |
| `start() -> str` | Hace bind, arranca el hilo de servicio y devuelve la dirección real (resuelve el puerto `0`). |
| `_serve()` | Recibe `[identity, payload]`, decodifica con `serialization`, llama `handle_world_model` y responde `{"ok": True, ...}`. Ante una excepción responde `{"ok": False, "error": "<Tipo>: <mensaje>"}` y **sigue atendiendo**. Atiende un pedido a la vez, porque la GPU es una. |
| `stop()` | Detiene el hilo, cierra el socket y llama `model.close()`. |
| `__enter__` / `__exit__` | Para los tests. |

### `build_world_model(config) -> WorldModel` — `vla_wm/factory.py`

**Responsabilidad:** traducir el bloque `world_model:` del YAML a un objeto armado.

- **`WORLD_MODEL_TYPES: dict[str, str]`:** tabla `type` → `"modulo:Clase"`
  (`reach` → `vla_wm.reach:ReachWorldModel`, `wan_libero` → `vla_wm.wan:WanLiberoWorldModel`).
  El import es perezoso: pedir `wan_libero` sin el extra da un error que dice qué extra
  instalar.
- **Piezas de un modelo de video** (subclases de `VideoWorldModel`), desde sub-bloques:
  - `action: {env_action_dim, native_dim, mode, stats, gripper, select}` →
    `ActionAdapter`; `stats` es una ruta (`.npz`/`.json`) o un dict con los arrays;
  - `observation: {cameras, native_size, canonical_size, rotate_180, all_cameras}` →
    `ObservationCodec`;
  - `success: {type, threshold}` → `SuccessDetector` (`null` en la fase 5;
    `classifier` llega con Wan).
- **`record:`** (un directorio o `{dir, fps}`) asigna un `RolloutRecorder`. Solo en
  modelos de video: en `reach`, que no tiene cuadros que mirar, es `ValueError`.
- **Validación:** un `type` desconocido o una clave que el modelo no acepta es `ValueError`
  con la lista válida.
- **`fake_video`** (`vla_wm.testing.fake_video:FakeVideoWorldModel`) también es un `type`:
  sirve para probar la CLI y los videos sin pesos (`configs/wm/fake_video.yaml`).
- **Claves globales** (llegan con los modelos con pesos, fases 5 y 6): aplica `seed`,
  `device` y `gpu_memory_fraction`. Esta última llama
  `torch.cuda.set_per_process_memory_fraction` solo si el modelo usa torch.
- **Implementado (fase 2):** `WORLD_MODEL_TYPES` con `reach`; un bloque sin `type` o con
  un `type` desconocido es `ValueError` con los disponibles; las claves se validan contra
  la firma del constructor antes de construir (`smoke_action` es de la CLI y se ignora).

### `cli.py` — `main(argv=None) -> int` y `run_smoke(model, sequences, action=None) -> SmokeReport`

**Responsabilidad:** el punto de entrada `vla-wm` (`[project.scripts]`).

| Opción | Efecto |
|---|---|
| `--config PATH` | Obligatoria. YAML con `server`, `seed`, `device` y `world_model`. |
| `--address ADDR` | Pisa `server.address`. |
| `--smoke N` | No abre socket: corre `run_smoke` y sale con 0. Un modelo que no cumple lo mínimo del contrato, o una config inválida, levanta `ValueError` con el motivo (como `vla-env`). |
| `--record DIR` | Activa o pisa `world_model.record.dir` (`world_model_config(config, record)`), en los dos modos. Solo modelos de video. |
| `--start PATH` | Inicio del smoke desde un `.npy` de cuadros (fase 6, para Wan). |

**`run_smoke`:**

1. arma un inicio: con `--start PATH` usa un `.npy` de cuadros (los de WoVR sirven); si
   no, usa `model.smoke_start() -> Observation` (protocolo `SmokeTestable`; un modelo sin
   él no admite `--smoke`). Todo modelo de `vla_wm` lo implementa:
   `ReachWorldModel` da una posición y meta fijas, `VideoWorldModel` da por defecto una
   imagen gris y `WanLiberoWorldModel` lo redefine con un cuadro de su checkpoint. Lo usan
   también `test_wm_from_config.py` y `smoke_action` (de la config) como acción de prueba;
2. corre `encode` y `rollout` de N secuencias con `smoke_action` repetida hasta `max_steps`;
3. verifica la suite mínima (formas, canónicas, `reward=None`);
4. imprime los tiempos de `encode`, de cada ventana y del rollout completo.

`SmokeReport` es una dataclass con `spec`, `sequences`, `steps`, `frames` (acciones de bajo
nivel imaginadas), `seconds_encode`, `seconds_rollout` y la propiedad `frames_per_second`.
Los videos del smoke quedan en `model.recorder.saved`.

### `ReachWorldModel` — `vla_wm/reach.py`

**Responsabilidad:**

- modelo de referencia, sin dependencias ni GPU;
- plantilla de adaptador;
- base de las suites WSRV, WCLI y WCFG;
- el modelo que usa la E2E-WM.

Reproduce exactamente la dinámica de `ReachEnvironment` (mismos `BOUND`, `THRESHOLD` y
`MAX_STEPS`), así que en E2E-WM imaginar y actuar coinciden.

| Miembro | Comportamiento |
|---|---|
| `__init__(max_steps=20, threshold=THRESHOLD)` | Sin pesos. `threshold=inf` hace que toda acción cuente como éxito: es lo que usa la fábrica de la suite para `always_success`. |
| `smoke_start(seed=0)` | El mismo inicio que `ReachEnvironment.reset(seed=seed)`. |
| `spec` | `action_dim=2`, las cámaras de reach, `native_chunk=1`. |
| `encode` | `values = proprio = [pos, goal]`; `info = {"type": "reach", "step": 0, "instruction": ...}`. Sin la cámara `front` o con un `proprio` de otra forma, `ValueError`. |
| `rollout` | Integra cada acción, corta cuando la distancia es **menor** que el umbral (`terminated`, `info["success"]=True`) o al llegar a `max_steps` acciones contadas desde `info["step"]` (`truncated`), a mitad de chunk si hace falta. Arma la observación con el mismo render que `ReachEnvironment`. REACH-WM-01 lo compara paso a paso con el ambiente real. |

No hereda de `VideoWorldModel`: su estado es exacto y no tiene cuadros que predecir.

### `VideoWorldModel` (ABC) — `vla_wm/video_model.py`

**Responsabilidad:** todo lo común a un world model de video (D6). Implementa
`spec`, `encode`, `rollout` y `close`, y deja a la subclase cuatro ganchos. Es el
equivalente de `GymEnvironment`.

**Constructor:**

```python
def __init__(self, *, action_adapter: ActionAdapter, codec: ObservationCodec,
             success: SuccessDetector, max_steps: int, native_chunk: int,
             max_batch: int = 8, missing_cameras: Literal["hold", "drop"] = "hold",
             proprio: Literal["hold", "zeros"] = "hold",
             recorder: RolloutRecorder | None = None, seed: int = 0) -> None
```

`proprio="predicted"` no existe todavía: llega con un modelo que prediga el estado.
`TYPE: ClassVar[str]` identifica al adaptador en `latent.info["type"]`.

Llama `self._load()` al final, para que los pesos se carguen al construir y no en el
primer pedido (lección del job 35608 en LIBERO: un trabajo lento dentro de un pedido vence
el timeout de Core).

**Métodos públicos (implementados en la base):**

| Método | Comportamiento |
|---|---|
| `spec` | Arma el `WorldModelSpec` a partir de `action_adapter.env_action_dim`, de `codec.output_cameras(missing_cameras)` y de los parámetros. |
| `encode(observation)` | Valida las cámaras de entrada y pasa las imágenes a cuadros nativos (`codec.to_native`). Llama `_encode_context`. El latente lleva en `extras` el contexto (`ctx.<clave>`), los cuadros nativos del inicio (`start_frames`, para el video), el `proprio` del inicio (`start_proprio`) y, con `hold`, las imágenes canónicas de las cámaras que el modelo no predice (`start_images.<cámara>`); en `info`, `type`, `step=0`, `instruction` y la meta del contexto (`ctx.<clave>`). `values` es un marcador. |
| `rollout(latent, action_sequences)` | El algoritmo de "Ventanas y chunks" del diseño; ver el detalle abajo. |
| `close()` | Cierra el `recorder` y llama `_unload()`. |

**Algoritmo de `rollout`:**

1. `check_action_sequences(action_sequences, spec.action_dim)` y comprobación de
   `latent.info["type"]`.
2. Crea un `SequenceState` por secuencia, con su copia del contexto.
3. Para cada índice de chunk `k`, toma las secuencias **vivas** que tienen chunk `k` y las
   procesa en lotes de `max_batch`:
   1. `ActionAdapter.to_native` sobre el chunk, que se parte en ventanas de
      `native_chunk` (la última ventana se rellena repitiendo la última acción).
   2. Por cada ventana: `_predict_window(contexts, actions)` devuelve los cuadros
      `[B, native_chunk, V, H, W, 3]` (`V` vistas, las de `codec.cameras`); los cuadros
      de relleno se descartan.
   3. Por cada cuadro y en orden, `success.probability`:
      - si supera el umbral, la secuencia termina en esa acción;
      - si `step` llega a `max_steps`, se trunca;
      - en ambos casos se descartan los cuadros siguientes.
   4. `_advance_context` con los cuadros válidos y las acciones nativas que los produjeron (sin las de relleno).
   5. Al terminar el chunk (o al cortarse), arma el `StepResult` del chunk con
      `codec.to_images` sobre el último cuadro válido, más el `proprio` (`hold` o
      `zeros`) y la `instruction`; `info` lleva `success`, `wm_steps`,
      `proprio_predicted=False` y `predicted_cameras`.
4. El `recorder` recibe cada cuadro y cierra el video de cada secuencia con su resultado.

**Ganchos que implementa la subclase:**

| Gancho | Firma | Contrato |
|---|---|---|
| `_load` | `_load() -> None` | Carga pesos y piezas en `device`. Una sola vez. |
| `_encode_context` | `_encode_context(frames: Array, observation: Observation) -> VideoContext` | `frames`: `[T, V, H, W, 3]` `uint8` nativos del inicio (`T=1` si la observación trae un solo instante). Devuelve el contexto que el modelo necesita para predecir. |
| `_predict_window` | `_predict_window(contexts: list[VideoContext], actions: Array) -> Array` | `actions`: `[B, native_chunk, native_dim]` ya adaptadas. Devuelve `[B, native_chunk, V, H, W, 3]` `uint8` (la base verifica forma y dtype). Usa el generador de la base (`self._rng`) para que sea reproducible. |
| `_advance_context` | `_advance_context(context: VideoContext, frames: Array, actions: Array) -> VideoContext` | Incorpora al contexto los cuadros válidos (`[n, V, H, W, 3]`) y las acciones nativas que los produjeron (`[n, native_dim]`). En Wan: mantiene el cuadro y la acción de anclaje y desplaza los 4 últimos cuadros y acciones. **Desvío (fase 6b):** el borrador recibía solo los cuadros, pero Wan condiciona también con las 5 acciones previas (reconocimiento 6a); VWM-03 verifica que lleguen las válidas, sin las de relleno. |
| `_unload` | `_unload() -> None` | Opcional: libera la GPU. |

**Tipos auxiliares (dataclasses del módulo):**

- **`VideoContext`:** `arrays: dict[str, Array]` y `meta: dict[str, Any]`. Es el contenido
  propio del modelo y viaja en `LatentState.extras` e `info` con el prefijo `ctx.`.
- **`SequenceState`:** el estado de una secuencia durante el rollout (`context`, `step`,
  `done`, `last_frame`). No sale del proceso.

**Semilla (D9):** `self._rng = np.random.default_rng(seed)` se re-siembra en cada `rollout`
con `seed + n_llamadas`, así que una corrida completa es reproducible.

### `ActionStats` y `ActionAdapter` — `vla_wm/actions.py`

**Responsabilidad:** llevar acciones en unidades del ambiente a la entrada del modelo. Es
lo único que sabe cómo las quiere el modelo.

`ActionStats` (dataclass) contiene `mean: Array`, `std: Array`, `low: Array` y
`high: Array`, todos opcionales, según el modo. `ActionStats.load(path)` lee `.npz` o
`.json`.

| Miembro | Comportamiento |
|---|---|
| `__init__(env_action_dim, *, native_dim=None, mode="identity", stats=None, gripper="identity", select=None)` | `select` reordena o recorta dimensiones (y fija `native_dim`). `gripper` convierte la convención de LIBERO (−1 abierto, 1 cerrado): `libero_to_01` la lleva a `[0, 1]` y `flip` le cambia el signo. `min_max` lleva `[low, high]` a `[-1, 1]`. |
| `to_native(chunk: ActionChunk) -> Array` | `[len(chunk), native_dim]` `float32`. Aplica `select`, `gripper` y la normalización, en ese orden. |
| `env_action_dim` | Lo que se publica en `spec.action_dim`. |

**Errores:** si los `stats` no tienen las dimensiones de `native_dim`, `ValueError` al
construir, no al predecir.

### `ObservationCodec` — `vla_wm/observations.py`

**Responsabilidad:** traducir imágenes entre la convención canónica del harness y los
cuadros nativos del modelo. El reescalado es por vecino más cercano (sin dependencias).

| Miembro | Comportamiento |
|---|---|
| `__init__(cameras: dict[str, str], *, native_size: int, canonical_size: int, rotate_180: bool, all_cameras: list[str])` | `cameras`: nombre canónico → vista del modelo. `all_cameras`: las que tiene el ambiente, para saber cuáles faltan. |
| `to_native(observation) -> Array` | `[V, native_size, native_size, 3]` `uint8`: por cada vista del modelo, CHW `float32` → HWC `uint8`, rota 180° si `rotate_180` y reescala. Una cámara de entrada que falta es `ValueError`. |
| `to_canonical(frame) -> Array` | Una vista nativa → canónica `float32` CHW a `canonical_size`, deshaciendo la rotación. |
| `to_images(frames, start_images, missing_cameras) -> dict[str, Array]` | `[V, H, W, 3]` → las imágenes canónicas de `output_cameras`; con `hold`, las que el modelo no predice salen de `start_images`. El `proprio` y la `instruction` los agrega `VideoWorldModel`. |
| `output_cameras(missing_cameras) -> list[str]` y `missing` | Las cámaras que publica el `spec`, y las que el modelo no predice. |

`rotate_180` existe por la misma razón que MAP-04 en LIBERO: el dataset y el simulador
difieren en 180°, y el world model pudo entrenarse con cualquiera de los dos. La suite
WMAP fija el valor correcto.

### `SuccessDetector` y sus implementaciones — `vla_wm/success.py`

**`SuccessDetector` (ABC):**

- **Responsabilidad:** decidir el éxito sobre cuadros predichos (D8).
- **`probability(frames: Array, instructions: list[str]) -> Array`:** recibe `frames`
  `[B, V, H, W, 3]` `uint8` nativos y devuelve `[B]` en `[0, 1]`.
- **`threshold: float`** (constructor, por defecto 0,5): el éxito es
  `probability >= threshold` (`is_success`). Con `threshold=0`, todo cuadro es éxito.

**`ClassifierSuccessDetector`:**

- **Qué es:** el clasificador ResNet de WoVR (`resnet_rm.pth`).
- **Constructor:** `__init__(weights: str, threshold=0.5, device=None, task_embedding=False,
  task_suite=None, batch_size=64)`. Con `task_embedding=True` se usa la variante
  condicionada por tarea (`TaskEmbedResnetRewModel` en RLinf), que necesita `task_suite` y
  sí usa `instructions`.
- **Carga:** `load(base_dir=None, device=None)`. Una ruta relativa se busca en `base_dir`
  (el adaptador pasa su checkpoint) y, sin `device` propio, corre en el del modelo. Si
  nadie llamó `load`, la primera `probability` carga en `cuda`.
- **Entrada y salida:** la primera vista de cada cuadro, CHW `float32` en `[-1, 1]` (como
  RLinf); la salida del clasificador ya viene redondeada a 0/1, así que `threshold` 0,5 o
  0,9 dan lo mismo.
- **`from_module(module, ...)`:** el detector sobre un módulo ya armado; SUC-02 lo usa con
  una red de pesos aleatorios en CPU.
- **Dependencias:** importa `torch` y el fork de DiffSynth de forma perezosa; vive detrás
  del extra `wan`. En la fábrica es `success: {type: classifier, weights: resnet_rm.pth}`.

**`NullSuccessDetector`:** siempre devuelve `0`. Es para modelos sin detector: sus
secuencias solo terminan por `max_steps` (salvo con `threshold=0`, que es lo que usa la
fábrica de la suite WM para `always_success`).

### `RolloutRecorder` — `vla_wm/video.py`

**Responsabilidad:** un MP4 por secuencia imaginada, para ver qué imagina el modelo. Sigue
las mismas reglas que `EpisodeRecorder` de `vla_env`: escribe a medida que avanza, no
acumula cuadros y usa `imageio` de forma perezosa. No se comparte código con `vla_env`,
porque `vla_wm` no depende de él.

| Miembro | Comportamiento |
|---|---|
| `__init__(directory, fps=20, writer_factory=imageio_writer)` | `writer_factory` es inyectable para tests sin ffmpeg. |
| `start(call_index, sequence_index, instruction)` | Abre `<dir>/<LLLL>_<SS>_<tarea>.partial.mp4`. |
| `add(sequence_index, views)` | Agrega un cuadro: las vistas nativas `[V, H, W, 3]`, lado a lado. |
| `finish(sequence_index, outcome)` | Renombra a `..._{success,truncated,open}.mp4`. `open` significa que la secuencia de acciones se acabó sin terminar. |
| `close()` | Cierra todo lo abierto como `_incomplete`. `saved` lista los videos terminados. |

`build_recorder(config)` arma el grabador desde `record:` (un directorio o `{dir, fps}`).

### `FakeVideoWorldModel` y `ScriptedSuccessDetector` — `vla_wm/testing/fake_video.py`

Dobles deterministas de la base, sin GPU. Cada cuadro de `FakeVideoWorldModel` es un color
uniforme cuyo rojo es la suma acumulada de la primera dimensión de las acciones; con
`noise > 0`, el verde sale de `self._rng`. Registra `batch_sizes` y `windows` de cada
llamada a `_predict_window` y `loads`. `ScriptedSuccessDetector(red)` da éxito cuando el
rojo llega a `red`: con acciones de valor 1, en la acción número `red`.

### `WanLiberoWorldModel` — `vla_wm/wan.py` (extra `wan`)

**Responsabilidad:** el adaptador de WoVR/RLinf (D7). Hereda de `VideoWorldModel` e
implementa solo los ganchos. Es el **único** módulo que conoce el código de Wan. Reproduce
`WanBackend` de RLinf (`rlinf/envs/sim/world_model/backend/wan.py`, commit `1bf7898`) con
los valores del reconocimiento 6a.

| Miembro | Comportamiento |
|---|---|
| `__init__(checkpoint, *, action_adapter, codec, success, max_steps, native_chunk=8, num_inference_steps=5, max_batch=2, device="cuda", dtype="bfloat16", gpu_memory_fraction=None, initial_gripper=-1.0, missing_cameras="hold", proprio="hold", proprio_dim=8, recorder=None, seed=0)` | `checkpoint`: id de HF (`RLinf/RLinf-Wan-LIBERO-Spatial`) o directorio local con `model-00001.safetensors`, `Wan2.2_VAE.pth` y `dataset/`. Valida al construir: una sola vista, `native_size` 256, `native_chunk` múltiplo de 4 (`num_frames = 5 + native_chunk` tiene que ser 1 + múltiplo de 4 para el VAE de Wan2.2), `dtype` y `gpu_memory_fraction` en (0, 1]. |
| `_load` | `require_wan()` (sin el extra: `ImportError` con el comando de instalación, WCLI-04); baja el checkpoint al caché de HF si hace falta; aplica `gpu_memory_fraction`; arma `WanVideoPipeline` (DiT y VAE en `device`/`dtype`) y lo guarda en una caché por `(checkpoint, device, dtype)` para que la fábrica de la suite no relea 10 GB por test (`release_pipelines()` la vacía); carga el `ClassifierSuccessDetector` resolviendo su ruta contra el checkpoint y en el mismo `device`. |
| `_encode_context` | Contexto inicial (`initial_context`): 5 cuadros (el de la observación repetido; con más de 5, el primero como anclaje y los 4 últimos) y 5 acciones previas en cero con el gripper en `initial_gripper` (−1, abierto en LIBERO), como el `reset` de RLinf. No pasa por el VAE: el pipeline codifica los cuadros de condición en cada llamada. |
| `_predict_window` | Llama al pipeline con `input_image` (anclaje), `input_image4` (los 4 últimos), `action` = las 5 previas seguidas de las `native_chunk` nuevas, `num_frames = 5 + native_chunk`, 256×256, `num_inference_steps`, `cfg_scale=1`, bajo `autocast` en `dtype`. **Una semilla por batch** (el pipeline saca un solo tensor de ruido), tomada de `self._rng`. Devuelve solo los cuadros nuevos (descarta los 5 de condición que regenera el pipeline). |
| `_advance_context` | `advance_context`: mantiene el anclaje (cuadro y acción 0) y desplaza los 4 últimos cuadros y acciones, como `generate` y `_window_actions` de RLinf. Con una ventana cortada entran solo los válidos. |
| `smoke_start()` | El primer cuadro del primer `dataset/traj*.npy` (sin `_kir`) del checkpoint, con su tarea como instrucción; las cámaras que el modelo no predice en gris y el `proprio` en cero (`proprio_dim`). Los `traj*.npy` son arrays de objetos y se leen con `allow_pickle=True`, como en RLinf. |

`torch`, `PIL` y el fork de DiffSynth se importan dentro de los métodos (ARCH-WM-03):
`import vla_wm.wan` funciona sin el extra y LIBWM-03 valida la config sin pesos.

**Desvíos del borrador (fase 6b):**

- `context_frames` no es parámetro: el pipeline codifica exactamente 1 + 4 cuadros de
  condición en 2 latentes (`CONTEXT_FRAMES = 5`).
- `device`, `dtype` y `gpu_memory_fraction` son claves del bloque `world_model:` (las del
  modelo con pesos), no globales del YAML.
- `--start PATH` de la CLI no se implementó: `smoke_start()` ya toma un inicio del
  checkpoint.
- `run_smoke` manda chunks de `native_chunk` acciones (antes, de una acción): con Wan, un
  chunk de una acción costaría una ventana de 8 cuadros por acción.

**Lo que fija WMAP (fase 7):** `rotate_180: false` (los `traj*.npy` se ven derechos, como
nuestras canónicas; WMAP-02 lo confirma), y `max_batch` y `gpu_memory_fraction` (PERF).

---

## 4. Secuencias

### `simulate` de punta a punta

```mermaid
sequenceDiagram
    participant L as Learner
    participant C as Core
    participant W as vla-wm
    participant R as Reward Model
    L->>C: simulate(start, sequences, with_reward=True)
    C->>C: resolver start (obs o episode_id+step)
    C->>C: check_action_sequences(spec.action_dim)
    C->>W: encode(observation)
    W-->>C: LatentState
    C->>W: rollout(latent, sequences)
    W-->>C: StepResult por chunk (reward=None)
    C->>R: score(todas las transiciones) — una sola llamada
    R-->>C: recompensas
    C-->>L: StepResult con reward
```

### Dentro de `VideoWorldModel.rollout` (una secuencia, un chunk)

```mermaid
sequenceDiagram
    participant V as VideoWorldModel
    participant A as ActionAdapter
    participant M as Adaptador (Wan)
    participant S as SuccessDetector
    participant O as ObservationCodec
    V->>A: to_native(chunk) → ventanas
    loop por ventana
        V->>M: _predict_window(contextos, acciones)
        M-->>V: cuadros
        loop por cuadro
            V->>S: probability(cuadro)
            alt éxito o max_steps
                V->>V: cortar la secuencia
            end
        end
        V->>M: _advance_context(cuadros y acciones válidos)
    end
    V->>O: to_images(último cuadro)
    O-->>V: Observation canónica
```

---

## 5. Errores

No se crean jerarquías nuevas. Se usan las mismas convenciones del Environment:

| Situación | Error | Dónde se ve |
|---|---|---|
| Acción con otra dimensión, secuencia vacía | `ValueError` | `ok: False` en `simulate`; Core lo levanta antes de llamar a `vla-wm` |
| Latente de otro tipo de modelo | `ValueError` | `ok: False` |
| Cámara de entrada faltante en `encode` | `ValueError` | `ok: False` |
| Config inválida (`type`, claves, stats) | `ValueError` | `vla-wm` no arranca y muestra el mensaje |
| `world_model:` de Core incompatible con los ambientes | `ValueError` | `vla-core` no arranca |
| `vla-wm` no responde | `DownstreamTimeout` | Core aborta ese `simulate`; el Learner reintenta (`Core Design.md`, "Manejo de fallas") |
| Falta el extra `wan` | `ImportError` con el comando de instalación | `vla-wm` no arranca |
