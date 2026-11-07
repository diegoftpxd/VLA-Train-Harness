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
                                 # extra wan: torch, código de inferencia de Wan, imageio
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
scripts/check_wm_vs_env.py       # suite WMAP (fidelidad contra LIBERO)
slurm/wm_libero_check.sbatch     # smoke + LIBWM heavy + WMAP en el cluster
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
        #_advance_context(context, frames) VideoContext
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
- **Piezas de un modelo de video:** las arma desde sus sub-bloques (`action:`,
  `observation`/`cameras:`, `success:` y `record:`) y se las pasa al constructor.
- **Validación:** un `type` desconocido o una clave que el modelo no acepta es `ValueError`
  con la lista válida. Un `record:` para un modelo que no es `VideoWorldModel` ni
  `ReachWorldModel` también es error.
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
| `--record DIR` | Activa o pisa `world_model.record.dir` (fase 5). |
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
En la fase 5 gana `videos`.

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
             proprio: Literal["hold", "zeros", "predicted"] = "hold",
             recorder: RolloutRecorder | None = None, seed: int = 0) -> None
```

Llama `self._load()` al final, para que los pesos se carguen al construir y no en el
primer pedido (lección del job 35608 en LIBERO: un trabajo lento dentro de un pedido vence
el timeout de Core).

**Métodos públicos (implementados en la base):**

| Método | Comportamiento |
|---|---|
| `spec` | Arma el `WorldModelSpec` a partir de `action_adapter.env_action_dim`, de `codec.output_cameras(missing_cameras)` y de los parámetros. |
| `encode(observation)` | Valida las cámaras de entrada y pasa las imágenes a cuadros nativos (`codec.to_native`). Llama `_encode_context`. Empaqueta `values` y `extras` (el contexto, más `start_images` y `start_proprio` para `hold`) e `info` (`type`, `step=0`, `instruction`). |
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
      `[B, native_chunk, H, W, 3]`; los cuadros de relleno se descartan.
   3. Por cada cuadro y en orden, `success.probability`:
      - si supera el umbral, la secuencia termina en esa acción;
      - si `step` llega a `max_steps`, se trunca;
      - en ambos casos se descartan los cuadros siguientes.
   4. `_advance_context` con los cuadros válidos.
   5. Al terminar el chunk (o al cortarse), arma el `StepResult` del chunk con
      `codec.to_observation` sobre el último cuadro válido.
4. El `recorder` recibe cada cuadro y cierra el video de cada secuencia con su resultado.

**Ganchos que implementa la subclase:**

| Gancho | Firma | Contrato |
|---|---|---|
| `_load` | `_load() -> None` | Carga pesos y piezas en `device`. Una sola vez. |
| `_encode_context` | `_encode_context(frames: Array, observation: Observation) -> VideoContext` | `frames`: `[T, H, W, 3]` `uint8` nativos del inicio (`T=1` si la observación trae un solo instante). Devuelve el contexto que el modelo necesita para predecir. |
| `_predict_window` | `_predict_window(contexts: list[VideoContext], actions: Array) -> Array` | `actions`: `[B, native_chunk, native_dim]` ya adaptadas. Devuelve `[B, native_chunk, H, W, 3]` `uint8`. Usa el generador de la base (`self._rng`) para que sea reproducible. |
| `_advance_context` | `_advance_context(context: VideoContext, frames: Array) -> VideoContext` | Incorpora los cuadros nuevos al contexto (en Wan: desplaza la ventana de 4 cuadros de contexto y mantiene el cuadro de anclaje). |
| `_unload` | `_unload() -> None` | Opcional: libera la GPU. |

**Tipos auxiliares (dataclasses del módulo):**

- **`VideoContext`:** `arrays: dict[str, Array]` y `meta: dict[str, Any]`. Es el contenido
  propio del modelo y viaja en `LatentState.extras` e `info` con el prefijo `ctx.`.
- **`SequenceState`:** el estado de una secuencia durante el rollout (`context`, `step`,
  `done`, `last_frame`, `results`). No sale del proceso.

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
| `__init__(env_action_dim, native_dim, *, mode: Literal["identity", "mean_std", "min_max"], stats: ActionStats \| None, gripper: Literal["identity", "libero_to_01", "flip"], select: list[int] \| None)` | `select` reordena o recorta dimensiones. `gripper` convierte la convención de LIBERO (−1 abierto, 1 cerrado) a la del modelo. |
| `to_native(chunk: ActionChunk) -> Array` | `[len(chunk), native_dim]` `float32`. Aplica `select`, `gripper` y la normalización, en ese orden. |
| `env_action_dim` | Lo que se publica en `spec.action_dim`. |

**Errores:** si los `stats` no tienen las dimensiones de `native_dim`, `ValueError` al
construir, no al predecir.

### `ObservationCodec` — `vla_wm/observations.py`

**Responsabilidad:** traducir imágenes entre la convención canónica del harness y los
cuadros nativos del modelo, y armar la `Observation` predicha.

| Miembro | Comportamiento |
|---|---|
| `__init__(cameras: dict[str, str], *, native_size: int, canonical_size: int, rotate_180: bool, all_cameras: list[str])` | `cameras`: nombre canónico → vista del modelo. `all_cameras`: las que tiene el ambiente, para saber cuáles faltan. |
| `to_native(observation) -> dict[str, Array]` | Por cada vista del modelo: CHW `float32` → HWC `uint8`, reescala a `native_size` y rota 180° si `rotate_180`. Una cámara de entrada que falta es `ValueError`. |
| `to_observation(frames: dict[str, Array], start: LatentState, step_info) -> Observation` | Hace el camino inverso. Completa las cámaras faltantes según `missing_cameras` (`hold` toma `start.extras["start_images.<cam>"]`) y el `proprio` según la política. Copia la `instruction`. |
| `output_cameras(missing_cameras) -> list[str]` | Las cámaras que publica el `spec`. |

`rotate_180` existe por la misma razón que MAP-04 en LIBERO: el dataset y el simulador
difieren en 180°, y el world model pudo entrenarse con cualquiera de los dos. La suite
WMAP fija el valor correcto.

### `SuccessDetector` y sus implementaciones — `vla_wm/success.py`

**`SuccessDetector` (ABC):**

- **Responsabilidad:** decidir el éxito sobre cuadros predichos (D8).
- **`probability(frames: Array, instructions: list[str]) -> Array`:** recibe `frames`
  `[B, H, W, 3]` `uint8` nativos y devuelve `[B]` en `[0, 1]`.
- **`threshold: float`:** el éxito es `probability >= threshold`.

**`ClassifierSuccessDetector`:**

- **Qué es:** el clasificador ResNet de WoVR (`resnet_rm.pth`).
- **Constructor:** `__init__(weights: str, threshold=0.5, device="cuda", task_embedding:
  bool = False)`. Con `task_embedding=True` se usa la variante condicionada por tarea
  (`TaskEmbedResnetRewModel` en RLinf), y entonces sí usa `instructions`.
- **Dependencias:** importa `torch` de forma perezosa; vive detrás del extra `wan`.

**`NullSuccessDetector`:** siempre devuelve `0`. Es para modelos sin detector: sus
secuencias solo terminan por `max_steps`.

### `RolloutRecorder` — `vla_wm/video.py`

**Responsabilidad:** un MP4 por secuencia imaginada, para ver qué imagina el modelo. Sigue
las mismas reglas que `EpisodeRecorder` de `vla_env`: escribe a medida que avanza, no
acumula cuadros y usa `imageio` de forma perezosa. No se comparte código con `vla_env`,
porque `vla_wm` no depende de él.

| Miembro | Comportamiento |
|---|---|
| `__init__(dir, fps=20, cameras=None, writer_factory=imageio_writer)` | `writer_factory` es inyectable para tests sin ffmpeg. |
| `start(call_index, sequence_index, instruction)` | Abre `<dir>/<call>_<seq>_<tarea>.mp4.part`. |
| `add(sequence_index, frame)` | Agrega un cuadro nativo (`uint8` HWC). |
| `finish(sequence_index, outcome)` | Renombra a `..._{success,truncated,open}.mp4`. `open` significa que la secuencia de acciones se acabó sin terminar. |
| `close()` | Cierra todo lo abierto como `_incomplete`. |

### `WanLiberoWorldModel` — `vla_wm/wan.py` (extra `wan`)

**Responsabilidad:** el adaptador de WoVR/RLinf (D7). Hereda de `VideoWorldModel` e
implementa solo los ganchos. Es el **único** módulo que conoce el código de Wan.

| Miembro | Comportamiento |
|---|---|
| `__init__(checkpoint, *, num_inference_steps=5, context_frames=5, device="cuda", dtype="bfloat16", **base)` | `checkpoint`: id de HF (`RLinf/RLinf-Wan-LIBERO-Spatial`) o directorio local con `model-00001.safetensors` y `Wan2.2_VAE.pth`. Pasa `**base` a `VideoWorldModel`. |
| `_load` | Descarga y carga el transformer de difusión y el VAE de Wan2.2 en `device`/`dtype`. |
| `_encode_context` | Codifica con el VAE el cuadro de anclaje y los de contexto. Si la observación trae un solo instante, repite el cuadro para completar `context_frames`. |
| `_predict_window` | Corre `num_inference_steps` pasos de difusión condicionados por las acciones (por normalización modulada y atención cruzada) y decodifica con el VAE. |
| `_advance_context` | Mantiene el cuadro de anclaje limpio y desplaza los de contexto. |
| `smoke_start()` | Toma un cuadro de `dataset/traj*.npy` del checkpoint, para `--smoke` sin ambiente. |

**Pendiente de verificar al implementarlo:** largo de la ventana, normalización de
acciones, convención del gripper, uso de la instrucción y orientación de los cuadros
(ver "A verificar" en el diseño). Cada uno queda fijado con un test LIBWM o WMAP, no por
suposición.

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
        V->>M: _advance_context(cuadros válidos)
    end
    V->>O: to_observation(último cuadro)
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
