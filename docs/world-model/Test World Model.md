# Test World Model

Complementa a [`World Model Design.md`](World%20Model%20Design.md) y
[`World Model Architecture.md`](World%20Model%20Architecture.md). Define los tests que
**todo world model** del harness debe pasar para considerarse correcto: el fake de Core,
el modelo de referencia `reach`, los modelos de video (Wan/WoVR, VLA-RFT) y los que
vengan. Es el equivalente de [`../environment/Test Environment.md`](../environment/Test%20Environment.md)
para este componente.

## Objetivo

La interfaz `WorldModel` tiene una **suite de contrato** (WM) escrita una sola vez contra
la interfaz. Un modelo nuevo entrega un fixture que lo construye y hereda la suite, sin
escribir tests nuevos. La pregunta "¿está bien implementado?" se responde corriendo su
suite. La pregunta "¿imagina algo parecido a la realidad?" la responde la suite de
fidelidad (WMAP).

Suites adicionales:

| Suite | Qué prueba |
|---|---|
| **VWM** | Las reglas de la base `VideoWorldModel`: ventanas, cortes, batch, canónicas. |
| **ACT**, **OBS**, **SUC**, **WVID** | Las piezas de la base: `ActionAdapter`, `ObservationCodec`, `SuccessDetector` y `RolloutRecorder`. |
| **WSRV** y **WCLI** | El modelo servido por la red y la CLI `vla-wm`. |
| **CWM**, **WCFG**, **WDIST**, **E2E-WM** | El encaje con Core y el Learner. |
| **LIBWM**, **WMAP**, **PERF** | El adaptador de Wan para LIBERO, su fidelidad contra el simulador y sus tiempos. |
| **ARCH-WM** | Reglas de dependencias entre paquetes. |

Al final, una tabla dice qué suites debe pasar cada implementación.

## Cómo se usan las suites

```python
# vla_common/testing/contracts/world_model_contract.py
class WorldModelContract:
    """Suite de contrato. No se ejecuta sola: la heredan las implementaciones."""

    @pytest.fixture
    def make_world_model(self) -> Callable[..., WorldModel]:
        """make_world_model(max_steps=None, always_success=False) -> WorldModel."""
        raise NotImplementedError

    @pytest.fixture
    def sample_observation(self) -> Observation: ...
    @pytest.fixture
    def sample_chunk(self) -> ActionChunk: ...

    def test_wm01_encode_devuelve_latente(self, make_world_model, sample_observation): ...

# En los tests de cada implementación:
class TestReachWorldModel(WorldModelContract):
    @pytest.fixture
    def make_world_model(self):
        return lambda **kw: ReachWorldModel(**_overrides(kw))
```

**Por qué una fábrica y no un objeto.** Dos tests necesitan el modelo con otra
configuración:

- WM-07 necesita un `max_steps` chico, para que se trunque;
- WM-06 necesita que la secuencia termine.

Pedirle al modelo real "una secuencia que termine" no es posible de forma confiable, así
que la fábrica acepta `always_success=True`, que construye el modelo con el umbral del
detector en `0.0`: el primer cuadro predicho ya cuenta como éxito. Así **ningún test de la
suite se salta** por "no aplica". En los modelos con pesos, la fábrica reutiliza los pesos
ya cargados (caché del adaptador por `checkpoint`) y solo cambia la configuración.

Sin escribir ninguna clase, cualquier modelo construible desde un YAML se prueba con:

```bash
VLA_WM_CONFIG=configs/wm/<nombre>.yaml uv run pytest -m heavy packages/vla_wm/tests/test_wm_from_config.py
```

Ese archivo corre WM en memoria y WSRV por la red contra el modelo que construye
`build_world_model` desde el YAML. Las observaciones de muestra salen de
`world_model.smoke_start()` y la acción de `world_model.smoke_action`.

**Marcas.**

| Marca | Qué incluye | Dónde corre |
|---|---|---|
| `fast` | WM, VWM, ACT, OBS, SUC, WVID, WSRV, WCLI, CWM y WCFG sobre modelos sin pesos (`reach`, fakes); mapeos de LIBWM en numpy | En cada commit, en CPU |
| `distributed` | Core contra procesos `vla-wm` y `vla-env` reales (WDIST) | Local, al tocar la integración con Core |
| `slow` | Learner → Core → `vla-wm` de punta a punta (E2E-WM) | Local, al cerrar una fase |
| `heavy` | WM, WSRV y LIBWM contra Wan con pesos reales | Cluster; **nunca** en la máquina de desarrollo |
| (sbatch) | WMAP y PERF | Cluster, con `vla-env` LIBERO y `vla-wm` Wan a la vez |

## Herramientas comunes

| Herramienta | Dónde | Para qué |
|---|---|---|
| `WorldModelContract` | `vla_common/testing/contracts/` | La suite WM. |
| `ReachWorldModel` | `vla_wm/reach.py` | Modelo de referencia sin dependencias, para los tests `fast` y la integración local. |
| `FakeWorldModel` | `vla_core/testing/fakes.py` | Doble en memoria de Core. |
| `FakeVideoWorldModel` | `vla_wm/testing/fake_video.py` | Subclase determinista de `VideoWorldModel` para probar la base sin GPU. Ver abajo. |
| `ScriptedSuccessDetector` | `vla_wm/testing/` | Da éxito cuando el rojo del cuadro llega a `red`: con `FakeVideoWorldModel` y acciones de valor 1, en la acción número `red`. Prueba los cortes de la base. |
| `SlowWorldModel` | `vla_wm/testing/` | Duerme `delay_s` antes de responder; para los timeouts de Core. |
| `WorldModelServer` y `WorldModelClient` | `vla_wm/server.py`, `vla_core/world_model.py` | El par servidor/cliente para WSRV. |
| `vla-wm --smoke N --record DIR` y `scripts/check_wm_vs_env.py` | — | El chequeo rápido y la comparación con el simulador (WMAP). |

**`FakeVideoWorldModel`** cumple el contrato de un modelo de video sin aprender nada:

- **cuadros:** cada cuadro es un color uniforme cuyo canal rojo es la suma acumulada de la
  primera dimensión de las acciones, recortada a `[0, 255]`;
- **contexto:** guarda el último valor;
- **ventana:** `native_chunk` es configurable (por defecto 4) y cuenta cuántas veces se
  llamó `_predict_window` y con qué tamaño de batch.

Así un test puede predecir exactamente qué cuadro sale de cada acción y verificar los
cortes, el relleno y el batch.

---

## Suites

### Contrato (WM) — todo world model

Vive en `vla_common/testing/contracts/world_model_contract.py`. WM-01 y WM-02 son los
tests que ya existen en `vla_core`; el resto son nuevos.

| ID | Qué verifica | Tolerancia |
|---|---|---|
| WM-01 | `encode` devuelve un `LatentState` con `values.ndim >= 1`, y `info["type"]` no vacío | exacta |
| WM-02 | `rollout` de 2 secuencias (de 2 chunks y de 1) devuelve 2 listas; cada paso es un `StepResult` con `reward is None`; ninguna lista es más larga que su secuencia | exacta |
| WM-03 | El `spec` es válido: enteros `> 0` y cámaras no vacías y sin repetidos | exacta |
| WM-04 | Cada observación predicha tiene exactamente `spec.cameras`, imágenes `float32` CHW de 3 canales, lado `spec.image_size` y valores en `[0, 1]`; `proprio` `float32` 1-D; la `instruction` es la del inicio | exacta |
| WM-05 | Con un chunk cuyas acciones tienen otra dimensión que `spec.action_dim`, o con una secuencia vacía, `rollout` levanta `ValueError` con el mensaje de `check_action_sequences` (por la red llega como `RuntimeError` con ese mensaje; la suite compara el mensaje, como la ENV). En modelos de `vla_wm`, sin llamar al predictor: el contador de `_predict_window` o un espía queda en 0 | exacta |
| WM-06 | Con `always_success=True`, cada secuencia devuelve **un solo paso**, con `terminated=True`, `truncated=False` e `info["success"] is True`, aunque la secuencia tenga 3 chunks | exacta |
| WM-07 | Con `max_steps = 2 × len(sample_chunk)` y 3 chunks, la secuencia devuelve 2 pasos; el último trae `truncated=True`, `terminated=False` e `info["wm_steps"] == max_steps`. (El corte de `max_steps` a mitad de chunk lo prueba VWM-06 en la base de video.) | exacta |
| WM-08 | Cada paso trae en `info` las claves `success` (`bool`), `wm_steps` (`int`, creciente entre pasos) y `proprio_predicted` (`bool`) | exacta |
| WM-09 | `rollout` no modifica el latente: `values`, `extras` e `info` son iguales antes y después | exacta |
| WM-10 | El latente sobrevive al wire: `latent_from_wire(latent_to_wire(l))` da el mismo resultado de `rollout` que `l` | ver WM-11 |
| WM-11 | Reproducibilidad: dos modelos construidos con la misma `seed`, con la misma secuencia de llamadas, dan los mismos `StepResult` | exacta en CPU; en GPU, diferencia media por píxel ≤ 1/255 y mismas banderas `terminated`/`truncated` |
| WM-12 | Un latente con otro `info["type"]` es `ValueError` con el mensaje "latente de otro modelo" | exacta |
| WM-13 | `close()` es idempotente: llamarlo dos veces no levanta error | exacta |

### Base para modelos de video (VWM) — `VideoWorldModel`

Corre sobre `FakeVideoWorldModel` con `native_chunk=4`. Todo adaptador que hereda de
`VideoWorldModel` hereda estas garantías sin volver a probarlas, salvo WM, que sí corre
contra cada adaptador.

| ID | Qué verifica |
|---|---|
| VWM-01 | **Ventanas:** un chunk de 10 acciones hace 3 llamadas a `_predict_window` (4 + 4 + 2 rellenadas a 4). La observación del paso corresponde a la acción 10, no a la 12: los cuadros de relleno se descartan |
| VWM-02 | **Relleno:** la ventana incompleta repite la última acción (se verifica el array que recibe `_predict_window`) |
| VWM-03 | **Contexto encadenado:** el cuadro predicho después de dos chunks es el que sale de acumular las 2 × N acciones, no solo las del segundo chunk. `_advance_context` recibe las acciones de los cuadros válidos, sin las de relleno |
| VWM-04 | **Corte a mitad de chunk:** con `ScriptedSuccessDetector(n=6)` y chunks de 10, la secuencia termina en el primer paso; la observación es la del cuadro 6 e `info["wm_steps"] == 6` |
| VWM-05 | **Corte a mitad de ventana:** con `n=6` y `native_chunk=4`, no se predice la tercera ventana del chunk |
| VWM-06 | **`max_steps` a mitad de chunk:** con `max_steps=7` y chunks de 5, el segundo paso es truncado en la acción 7 |
| VWM-07 | **Batch:** 5 secuencias con `max_batch=2` hacen lotes de 2, 2 y 1 por ventana. Una secuencia que terminó no vuelve a entrar en el batch: el tamaño de batch baja |
| VWM-08 | **Secuencias de largo distinto** (1, 2 y 3 chunks): cada una devuelve tantos pasos como chunks, si no termina antes |
| VWM-09 | **`missing_cameras: hold`:** una cámara canónica que el modelo no predice trae en cada paso la imagen del inicio, idéntica byte a byte; `info["predicted_cameras"]` no la incluye |
| VWM-10 | **`missing_cameras: drop`:** la cámara no aparece en la observación ni en `spec.cameras` |
| VWM-11 | **`proprio: hold`** copia el del inicio y **`zeros`** lo pone en cero; en ambos, `info["proprio_predicted"] is False` |
| VWM-12 | **Carga al construir:** `_load` se llama una vez en el constructor y ninguna en `encode`/`rollout` |
| VWM-13 | **Semilla por llamada:** dos `rollout` iguales seguidos con un predictor aleatorio dan resultados distintos (contador de llamadas). Un modelo nuevo con la misma `seed` repite la serie (complementa WM-11) |

### Piezas de la base (ACT, OBS, SUC)

Todo en numpy, sin GPU.

| ID | Qué verifica |
|---|---|
| ACT-01 | `mode: identity` devuelve las acciones tal cual, en `float32` y con forma `[len(chunk), native_dim]` |
| ACT-02 | `mean_std` y `min_max` aplican la fórmula exacta con las estadísticas dadas (comparación con un cálculo a mano) |
| ACT-03 | `gripper: libero_to_01` lleva −1 → 0 y 1 → 1 solo en la última dimensión; `flip` invierte el signo |
| ACT-04 | `select` reordena y recorta en ese orden, y se aplica **antes** que la normalización |
| ACT-05 | Estadísticas con otra dimensión que `native_dim`: `ValueError` al construir |
| OBS-01 | `to_native` pasa CHW `float32` en `[0, 1]` a HWC `uint8`, al tamaño nativo |
| OBS-02 | `rotate_180` rota en `to_native` y deshace en `to_observation`: el viaje de ida y vuelta de una imagen asimétrica la deja igual (salvo el reescalado) |
| OBS-03 | Una cámara de entrada que falta en la observación es `ValueError` con su nombre |
| OBS-04 | `to_observation` arma la `Observation` con las cámaras de `output_cameras` y la `instruction` del inicio |
| SUC-01 | `NullSuccessDetector` siempre da 0 |
| SUC-02 | `ClassifierSuccessDetector` devuelve `[B]` en `[0, 1]` para un batch de cuadros. Se prueba con un clasificador de pesos aleatorios en CPU (`from_module`), sin los pesos de WoVR ni el fork: también verifica la entrada (primera vista, CHW `float32` en `[-1, 1]`) y el procesamiento por lotes |
| SUC-03 | El umbral es inclusivo: `probability == threshold` cuenta como éxito |

### Videos (WVID) — `RolloutRecorder`

Con un escritor falso, que guarda los cuadros en memoria y crea el archivo para que el
renombrado sea real (igual que VID en el Environment).

| ID | Qué verifica |
|---|---|
| WVID-01 | Un video por secuencia, con un cuadro por acción imaginada más el del inicio |
| WVID-02 | Nombre `<call>_<seq>_<tarea>_{success,truncated,open}.mp4` según cómo terminó la secuencia |
| WVID-03 | `close()` a mitad deja los abiertos como `_incomplete` y cierra los escritores |
| WVID-04 | Grabar no cambia lo que devuelve `rollout`: igualdad exacta con y sin grabador |
| WVID-05 | `record:` en la config arma el grabador; `--record` pisa `record.dir`; `record:` en un modelo que no es de video (`reach`) o con opciones desconocidas es `ValueError` |

### Modelo de referencia (REACH-WM) — `ReachWorldModel`

| ID | Qué verifica |
|---|---|
| REACH-WM-01 | Mismas constantes que `ReachEnvironment`, mismo inicio con la misma semilla y, con las mismas acciones (chunks de 1, 3 y 7), la misma observación y banderas en cada paso, incluido el corte a mitad de chunk. Exacta: en reach, imaginar = actuar |

### Por la red (WSRV) — todo world model servido por `vla-wm`

Corre la suite WM contra `WorldModelClient` → `WorldModelServer(modelo)`, más:

| ID | Qué verifica |
|---|---|
| WSRV-01 | Round-trip de `spec`, `encode`, `rollout` y `close`: mismos resultados que el modelo en memoria |
| WSRV-02 | Un error de dominio (WM-05) llega como `ok: False` con el mensaje, y el servidor sigue atendiendo el pedido siguiente |
| WSRV-03 | Una llamada desconocida es `ok: False` y no mata el proceso |
| WSRV-04 | `stop()` llama `close()` del modelo |
| WSRV-05 | El latente con `extras` e `info` cruza la red sin pickle: el payload es msgpack más buffers (se inspecciona el mensaje) |
| WSRV-06 | Compatibilidad: un latente con solo `values` (formato viejo) se acepta |

### CLI (WCLI) — `vla-wm`

| ID | Qué verifica |
|---|---|
| WCLI-01 | `--smoke N` con `reach` sale con 0 e imprime tiempos de `encode` y `rollout` |
| WCLI-02 | `--address` pisa `server.address`; el proceso atiende ahí |
| WCLI-03 | Un bloque sin `type`, un `type` desconocido, una clave inválida o un `record:` sobre un modelo que no lo soporta: `ValueError` con un mensaje que nombra la clave o los tipos disponibles (como `vla-env`) |
| WCLI-04 | `type: wan_libero` sin el extra `wan` da un error que incluye el comando de instalación (se prueba sin el extra instalado) |

---

## Integración con el resto del harness

Estas suites no prueban un modelo sino su encaje con Core y el Learner. Viven en
`vla_core/tests` y `vla_wm/tests`.

### Core con WorldModel (CWM) — `fast`

| ID | Qué verifica |
|---|---|
| CWM-01 | `Core.simulate` con una acción de otra dimensión responde `ok: False` **sin llamar a `encode`** (espía en el WorldModel) |
| CWM-02 | `simulate` por `WorldModelClient` → `WorldModelServer(FakeWorldModel)` da lo mismo que con el fake en memoria, incluida la recompensa |
| CWM-03 | Core no modifica el latente: el `LatentState` que llega a `rollout` es igual al que devolvió `encode`, con `extras` e `info` |
| CWM-04 | `CoreServer.shutdown()` manda `close` al WorldModel |
| CWM-05 | Con `SlowWorldModel(delay_s=2)` y `world_model_s=1`, `simulate` falla con `DownstreamTimeout` en el tiempo de timeout × (reintentos + 1), con margen de +1 s. El resto de Core (`reset`/`step` de los ambientes) sigue respondiendo |
| CWM-06 | Las transiciones de `simulate` siguen sin guardarse en el `EpisodeStore`, y `ingest_episode` no reinyecta pasos imaginados aunque traigan `info["success"]` |

### Config de Core (WCFG) — `fast`

| ID | Qué verifica |
|---|---|
| WCFG-01 | Sin el bloque `world_model:`, `build_core` usa el WorldModel del `backend` (comportamiento actual) |
| WCFG-02 | Con `world_model: {address}`, arma un `WorldModelClient` con `timeouts.world_model_s` y `retries` |
| WCFG-03 | Una clave desconocida en `world_model:` o en `timeouts:`, un `world_model:` sin `address` o con el backend `static`: `ValueError` |
| WCFG-04 | `validate_world_model_spec`: `action_dim` distinto del de un ambiente es error; una cámara del WM que un ambiente no tiene es error (nombra el ambiente); si coinciden, o no hay ambientes, pasa. Core la aplica en el primer `simulate` y el error se repite hasta corregir la config |
| WCFG-05 | Los configs de ejemplo `configs/core/wm_*.yaml` se construyen con `build_core` (con el WorldModel servido por un `ReachWorldModel` en el test) |

### Procesos reales (WDIST) — `distributed`

Core contra procesos `vla-wm` y `vla-env` reales, lanzados por el `conftest.py`, como DIST
en el Environment.

| ID | Qué verifica |
|---|---|
| WDIST-01 | Core con 2 `vla-env reach` y 1 `vla-wm reach`: `simulate` desde una observación de `reset` y desde `(episode_id, step)` devuelve pasos con recompensa |
| WDIST-02 | **Imaginar = actuar** en reach: misma partida y mismas acciones dan, en `vla-wm reach` y en `vla-env reach`, las mismas observaciones y banderas en cada paso. Exacta, porque es la misma dinámica |
| WDIST-03 | Matar el proceso `vla-wm` a mitad: `simulate` falla con error claro y los ambientes siguen operando; al relanzarlo, el siguiente `simulate` funciona (reconexión de `RpcChannel`) |
| WDIST-04 | En el primer `simulate`, Core valida el `spec` del `vla-wm` contra los ambientes; con un ambiente de otro `action_dim`, `simulate` falla al instante (no por timeout) con un mensaje que nombra ambos valores |

### De punta a punta (E2E-WM) — `slow`

| ID | Qué verifica |
|---|---|
| E2E-WM-01 | El Learner real entrena con RL en world model por Core contra un proceso `vla-wm reach`, con inicios reales de `vla-env reach`, y alcanza los mismos umbrales que E2E-ENV-02 (que hoy usa el `FakeWorldModel` dentro de Core) |
| E2E-WM-02 | Mezcla (`MixedSource`) de RL en ambiente y en world model contra procesos reales: el entrenamiento avanza y cada transición trae el `source` correcto |

---

## Adaptador de Wan para LIBERO

### LIBWM — `fast` (numpy) y `heavy` (pesos)

| ID | Qué verifica | Marca |
|---|---|---|
| LIBWM-01 | El `ActionAdapter` de `configs/wm/wan_libero_*.yaml` sobre acciones reales de `data/pi0_libero` (una muestra fija guardada en el repo) da la entrada esperada: dimensión, rango y gripper | `fast` |
| LIBWM-02 | El `ObservationCodec` de esa config: cámara canónica `base_0_rgb` → vista del modelo a 256×256, con la rotación que fije WMAP-02 | `fast` |
| LIBWM-03 | `build_world_model` sobre la config valida las claves sin cargar pesos (constructor con `_load` desactivado para el test) | `fast` |
| LIBWM-04 | Con pesos: carga el checkpoint, `spec` correcto y una ventana real con la forma `[B, native_chunk, 256, 256, 3]` `uint8` | `heavy` |
| LIBWM-05 | Con pesos: WM-01 a WM-13 completas y WSRV (vía `test_wm_from_config.py`) | `heavy` |
| LIBWM-06 | Con pesos: el pico de memoria de GPU de un `rollout` con `max_batch` queda bajo `gpu_memory_fraction` × memoria total; se registra el valor | `heavy` |
| LIBWM-07 | El contexto como `WanBackend` de RLinf: inicio con el cuadro repetido y acciones previas en cero con gripper −1; el avance mantiene el anclaje y desplaza los 4 últimos cuadros y acciones (también con una ventana cortada); las acciones de la ventana anteponen las 5 previas | `fast` |
| LIBWM-08 | Con un pipeline falso (misma firma que `WanVideoPipeline`): los argumentos de cada llamada son los de RLinf (`input_image`, `input_image4`, `action` de `[B, 13, 7]`, `num_frames`, una semilla por batch), solo salen los cuadros nuevos y el adaptador pasa WM-01…13 | `fast` |

**Valores fijados en la fase 6b** (de 6a): ventana de 8, acciones de 7 dimensiones sin
normalizar, gripper de LIBERO (−1/1) tal cual y sin rotar (`rotate_180: false`: los
`traj*.npy` del checkpoint se ven derechos, como las canónicas). LIBWM-01 usa una muestra
fija de 50 acciones reales de `data/pi0_libero` (`vla_wm/tests/data/libero_spatial_actions.json`).

**Nota sobre lo que no se sabe todavía.** LIBWM-01 y LIBWM-02 se escriben con los valores
que se fijen al implementar el adaptador: largo de ventana, normalización, gripper y
rotación. Hasta entonces, la fuente de verdad es WMAP: si WMAP muestra que un valor es
otro, se corrige la config y el test en el mismo commit. No se ajusta el umbral de WMAP.

### Fidelidad contra el simulador (WMAP) — cluster

`scripts/check_wm_vs_env.py`, lanzado por `slurm/wm_libero_fidelity.sbatch` con un
`vla-env` LIBERO limitado a una suite, un `vla-wm` Wan de la misma suite y un Core
conectado a los dos (`configs/core/wm_libero.yaml`). Es el análogo de MAP: un modelo que
no se parece al simulador no rompe ningún test de contrato, pero deja al Learner
entrenando sobre fantasía.

**Procedimiento común:**

- Se toman K episodios del dataset local de la suite (`data/pi0_libero`, K = 20 por
  defecto, tareas repartidas).
- Para cada uno se hace `reset` en `vla-env` con su tarea y semilla, y se reproducen sus
  acciones en chunks de 50 en el ambiente y en el WorldModel, desde la misma observación.
- Se comparan las imágenes de la cámara de terceros en el espacio canónico.

**Cómo lo hace el script** (decisiones de la fase 7):

- Todo va por Core, como lo usará el Learner: `reset` y `step` en el ambiente,
  `simulate` en el WM desde la observación del `reset`. Los `spec` (WMAP-01 y la lista
  de tareas de la suite) se piden directo a `vla-env` y `vla-wm`, porque Core no los
  expone.
- Una demo se rearma uniendo las ventanas consecutivas de un mismo `source_episode` del
  dataset `local` (la cola de menos de 50 acciones ya se descartó al convertirlo).
- La semilla del `reset` elige un estado inicial del benchmark, no el de la demo. El
  ambiente y el WM parten del mismo cuadro y reciben las mismas acciones, que es lo que
  se compara, pero la demo no tiene por qué resolver la tarea. Por eso **WMAP-05 se mide
  sobre los episodios que el ambiente marca con éxito**: si no hay ninguno, el criterio
  no se puede medir y se informa como falla, no como aprobado.
- Cada lado corta donde termina su episodio; se comparan los chunks que tienen los dos.
- **WMAP-04:** desde el mismo `reset`, un `simulate` con las acciones propias y las de
  otra demo, y otro `simulate` con las propias: son dos semillas, porque
  `VideoWorldModel` re-siembra en cada `rollout`. Se comparan los 2 primeros chunks
  (`--effect-chunks`) de 5 demos (`--effect-episodes`).
- **WMAP-06:** `max_steps` acciones neutras desde 10 inicios (`--neutral-episodes`), con
  las tareas de la suite en ronda.
- **WMAP-07:** el PSNR medio por chunk del WM y de la línea base; el horizonte
  confiable es cuántos chunks seguidos, desde el primero, el WM le gana en media a la
  línea base. Las imágenes idénticas (PSNR infinito) cuentan como 100 dB en la media.
- Por el presupuesto de la QOS `debug` (una hora), los criterios van en grupos que se
  corren en jobs separados (`CHECKS` del sbatch): `replay` (WMAP-01, 02, 03, 05 y 07),
  `effect` (04), `neutral` (06) y `perf` (PERF). WMAP-01 corre en todos.

**WMAP-T** (`vla_core/tests/test_wm_map_check.py`, `fast`) prueba el script sobre datos
con resultado conocido: las métricas y los criterios con arrays y registros sintéticos;
la orquestación por un `Core` en proceso, con un ambiente de juguete con la forma de
LIBERO y world models de juguete con un defecto cada uno (el perfecto pasa todo; el
congelado rompe WMAP-03 y 05, el rotado 02 y 03, el que ignora las acciones 04 y el que
siempre da éxito 06); y el script entero por la red con `configs/core/wm_libero.yaml`.

| ID | Qué verifica | Criterio |
|---|---|---|
| WMAP-01 | El `spec` del WM coincide con `configs/env/libero.yaml`: `action_dim`, cámara de terceros y tamaño | exacta |
| WMAP-02 | **Orientación:** el primer cuadro predicho se parece más al del ambiente en el mismo paso que su versión rotada 180° | correlación mayor sin rotar, en ≥ 90 % de los episodios |
| WMAP-03 | **Mejor que no moverse:** en los 3 primeros chunks, el PSNR entre WM y ambiente supera al de la línea base "repetir el cuadro inicial" | en ≥ 80 % de los pasos |
| WMAP-04 | **Las acciones importan:** desde la misma partida, las acciones del episodio y las de otro episodio dan cuadros más distintos entre sí que dos semillas con las mismas acciones | diferencia media entre acciones ≥ 2 × diferencia entre semillas |
| WMAP-05 | **Éxito en demos:** el detector da éxito en algún paso de los episodios reproducidos que el ambiente también marca con `info["success"]` | ≥ 80 % de acuerdo |
| WMAP-06 | **Sin falsos éxitos:** con la acción neutra (`smoke_action`) durante `max_steps`, el detector no da éxito | ≤ 10 % de los episodios |
| WMAP-07 | **Deriva:** se registra el PSNR por chunk hasta el final del episodio. No falla: fija hasta qué chunk se confía en el modelo, lo que sirve para elegir el `horizon` del Learner | informe |

**Umbrales provisorios.** Los de WMAP-03 a WMAP-06 son el primer acuerdo, sin datos. Se
revisan **una vez** con los resultados de la primera corrida en la fase 7, se documentan
con su número de job y desde ahí quedan fijos: no se bajan para que una corrida pase.

### Tiempos y memoria (PERF) — cluster

Mediciones, no aserciones de calidad. Fijan los valores de configuración que el diseño
deja abiertos.

PERF-01, 03 y 04 los mide `scripts/perf_wm.py` **en el mismo proceso que carga el
modelo** (en `.venv-wm`, antes de levantar `vla-wm`, con la GPU libre): arma el modelo
con cada `max_batch` (los pesos se cargan una vez) y cronometra un `rollout` de
`max_batch` secuencias de 4 ventanas tras una de calentamiento; el pico sale de
`torch.cuda.max_memory_allocated`. Sugiere el `max_batch` con menos segundos por cuadro
cuyo pico queda bajo el 90 % de la GPU; un OOM se informa y la medición sigue. Todavía
no hay Reward Model real, así que PERF-03 mide solo `vla-wm`. PERF-02 va por Core, en
`scripts/check_wm_vs_env.py` (grupo `perf`). **PERF-T**
(`vla_wm/tests/test_wm_perf_script.py`, `fast`) prueba la medición y la elección con el
modelo de video falso y una sonda de memoria falsa.

| ID | Qué mide | Qué fija |
|---|---|---|
| PERF-01 | Segundos por cuadro y por ventana con `max_batch` de 1, 4 y 8 | `max_batch` |
| PERF-02 | Duración de un `simulate` de referencia (16 secuencias × 10 chunks × 50 acciones) por Core | `timeouts.world_model_s`: al menos 2 × lo medido. La corrida falla si el `simulate` de referencia no termina dentro de ese valor |
| PERF-03 | Pico de memoria de GPU de `vla-wm` y del Reward Model en la misma GPU | `gpu_memory_fraction`, o la decisión de separar GPUs (`Architecture.md`) |
| PERF-04 | Tamaño en bytes del latente por el wire | Si supera 10 MB, se reabre D5 (caché del lado del servidor) |

Los resultados se anotan, con el número de job, en `World Model Design.md` ("Cómo lo
consume Core") y en `CLAUDE.md`.

---

## Reglas de arquitectura (ARCH-WM)

| ID | Qué verifica |
|---|---|
| ARCH-WM-01 | `vla_common.world_model` no importa `zmq`, `torch`, `vla_core`, `vla_learner`, `vla_env` ni `vla_wm` |
| ARCH-WM-02 | Ningún módulo de `vla_wm/src` importa `vla_core`, `vla_learner` ni `vla_env` (en los tests sí se permite) |
| ARCH-WM-03 | La base de `vla_wm` (todo salvo `wan.py` y `ClassifierSuccessDetector`) no importa `torch`; donde se usa, el import es perezoso: `import vla_wm` funciona sin el extra `wan` |
| ARCH-WM-04 | `vla_core` sigue sin importar `torch` después de agregar `build_world_model_client` |

---

## Qué suites debe pasar cada implementación

| Implementación | WM | VWM | ACT/OBS/SUC | WVID | WSRV | WCLI | LIBWM | WMAP | PERF |
|---|---|---|---|---|---|---|---|---|---|
| `FakeWorldModel` (doble de Core) | sí | — | — | — | sí (vía `WorldModelClient`) | — | — | — | — |
| `ReachWorldModel` (referencia) | sí | — | — | — (no graba) | sí | sí | — | — | — |
| `FakeVideoWorldModel` (doble de la base) | sí | es la base de VWM | — | sí | sí | — | — | — | — |
| `WanLiberoWorldModel` | sí (`heavy`) | heredada | sí (su config) | heredada | sí (`heavy`) | — | sí | sí | sí |
| Futuro modelo de video (VLA-RFT, …) | sí | heredada | sí (su config) | heredada | sí | — | su propia suite análoga | sí, si hay simulador | sí |

Si un test de contrato parece incorrecto para un modelo legítimo, no se relaja ni se
salta: se discute y, si corresponde, se cambia este documento y la suite en el mismo
commit.
