# Probe Design: cómo cambian los embeddings de π0 con la imagen y la instrucción

**Estado: implementado** (fases 1 a 3, verificadas en el cluster; ver "Fases"). Falta el análisis (fase 4). Decisiones tomadas con el usuario (ver "Decisiones"
al final): la instrucción es lo que se varía, el modelo es **π0 base**, los embeddings se
guardan **promediados por tipo de token** y se corre en la GPU más chica que sirva. Después
se repitió la misma grilla con un **π0 ajustado a LIBERO** (ver "Resultados").

## Objetivo

Observar cómo cambian las representaciones internas de π0 cuando se altera **la imagen**
que ve o **la instrucción** que recibe. No se simula el episodio: cada medición es **una
sola inferencia** (un chunk de acciones) desde el cuadro inicial de una escena.

Se necesitan dos piezas:

1. **Un banco de escenas** (el "ambiente" de la sonda): cuadros iniciales de tareas de
   ManiSkill3 (primero `tabletop`), congelados en disco para que todas las instrucciones
   vean exactamente los mismos píxeles.
2. **Una política que registra** (`RecordingPolicy`): hace la inferencia de π0 y guarda,
   por cada llamada, la imagen, la instrucción, los embeddings del backbone
   visión-lenguaje, los de una capa intermedia y la acción generada.

## Vocabulario

| Término | Qué es |
|---|---|
| **Escena** | Un cuadro inicial congelado: imágenes por cámara, `proprio`, tarea de origen y semilla. Sale de un `reset` de ManiSkill. |
| **Instrucción** | El texto que recibe π0 (lo que el pedido llama "la acción que se le pidió"). |
| **Pool de instrucciones** | Las instrucciones de las tareas del banco ("las pruebas posibles"), más controles opcionales. |
| **Llamada** | Una inferencia de π0 sobre (escena, instrucción). Produce un registro. |
| **Corrida** | Un conjunto de llamadas con el mismo checkpoint y la misma configuración. Es una carpeta. |
| **`matched`** | Si la instrucción es la de la tarea de la que salió la escena. La sonda permite a propósito pares que no coinciden. |

## Experimentos

Los dos experimentos del pedido son **dos cortes de la misma grilla** escenas ×
instrucciones, así que se corre la grilla una vez y el análisis elige el corte:

- **A — imagen fija, instrucción variable.** Para cada escena, una llamada por
  instrucción del pool. Se repite en escenas de distintas tareas. Mide cuánto mueve el
  texto la representación de una misma imagen.
- **B — instrucción fija, imagen variable.** Para cada instrucción, una llamada por
  escena. Mide cuánto mueve la imagen la representación de un mismo texto.

La instrucción y la escena **no tienen por qué corresponder** (por ejemplo "stack the
red cube on top of the green cube" sobre una escena de PushCube), pero las dos salen
siempre del mismo catálogo de pruebas. Cada registro lleva `scene_task`,
`instruction_task` y `matched` para separar los casos.

**Controles opcionales** del pool: instrucción vacía y una instrucción fuera de
dominio ("sing a song"). Dan la referencia de "cuánto se mueve el embedding sin
información de tarea".

**Ruido fijo.** π0 parte de ruido gaussiano y lo transporta en 10 pasos. Para que la
diferencia entre dos llamadas venga de la entrada y no del sorteo, el ruido se fija por
escena (`noise_seed = hash(scene_id)`). Así, en el experimento A, todas las
instrucciones de una escena parten del mismo ruido. Los embeddings del backbone no
dependen del ruido; la acción generada sí.

Tamaño de partida: 13 tareas `tabletop` de un brazo Panda × 5 semillas = **65
escenas**; 13 instrucciones + 2 controles = **15**. Son **975 llamadas**, en 65
inferencias en batch (una por escena, con las 15 instrucciones). Quedan fuera PushT
(robot sin gripper), las dos tareas de dos robots, PickCubeSO100 (otro brazo) y las que
necesitan assets no descargados.

## Arquitectura: dos etapas

```
Etapa 1 (.venv-maniskill, GPU para el render)        Etapa 2 (.venv con el extra pi0, GPU)
  configs/probe/scenes_tabletop.yaml                  configs/probe/pi0_base.yaml   
            │                                                    │
  scripts/probe_scenes.py                             scripts/probe_pi0.py
   ManiSkillEnvironment.reset(task, seed)              Pi0Policy ─► RecordingPolicy ─► ProbeWriter
            │                                                    ▲
            ▼                                                    │
  probe/scenes/<scene_id>.npz + scenes.jsonl  ───────────────────┘
                                                      probe/runs/<run>/records/*.npz + records.jsonl
```

**Por qué no pasa por Core.** No hay `step`: la sonda solo necesita observaciones
iniciales. Congelarlas tiene además tres ventajas:

- todas las instrucciones ven píxeles idénticos;
- ManiSkill y π0 viven en venvs distintos (`.venv-maniskill` y `.venv`), que hoy no se
  instalan juntos;
- el banco se reusa entre checkpoints y corridas.

Un modo "en vivo" (`reset` por Core) queda para cuando haga falta simular.

### Etapa 1 — banco de escenas

`scripts/probe_scenes.py` construye un `ManiSkillEnvironment` desde un YAML y, por cada
tarea y semilla, hace `reset` y guarda la observación canónica. Usa el mismo adaptador
que el resto del harness, así que las imágenes y el estado son los que vería una
política por Core.

Para que la entrada calce con lo que espera **π0 base** (`lerobot/pi0_base`):

- **Cámaras.** π0 base tiene tres ranuras: `observation.images.base_0_rgb`,
  `left_wrist_0_rgb` y `right_wrist_0_rgb`. `base_camera` va a `base_0_rgb` y
  `hand_camera` a `left_wrist_0_rgb`; la tercera ranura queda vacía y π0 la enmascara.
  `hand_camera` existe con el robot `panda_wristcam`, que se fuerza con
  `make_kwargs: {robot_uids: panda_wristcam}`.
- **Estado.** π0 base recibe un estado de hasta 32-D (rellenado con ceros) y no trae
  estadísticas de normalización. Se usa un estado de efector de 8-D, como el de LIBERO:
  posición, eje-ángulo y gripper. Se agrega al adaptador un preset `proprio: libero_eef`
  que lo arma desde `extra/tcp_pose` y los dos últimos `agent/qpos`, reusando
  `quat2axisangle` de `vla_env/libero.py`. Es un cambio chico en `vla_env/maniskill.py`,
  con test `fast`. **El estado no afecta a los embeddings del backbone:** en π0 el
  estado entra al *action expert* (sufijo), no a PaliGemma (prefijo). Solo influye en la
  acción generada.
- **Imagen.** 224×224 (`image_size: 224`), el tamaño de entrada de π0. Se guarda tal
  cual la ve el modelo.

```yaml
# configs/probe/scenes_tabletop.yaml
environment:
  type: maniskill
  control_mode: pd_ee_delta_pose
  make_kwargs: { robot_uids: panda_wristcam }
  cameras:
    observation.images.base_0_rgb: base_camera
    observation.images.left_wrist_0_rgb: hand_camera
  proprio: libero_eef
  image_size: 224
  tasks:   # las de configs/env/maniskill_catalog.yaml (y las demás tabletop sin descargas)
    - { instruction: "pick up the red cube and move it to the goal", env_id: PickCube-v1 }
    # ...
probe:
  seeds: [0, 1, 2, 3, 4]
  controls: ["", "sing a song"]
```

Salida: `probe/scenes/<scene_id>.npz` (imágenes `uint8` HWC por cámara, `proprio`) y
`probe/scenes/scenes.jsonl` (`scene_id`, `env_id`, `scene_task`, `seed`, cámaras). El
`scene_id` es `<env_id>_s<seed>`.

### Etapa 2 — corrida de la sonda

`scripts/probe_pi0.py` carga π0 con la config del Learner, lo envuelve en
`RecordingPolicy` y recorre la grilla (o un corte, con `--scenes`/`--instructions`). No
entrena ni pasa por Core.

## La clase nueva: `RecordingPolicy` (en `vla_learner`)

Es aditiva: no cambia ninguna clase existente del Learner, salvo agregar a `Pi0Policy`
los puntos de sonda.

```python
# vla_learner/probe.py
@dataclass
class ProbeOutput:
    output: PolicyOutput  # la misma acción que daría act()
    embeddings: dict[str, dict[str, Tensor]]  # punto -> tipo de token -> [B, D]
    n_tokens: dict[str, Tensor]  # tipo -> [B] tokens promediados


class EmbeddingProbe(Protocol):
    """Lo que implementa un VLAPolicy que expone representaciones internas (Pi0Policy)."""

    def act_with_probes(
        self, inputs: ModelInput, layers: Sequence[int] = (9,), noise_seed: int | None = None
    ) -> ProbeOutput: ...


def pool_prefix(hidden, *, image_keys, tokens_per_slot, n_present, text_mask): ...


class RecordingPolicy(VLAPolicy):
    """Envuelve una política con EmbeddingProbe: infiere igual y además registra."""

    def __init__(self, policy: VLAPolicy, writer: ProbeWriter, layers: Sequence[int] = (9,)): ...
    def record(
        self, inputs: ModelInput, metas: Sequence[dict], noise_seed: int | None
    ) -> ProbeOutput: ...
    def act(self, inputs, deterministic=False) -> PolicyOutput: ...  # registra sin metadatos


class ProbeWriter:
    """run.json, records/<call_id>.npz (uno por llamada) y records.jsonl."""

    def __init__(self, out: Path, run_meta: dict | None = None): ...
    def write(self, inputs, result, metas, noise_seed) -> list[str]: ...
```

En el adaptador de π0 (`policy/adapters/pi0.py`) se agregan `Pi0Policy.act_with_probes`,
`Pi0Capture` y `_LeRobotPi0Model.probe`, que pone y retira los hooks. Un batch puede
traer varias instrucciones de una misma escena: el ruido (`noise_seed`) es el mismo para
todas las filas.

Al ser un `VLAPolicy`, `RecordingPolicy` también se puede usar más adelante en el Learner
o en `scripts/eval_success.py` (para registrar durante una evaluación real), sin cambios.

### Puntos de sonda de π0

Se capturan con *forward hooks* de PyTorch sobre los módulos de LeRobot, sin modificar
el modelo. En `sample_actions` el prefijo (imágenes + texto) pasa **una sola vez** por
PaliGemma y queda en la caché KV; los 10 pasos de *denoising* solo corren el action
expert. Por eso cada hook del backbone se dispara una vez por llamada.

| Punto | Módulo de LeRobot 0.4.4 | Forma por llamada | Qué representa |
|---|---|---|---|
| `vision` | `paligemma.model.multi_modal_projector` (salida de SigLIP + proyector, una vez por ranura) | `[n_cam, 256, 2048]` | Solo la imagen, antes de mezclarse con el texto. Es la referencia: **no** debería cambiar con la instrucción. |
| `vlm_layer_09` | `paligemma.language_model.layers[9]` (de 18) | `[L, 2048]` | **Capa intermedia elegida:** la mitad de Gemma-2B, donde imagen y texto ya se atendieron entre sí pero todavía no se especializaron para el expert. |
| `vlm_final` | `paligemma.language_model` (`last_hidden_state`, tras la norma final) | `[L, 2048]` | **Salida del backbone visión-lenguaje:** lo que el action expert lee de la caché. |
| `expert_final` *(opcional)* | `gemma_expert.model`, último paso de denoising | `[50 + 1, 1024]` | Las representaciones del lado de la acción. |

`L` es el largo del prefijo: 256 tokens por cámara (3 ranuras, la tercera vacía y
enmascarada) más 48 de texto, es decir 816. La capa intermedia es configurable
(`probe_layers: [9]`); se pueden pedir varias.

**Promedio por tipo de token (decisión).** El hook no guarda los 816 vectores. Los
promedia según el tipo de cada token del prefijo, que se conoce por la máscara de
atención y la posición:

- `image.<cam>`: los 256 tokens de cada cámara real (la ranura vacía se descarta);
- `text`: los tokens de la instrucción sin relleno (`lang_masks`);
- `all`: todos los tokens válidos del prefijo.

Para `vision` se promedia por cámara. El promedio se hace en `float32` sobre el
tensor en GPU, antes de pasar a CPU. Las normas de cada vector van también a
`records.jsonl`, para filtrar sin abrir los npz.

**Dónde van los hooks, y dónde no.** LeRobot llama `language_model.forward(...)`
directamente, así que un hook en `language_model` **no se dispara**. Por eso los hooks van
en los submódulos que sí se invocan con `__call__`: el proyector, cada capa
(`layers[k]`, cuya salida es una tupla) y la norma final (`norm`, que en el fork de
`transformers` devuelve `(normed, gate)`). Si un hook del backbone se dispara más de una
vez en una inferencia, es un error: indicaría que cambió la API de LeRobot. Los hooks se
retiran siempre, también ante un error.

Los hooks quedan en `_LeRobotPi0Model`, lo único que conoce los nombres internos de
LeRobot. Los tests usan un π0 falso con la misma estructura de módulos, incluida la
llamada directa a `forward()`.

## Qué se guarda

```
probe/runs/<run_id>/
  run.json        # checkpoint, dtype, puntos y capas, commit de git, hash de uv.lock, banco usado
  records.jsonl   # una línea por llamada: call_id, scene_id, scene_task, seed, instruction,
                  # instruction_task, matched, noise_seed, rutas, normas de cada embedding
  records/<call_id>.npz
```

Cada `<call_id>.npz` es autocontenido, como pide el pedido:

| Clave | Contenido | dtype |
|---|---|---|
| `image.<cam>` | 1) la imagen, tal como entró al modelo (224×224) | `uint8` HWC |
| `instruction`, `lang_tokens`, `lang_masks` | 2) la instrucción, en texto y tokenizada | `str`, `int64`, `bool` |
| `state` | el `proprio` que recibió | `float32` |
| `emb.vlm_final.<tipo>` | 3) salida del backbone visión-lenguaje, promediada por tipo (`image.<cam>`, `text`, `all`) | `float32` `[2048]` |
| `emb.vlm_layer_09.<tipo>` | 4) capa intermedia, promediada igual | `float32` `[2048]` |
| `emb.vision.<cam>` | imagen sola (SigLIP + proyector), promediada por cámara | `float32` `[2048]` |
| `n_tokens.<tipo>` | cuántos tokens entraron en cada promedio | `int32` |
| `action_raw` | 5) la acción generada: el chunk completo que devuelve π0, sin desnormalizar (`D` = la dimensión que declara el modelo: 32 en π0 base, 7 en los ajustados de LeRobot) | `float32` `[50, D]` |
| `noise_seed` | la semilla del ruido inicial | `int64` |

**La acción de π0 base no tiene unidades.** π0 base se preentrenó con varios robots, cada
uno normalizado con sus propias estadísticas y rellenado a 32 dimensiones, y no trae
esas estadísticas. Por eso se guarda la salida cruda `[50, 32]`, en el espacio
normalizado del modelo. Sirve para comparar acciones entre llamadas (distancias,
cambios con la instrucción), no para ejecutarlas en el robot. No se aplica ningún
normalizador: la config de la política no lleva bloque `normalizer`.

Peso aproximado por llamada: ~300 KB de imágenes (dos cámaras 224×224) más ~60 KB de
embeddings y acción. Son unos **0,4 GB** para las 975 llamadas. Una opción
`store: full` (tokens completos, ~9 MB por llamada) queda para un subconjunto, si más
adelante hace falta el detalle por token.

## Configuración y CLI

```yaml
# configs/probe/pi0_base.yaml
seed: 0
device: cuda
policy:                                  # sin `normalizer`: π0 base no trae estadísticas
  type: pi0
  pretrained: lerobot/pi0_base
  cameras: [observation.images.base_0_rgb, observation.images.left_wrist_0_rgb]
  image_size: 224
  torch_dtype: bfloat16                  # ver "GPU"; --dtype float32 lo pisa
  tokenizer: google/paligemma-3b-pt-224
probe:
  scenes: probe/scenes                   # el banco de la etapa 1
  probe_layers: [9]                      # puntos: vision, vlm_layer_09, vlm_final
  noise: per_scene                       # per_scene | fixed
  noise_seed: 0                          # solo con noise: fixed
```

Implementado solo `store: pooled`; `full` queda para cuando haga falta.

Claves opcionales de `probe` para modelos ajustados:

- `camera_map`: traduce las cámaras del banco a las del modelo, si se llaman distinto;
- `scenes`: el banco; `--bank` lo pisa (`--bank probe/scenes_libero`);
- `state_stats`: normaliza el estado con las estadísticas del modelo. Solo influye en la
  acción. La acción no se desnormaliza.

| Config | Modelo | Notas |
|---|---|---|
| `pi0_base.yaml` | `lerobot/pi0_base` | Referencia. |
| `pi0_libero_openpi.yaml` | `hxu612/pi0-libero-base` (receta `pi0_libero` de openpi) | **La comparación válida.** Mismas cámaras y forma de acción que π0 base. |
| `pi0_libero.yaml` | `lerobot/pi0_libero_finetuned_v044` | **No usar para comparar con π0 base** (ver "Resultados"). |

Para preparar `checkpoints/pi0_libero_openpi` (no va en git), bajar de
`hxu612/pi0-libero-base`, revisión `b1c3c46d55ee3085f21b84254bb5751d9ea9108f`,
`model.safetensors` y `assets/physical-intelligence/libero/norm_stats.json`; copiar al
lado el `config.json` de `lerobot/pi0_base`, y generar `state_stats.pt` con
`scripts/export_openpi_state_stats.py`.

**GPU (decisión: la más chica que sirva).** En `bfloat16`, π0 ocupa ~7 GB y cabe en una
2080 Ti de `scylla` (11 GB). Turing no tiene bf16 por hardware, así que PyTorch lo
emula: es más lento, pero solo son ~1600 inferencias. El primer paso de la fase 3 mide en
`scylla`, con un corte chico, el tiempo y la memoria por llamada (PRB-REAL), y compara
los embeddings con una corrida `float32` de las mismas llamadas. Si es demasiado lento o
la diferencia es grande, se pasa a `hydra` (TITAN RTX, 24 GB) en `float32`. La A40 de
`llaima` (bf16 nativo) queda como último recurso, porque es la GPU más escasa.
`Pi0Policy` ya acepta `torch_dtype`, y sin bloque `normalizer` no normaliza.

```bash
# Etapa 1 (GPU para el render)
sbatch slurm/probe_scenes.sbatch          # → probe/scenes/
# Etapa 2 (GPU para π0)
sbatch slurm/probe_pi0.sbatch             # → probe/runs/<job>/
```

## Tests

| Suite | Qué verifica | Marca |
|---|---|---|
| PRB-SC | El banco: una escena por (tarea, semilla), imágenes canónicas y deterministas, `proprio: libero_eef` (8-D, eje-ángulo correcto), `scenes.jsonl` coherente; contra el ManiSkill falso de `test_env_maniskill.py` | `fast` |
| PRB-REC | `RecordingPolicy` sobre `TinyPi0`: la acción es la misma que sin grabar; cada llamada escribe un npz con todas las claves y las formas declaradas; `records.jsonl` y `run.json` completos | `fast` |
| PRB-NOISE | Mismo `noise_seed` → misma acción; ruido `per_scene` igual para todas las instrucciones de una escena | `fast` |
| PRB-HOOK | Cada hook del backbone se dispara una vez por llamada (no en los pasos de denoising); los hooks se retiran al terminar | `fast` |
| PRB-INV | `emb.vision` no cambia al cambiar la instrucción (igualdad exacta en la misma escena) | `fast` + `heavy` |
| PRB-GRID | La grilla recorre escenas × instrucciones con `matched` correcto, y los cortes `--scenes`/`--instructions` | `fast` |
| PRB-PRO | LIBERO-PRO: `matched` por `env_ids`, el `language` como lo deriva LIBERO, el pool de `lan`/`task` (con instrucciones repetidas juntas) y la revisión estática de los estados iniciales | `fast` |
| PRB-REAL | Con π0 real: formas de cada punto, `L = 816`, tiempo por llamada, memoria | `heavy` (cluster) |

PRB-INV además valida que los hooks capturan lo que dicen: si `vision` cambiara con el
texto, el punto estaría mal ubicado.

## Fases

1. ✅ **Banco de escenas:** preset `libero_eef` (`vla_env/maniskill.py`, MS-13),
   `scripts/probe_scenes.py`, `configs/probe/scenes_tabletop.yaml`,
   `slurm/probe_scenes.sbatch` y PRB-SC-01…05 (`packages/vla_env/tests/test_probe_scenes.py`).
   En el cluster (job 42361, `scylla`, 1 min): 65 escenas de 13 tareas, ninguna falla;
   la cámara de muñeca y el estado (eje-ángulo con norma ≈ π, gripper hacia abajo) son
   correctos.
2. ✅ **Puntos de sonda y `RecordingPolicy`:** `vla_learner/probe.py`,
   `Pi0Policy.act_with_probes`, `_LeRobotPi0Model.probe` y PRB-REC/NOISE/HOOK/INV/GRID
   (`packages/vla_learner/tests/test_probe.py`, `fast`), contra un π0 falso con la
   estructura de módulos de LeRobot.
3. ✅ **Corrida real** (`scripts/probe_pi0.py`, `configs/probe/pi0_base.yaml`,
   `slurm/probe_pi0.sbatch`). Corte chico en `scylla` (job 42362, 2080 Ti, `bfloat16`):
   **6,9 GiB** de pico, ~5 s por escena con 3 instrucciones y ~5 min de carga del
   modelo. PRB-REAL verificado a mano sobre esos registros: `vision` idéntico entre
   instrucciones de la misma escena (PRB-INV con el modelo real), el backbone sí cambia
   con el texto, la acción es finita con forma `[50, 32]`. Grilla completa: job 42363
   (975 llamadas, 13 min, 8,41 GiB de pico).
   Con modelos ajustados a LIBERO: jobs 43103 (descartado) y 43219 (ver "Resultados").
   En escenas de LIBERO: jobs 43364/43366/43367. En LIBERO-PRO: bancos 43510–43512,
   corridas 43527–43534 (`yodaxico`).
4. **Análisis** *(pendiente)*: `scripts/probe_analysis.py` con matrices de similitud
   coseno (escena × instrucción), proyección PCA/UMAP por punto de sonda, y la distancia
   entre acciones generadas. **Centrar antes de comparar:** en el corte chico, los
   promedios de la capa 9 tienen coseno 0,999 entre escenas e instrucciones, porque una
   componente común domina el promedio. Hay que restar la media del conjunto (o
   estandarizar) antes de medir similitudes; en `vlm_final` las diferencias ya se ven sin
   centrar (coseno ~0,96 entre instrucciones y ~0,82 entre escenas).

**Desvíos respecto del plan inicial:**

- `vision` se captura en el proyector y no en `get_image_features`, que es un método y
  no admite hooks.
- Sin normalizador, `Pi0Policy` usa la dimensión de acción que declara el modelo
  (`output_features`) en vez de `max_action_dim`: LeRobot recorta la acción a esa
  dimensión y la sonda fallaba con los modelos de 7 (job 43100). PRB-GRID-06.
- Solo `store: pooled` (la decisión tomada); `full` no está implementado.
- La comparación `bfloat16` contra `float32` queda pendiente: `float32` no cabe en la
  2080 Ti. Se hace en `hydra` si el análisis lo pide.

## Resultados

Primera lectura, sobre las 975 llamadas y con una sola semilla de ruido por escena. Cada
celda dice qué porcentaje de la variación explica **la escena / la instrucción / la
combinación de ambas** (descomposición de varianza a dos vías). Los datos y la
tabla completa están en `results/probe/` (empaquetados sin pérdida con
`scripts/probe_pack.py`; tabla de `scripts/probe_compare.py`). Las similitudes y
proyecciones siguen en la fase 4.

| Punto | π0 base (job 42363) | π0 LIBERO, openpi (job 43219) |
|---|---|---|
| `vision`, cada cámara | 100 / 0 / 0 | 100 / 0 / 0 |
| `vlm_layer_09`, `text` | 0,1 / 99,7 / 0,2 | 0,4 / 99,4 / 0,2 |
| `vlm_layer_09`, `text`, sin controles | 3,0 / 94,2 / 2,9 | 10,1 / 86,9 / 3,0 |
| `vlm_layer_09`, `all` | 75,1 / 18,7 / 6,3 | 95,0 / 3,2 / 1,8 |
| `vlm_final`, `all` | 46,2 / 9,0 / 44,7 | 78,1 / 3,9 / 18,0 |
| `action_raw`, 7 primeras dimensiones | 59,6 / 3,9 / 36,5 | 93,2 / 0,7 / 6,1 |

En estas escenas, el modelo ajustado depende más de la imagen y menos de la instrucción.
Las dos corridas tienen imágenes, tokens y ruido idénticos (comprobado). Límites:

- Las escenas son de ManiSkill, fuera de lo que vio el modelo en LIBERO: no muestra que
  ignore el texto en general.
- En la acción, "escena" incluye también el ruido y el estado. Además, el estado va
  normalizado solo en el modelo ajustado, y una dimensión del gripper queda a 4,8
  desviaciones de la media de LIBERO. Los embeddings no dependen de eso.

### En escenas de LIBERO

Mismos modelos, misma grilla (13 tareas × 5 semillas, 15 instrucciones), escenas de
LIBERO: banco en el job 43364 (`configs/probe/scenes_libero.yaml`), π0 base en el 43366 y
π0 LIBERO en el 43367. Imágenes, tokens y ruido idénticos entre modelos. Datos en
`results/probe_libero/`. Escena / instrucción / combinación, en %:

| Punto | Modelo | ManiSkill | LIBERO | Solo `libero_goal` |
|---|---|---|---|---|
| `vlm_layer_09`, `all` | base | 75 / 19 / 6 | 67 / 27 / 6 | 22 / 75 / 2 |
| | LIBERO | 95 / 3 / 2 | 65 / 30 / 6 | 31 / 65 / 5 |
| `vlm_final`, `all` | base | 46 / 9 / 45 | 36 / 21 / 43 | 11 / 69 / 19 |
| | LIBERO | 78 / 4 / 18 | 23 / 45 / 32 | 4 / 90 / 7 |
| `action_raw`, 7 primeras | base | 60 / 4 / 37 | 60 / 9 / 31 | 49 / 28 / 24 |
| | LIBERO | 93 / 0,7 / 6 | 54 / 25 / 22 | 10 / 81 / 9 |

El modelo ajustado **sí** responde al texto en las escenas con las que se entrenó, y más
que π0 base; en ManiSkill apenas lo hace. Límites: cambian a la vez las imágenes y las
instrucciones entre ManiSkill y LIBERO, así que no se separa el efecto de cada una; en
`libero_goal` las escenas se parecen mucho entre sí, lo que baja la parte de la escena por
construcción; las instrucciones son 13 de 40; es una sola semilla de ruido; y
estas tareas probablemente están en los datos con que se ajustó el modelo.

### En LIBERO-PRO

[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) perturba las tareas de LIBERO. Se
usaron cuatro perturbaciones, **una grilla por perturbación** con las mismas 13 tareas ×
5 semillas, los mismos 2 controles y los mismos dos modelos:

| Grilla | Imagen | Instrucciones |
|---|---|---|
| `object` | objetos con otro aspecto (otro color u otro modelo) | las de LIBERO |
| `swap` | objetos intercambiados de lugar | las de LIBERO |
| `lan` | la de LIBERO | reescritas con otras palabras (`(:language ...)` del bddl perturbado) |
| `task` | la de LIBERO | otra tarea en la misma escena |

Como los `scene_id`, el ruido por escena y el estado del robot son los de LIBERO, cada
llamada perturbada tiene una gemela en `results/probe_libero/`. Datos y análisis:
`results/probe_libero_pro/` y `notebooks/probe_libero_pro_analisis.ipynb`.

Distancia de cada llamada a su gemela de LIBERO, dividida por la de un cambio real
(otra instrucción de tarea; en la imagen, otra tarea de la misma suite):

| Perturbación | `vlm_final.all`, base | `vlm_final.all`, LIBERO | acción, base | acción, LIBERO |
|---|---|---|---|---|
| objetos | 0,74 | 0,82 | 0,42 | 0,53 |
| posiciones | 0,96 | 0,89 | 0,55 | 0,62 |
| instrucción reescrita | 0,60 | **0,22** | 0,67 | **0,27** |
| tarea nueva | 0,65 | 0,57 | 0,65 | 0,52 |

- **π0 LIBERO reconoce las paráfrasis:** la original es la instrucción más cercana el
  98,5 % de las veces en `vlm_final.all` (π0 base: 73 %).
- **Pero a menudo no nota la tarea nueva.** En el 48 % de los casos, su acción con la tarea
  nueva queda más cerca de la de la tarea vieja que de cualquier otra (al azar: 7,7 %). Con
  "turn off the stove", "open the bottom drawer" o "put the left moka pot on the stove" da
  casi la acción de la tarea original (relativa 0,06–0,10).
- **π0 base no separa paráfrasis de tarea nueva:** las dos lo mueven ~0,65.
- **Perturbar la escena no cambia cuánto pesa el texto:** la razón instrucción/imagen de
  π0 LIBERO en `vlm_final.all` pasa de 1,33 a 1,39 (objetos) y 1,41 (posiciones).

Es la acción del primer chunk, no el éxito en el ambiente.

**Instalación fuera de uv.** LIBERO-PRO no entra en el lock: su código queda fijado al
commit `eafdb809` en `.libero_pro/code`, y los bddl y estados iniciales de las
perturbaciones al revision `c86fc3b8` del dataset `zhouxueyang/LIBERO-Pro`, en
`.libero_pro/hf` (ignorados por git; pasos en `docs/probe/README.md`).
`scripts/probe_libero_pro.py setup` arma, sin importar LIBERO:

- una raíz por perturbación de escena (`object`, `swap` y `orig` como control) donde cada
  suite (`libero_goal`, …) apunta a los archivos perturbados, con su `config.yaml` de LIBERO.
  Así el ambiente `type: libero` de siempre carga la escena perturbada con los mismos
  `env_id`;
- un paquete `libero` (`.libero_pro/py`) que ejecuta el `__init__` de LIBERO-PRO y toma sus
  submódulos del clon, con dos ajustes para el venv de `vla_env`: `gym` → `gymnasium` (como
  hf-libero) y `get_assets_path` (lo usa `LiberoEnvironment`).

**Estados iniciales.** LIBERO los lee con `torch.load` y `weights_only=False`, o sea, como
pickles. Los de LIBERO-PRO vienen de un tercero. Por eso `setup` los revisa sin cargarlos
(`pickletools`) y corta si alguno importa algo más que lo necesario para armar un arreglo
de numpy (PRB-PRO-05). Pasan los 200 archivos. Recién entonces el sbatch deja que
torch ≥ 2.6 los cargue (`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`).

**Bancos.** `object` y `swap` se renderizan con
`PERT=<p> sbatch slurm/probe_scenes_libero_pro.sbatch` (jobs 43510–43512, `hydra`).
`orig` es el control: con el código de LIBERO-PRO y los archivos originales, 53 de las
65 escenas son idénticas bit a bit al banco de LIBERO. En las otras 12 cambian como
mucho 6 valores de pixel, en 1 nivel de 255 (render de otra GPU). `lan` y `task` copian
el banco de LIBERO y cambian solo el pool (`probe_libero_pro.py derive`). En `task`, dos
tareas de `libero_spatial` (3 y 7) reciben la misma tarea nueva. Como π0 no puede
distinguirlas, quedan en una sola instrucción con los dos `env_ids`, y esa grilla tiene
14 columnas. `matched` reconoce la instrucción propia también por `env_ids` (PRB-PRO-01).

**GPU.** Las corridas fueron en `yodaxico` (GTX 1080 Ti, `bfloat16`; jobs 43527–43534):

- `scylla` y `hydra` tenían CUDA roto: `cuInit` devolvía 999 con el driver 610 / 580;
- π0 no cupo en los 8 GB de `ventress` (OOM).

Antes se comparó un corte chico de LIBERO contra la corrida original de la 2080 Ti
(job 43526). Los embeddings dieron idénticos bit a bit. La acción se movió el 0,2 % de lo
que se mueve al cambiar de instrucción. Las grillas se comparan directamente con
`results/probe_libero/`.

### Modelo descartado

**`lerobot/pi0_libero_finetuned_v044` (job 43103).** Sus pesos no
parecen descender de `lerobot/pi0_base`: el coseno entre ambos es ≈ 0 en casi todas las
matrices revisadas, `lm_head` (atado a `embed_tokens`) parece recién inicializado y los
embeddings de la capa 9 tienen norma ~100.000 (~230 en π0 base). Casi toda su variación
interna depende de la instrucción (99,7 % en `vlm_final`, `all`). La causa no está
confirmada. `lerobot/pi0_libero_base` tiene el mismo problema. Sí resolvió 6 de 8
episodios de LIBERO (job 35609). **Antes de comparar con otro modelo ajustado, revisar el
coseno de sus pesos con los de π0 base:** en `hxu612/pi0-libero-base` es ≥ 0,99 en los 14
tensores revisados (los primeros 65.536 valores de cada uno).

## Riesgos

- **π0 base sin ajustar.** π0 base nunca vio estas escenas ni este robot con estas
  cámaras, y su acción no tiene unidades (ver "Qué se guarda"). Los embeddings del
  backbone sí son informativos: PaliGemma es genérico, y la sonda mide cómo responde.
- **`panda_wristcam` en tareas que no lo declaran.** Varias tareas `tabletop` listan solo
  `panda`. ManiSkill avisa pero suele funcionar, porque es el mismo brazo. Si alguna
  falla, se usa solo la vista general y la ranura de muñeca queda enmascarada.
- **bf16 emulado en Turing.** Puede ser lento o diferir de `float32`. Se mide antes de
  la grilla completa (ver "GPU").
- **Nombres internos de LeRobot.** Los hooks dependen de la versión 0.4.4 fijada en el
  extra `pi0`. Quedan aislados en `_LeRobotPi0Model` y los cubre PRB-REAL.
- **El promedio pierde el detalle por token.** Por ejemplo, no se puede ver a qué parte
  de la imagen atiende el texto. Si hace falta, `store: full` sobre un subconjunto.

## Decisiones

| Pregunta | Decisión |
|---|---|
| ¿Qué es "la acción que se le pidió"? | La **instrucción** en lenguaje. "La acción generada" es el chunk que devuelve π0. |
| ¿Qué checkpoint? | **`lerobot/pi0_base`**, y después **`hxu612/pi0-libero-base`** como π0 ajustado a LIBERO. La acción se guarda cruda (`[50, 32]`). |
| ¿Embeddings completos o promediados? | **Promediados por tipo de token** (`store: pooled`); `full` queda disponible para un subconjunto. |
| ¿Qué GPU? | **La más chica que sirva:** 2080 Ti de `scylla` en `bfloat16`, medida primero; si no sirve, `hydra` en `float32`. |
| ¿Qué capa intermedia? | La **capa 9 de 18** de Gemma (elegida por el agente; configurable). |
