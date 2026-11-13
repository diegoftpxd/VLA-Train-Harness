# LaST-R1 en el harness: plan de implementación

Plan para entrenar con **GRPO** el modelo **LaST-R1** sobre LIBERO, primero en el
ambiente real y después en el world model. LaST-R1 es una VLA con razonamiento latente
en un espacio de embeddings, no de lenguaje: Qwen3-VL-4B con "CoT latente" sobre la
dinámica física y acciones tokenizadas. Es el primer modelo del harness que **razona
antes de actuar** y que **tiene log-prob y cabeza de valor**.

Este documento es la especificación del cambio. Si al implementar hay que desviarse,
se actualiza este documento y `Learner Design.md` en el mismo cambio, como pide
`CLAUDE.md`.

**Estado (2026-11-12, rama `LaST-R1`):**

- ✅ **Fase 1 (local):** `LastR1Policy`, `LastR1Processor`, `TinyLastR1Model`, suite LAST-01…12 + POL + OBS (`fast`). Cambio de contrato: `VLAPolicy.LOG_PROB_NEEDS_EXTRAS` (POL-09).
- 🟡 **Fase 2 (código hecho, falta el cluster):** `last_r1_qwen.py` sobre `transformers` de PyPI (sin fork), extra `last-r1` (venv `.venv-last`), LAST-H01/H03/H04/H05 (`heavy`) y `slurm/last_r1_check.sbatch`.
- ✅ **Fase 3a (local):** `SuccessRewardModel` y `ScoreItem.info` en Core (bloque `reward:`), `EpisodeOutcomeAdvantage` (`group_outcome`), `collect_env_episodes`/`EnvEpisodeSource` y `StartRotation`. Suites RWD-SUC, ADV-GO, DATA-EP.
- ✅ **Fase 4, protocolo y lazo (local):** `WorldModel.rollout_step` (WM-14…18, en Reach, el fake de Core, `VideoWorldModel` y el cliente), `Core.simulate_step` (CORE-06/07, SIMS) y `collect_world_model_episodes`/`WorldModelEpisodeSource`: el Learner conduce reset real → act → `simulate_step` → act… E2E-WM-03 (`slow`) con procesos `vla-env`/`vla-wm` reales. Falta la corrida en el cluster: `slurm/last_r1_grpo_wm.sbatch` (2 GPUs).
- 🟡 **Corrida de cluster de las fases 2 y 4:** `slurm/last_r1_full.sbatch` hace todo en un job de dos GPUs (QOS `regular`): LAST-H*, tasa de éxito en LIBERO del RL publicado y del warmup (línea base), WMAP `replay,effect` del WM en paralelo, el lazo cerrado con el warmup guardando cuadros imaginados (`scripts/wm_closed_loop_debug.py`, suite WMDBG en `fast`), GRPO con LoRA desde el warmup y la tasa de éxito del checkpoint resultante. `data.tasks` de `configs/last_r1_grpo_wm.yaml` ya lista las 10 tareas de `libero_spatial`.
- Fase 5 (crítico): sin empezar.

**Desvío respecto del plan:** el lazo cerrado no usa la opción 2 tal cual (un latente de partida por `simulate`), sino `rollout_step` batcheado sobre latentes distintos: en un grupo GRPO cada secuencia diverge desde el primer chunk (ver `World Model Design.md`, "Decisiones abiertas").

Referencias:

- Paper: *LaST-R1: Reinforcing Robotic Manipulation via Adaptive Physical Latent
  Reasoning*, [arXiv 2604.28192](https://arxiv.org/html/2604.28192v2).
- Código: [CHEN-H01/LaST-R1](https://github.com/CHEN-H01/LaST-R1) (MIT, sobre veRL y
  SimpleVLA-RL).
- Pesos: [`chenhao01/LaST-R1`](https://huggingface.co/chenhao01/LaST-R1). Por suite de
  LIBERO hay un warmup *one-shot* (`LaST-R1-Warmup/last-r1-warmup-libero_<suite>-oneshot`)
  y uno post-RL (`LaST-R1-RL/last-r1-rl-libero_<suite>`). Son pesos completos (no LoRA),
  ~9,7 GB en bf16 cada uno.

---

## 1. Qué es LaST-R1 (lo que hay que reproducir)

Datos leídos del paper y del código publicado (`rob_rollout.py`, `dp_rob.py`,
`modeling_qwen3_vl.py`, `action_tokenizer.py`, `libero_utils.py` y
`run_libero_rl_training.sh`).

### 1.1 Arquitectura

| Pieza | Valor |
|---|---|
| Backbone | Qwen3-VL-4B: texto de 36 capas con `hidden_size` 2560 y visión SigLIP2 (24 capas, patch 16, merge 2). bf16 |
| Entrada | **Solo** la cámara `agentview`, 256×256 rotada 180°. Center crop del 90 % y resize de vuelta a 256. Instrucción de LIBERO literal. **Sin propiocepción** (`use_proprio=False`) |
| Prompt | Chat template de Qwen: `<\|im_start\|>user\n<\|vision_start\|><\|image_pad\|><\|vision_end\|>{instrucción}<\|im_end\|>\n<\|im_start\|>assistant\n`, con padding a la izquierda hasta 95 tokens |
| Cola fija | `<latent_start>`, luego 4 × (`<latent_pad>`, `<latent_pad>`, `<latent_end>`), luego 56 posiciones de acción |
| Tokens especiales | `<action_k>` = 151669 + k (k = 0…255); `<latent_start>` = 151925; `<latent_end>` = 151926; `<latent_pad>` = 151927. Vienen en el tokenizer del checkpoint |
| Latentes | Hasta 8 vectores de 2560 dimensiones. Se generan **autorregresivamente, al estilo Coconut**: el último estado oculto se usa como embedding de entrada del paso siguiente, sin proyección ni ruido |
| Corte del razonamiento | Al final de cada grupo de 2 latentes se calculan los logits de `<latent_end>`. Se muestrea uno de los 4 grupos y el largo queda en {2, 4, 6, 8}. Los grupos que no se usan se **enmascaran** en la atención; no se sacan, así que las posiciones no cambian |
| Acciones | Una sola pasada final con **56 embeddings en cero** en paralelo (chunk de 8 × 7 dims). Logits sobre los 256 bins; muestreo con temperatura 1,6 |
| Decodificación | Bin k → `bin_centers[255 − k]` en [−1, 1] (los bins 0 y 1 dan el mismo valor). Gripper: `1 si x ≥ 0,5 si no 0`. Desnormaliza con q01/q99 de `statistics.json` (máscara: las 6 primeras dimensiones; el gripper queda en 0/1). En el ambiente: 0 → +1 (cerrado), 1 → −1 (abierto) |
| Cabeza de valor | MLP 2560 → 512 → 256 → 128 → 1 (ReLU) sobre el estado oculto de la salida de `<latent_end>` del grupo elegido. Viene en el checkpoint (`value_head.*`) |
| Ejecución | Se ejecuta el chunk entero de 8 acciones y se vuelve a planificar. Antes de la primera observación, 10 pasos no-op (nuestro `LiberoEnvironment` ya hace los 10 de asentamiento) |

### 1.2 Su RL (LAPO)

Tiene tres partes estocásticas, cada una con su razón de importancia:

- **Acción:** `log π(C_t)` es la suma de las log-probs de los 56 tokens (softmax sobre
  los 256 bins, con temperatura).
- **Corte:** razón categórica sobre `<latent_end>`.
- **Latentes:** se tratan como una gaussiana isotrópica centrada en la salida actual:
  `r^z = exp(−‖z_old − z_θ‖² / 2σ²)` con σ = 10.

Cada razón se recorta por separado (PPO, ε de 0,2 a 0,28). La ventaja sale de **GAE**
con la cabeza de valor (γ = 0,99, λ = 0,95). La recompensa es **éxito binario × 5** en
el último paso. Usan `kl_coef` 0 y entropía 0. Pesos de la pérdida: acción 1,0, corte
1,0 y latente 0,1. Entrenaron en 8×H20.

GRPO aparece solo como baseline en el paper. Su `core_algos.py` trae
`compute_grpo_outcome_advantage`, pero el script publicado usa `gae` con
`n_samples=1`.

### 1.3 Detalles del código original que **no** copiamos

1. **La distribución del corte no coincide con la log-prob que guardan.** Muestrean
   con un softmax **entre los 4 grupos**, pero guardan un `log_softmax` sobre **todo
   el vocabulario** en `<latent_end>`. Eso sesga la razón de PPO. Nosotros usamos el
   mismo softmax entre grupos para muestrear y para la log-prob.
2. **La log-prob de acción se calcula sobre cortes de logits distintos** en el
   rollout (`logits[..., -320:-64]`) y en la actualización (`action_0_id :
   action_0_id + 256`). No pudimos confirmar si coinciden. Nosotros usamos un solo
   cálculo, verificado por LAST-04.
3. **Estadísticas:** su rollout lee la **primera** clave de `statistics.json`
   (`libero`) sin mirar `unnorm_key`. Nosotros la leemos explícitamente
   (`policy.unnorm_key`, por defecto `libero`).

---

## 2. Cómo entra LaST-R1 al Learner (resumen)

LaST-R1 no se puede partir en backbone y cabeza: el razonamiento latente, el corte y el
decodificado de acciones comparten el mismo transformer y el mismo caché. Por eso,
igual que `OpenVLAPolicy` y `Pi0Policy`, se implementa como **adaptador directo de
`VLAPolicy`** en `policy/adapters/last_r1.py`. Todo lo específico de Qwen y
`transformers` queda en un envoltorio (`_QwenLastR1Model`) que se importa solo en
`from_pretrained`.

```
LastR1Policy(VLAPolicy)                          policy/adapters/last_r1.py
├── processor: LastR1Processor                   imagen agentview + prompt → ModelInput
├── model: _LastR1Model (contrato abajo)         Qwen real o un doble diminuto en los tests
├── action_stats (buffers q01/q99/máscara)       viajan en el state_dict
└── config: temperature, sigma_latent, ...
```

### 2.1 Capacidades

`{LOG_PROB, ENTROPY, VALUE}`. Es el primer adaptador real que habilita **GRPO** (solo
necesita `LOG_PROB`) y también **PPO con GAE**, que usa la cabeza de valor: eso sería
reproducir LAPO. `chunk_size = 8` y `action_dim = 7`. La entropía cubre solo las partes
discretas (tokens de acción y corte), porque la de los latentes no está definida.

### 2.2 `LastR1Processor`

- `required_cameras = ["observation.images.base_0_rgb"]`, que es la canónica que
  `configs/env/libero.yaml` mapea a `agentview_image`. **No vuelve a rotar:** `vla-env`
  ya entrega la imagen rotada 180° (MAP-04), igual que `get_libero_image` en su código.
  Hay que confirmarlo en la fase 2 (LAST-H02).
- `float32` CHW en [0, 1] → center crop del 90 % → resize a 256 → `uint8` → procesador
  de Qwen (`AutoProcessor` del checkpoint, mean = std = 0,5) → `pixel_values` e
  `image_grid_thw`.
- Arma el prompt con el chat template y el padding a la izquierda (95 tokens) y le
  agrega la cola fija de §1.1. Devuelve `ModelInput` con `input_ids`,
  `attention_mask`, `pixel_values` e `image_grid_thw`.
- En los tests usa un tokenizer y un procesador falsos, como `Pi0Processor`.

### 2.3 `act(inputs, deterministic)`

1. Prefill hasta `<latent_start>`, con caché.
2. Cuatro grupos, cada uno con 2 pasos latentes (el estado oculto vuelve como
   `inputs_embeds`), los logits de `<latent_end>` y un paso con el embedding de
   `<latent_end>`. Se guarda el estado oculto de cada `<latent_end>` para la cabeza de
   valor.
3. Corte: `g ~ Categorical(softmax(end_logits[:, :, latent_end_id] / T))` entre los 4
   grupos. Con `deterministic=True` se usa la regla `first` del original: el primer
   grupo con probabilidad ≥ 0,99; si no hay, el argmax.
4. Pasada final con 56 embeddings en cero y la máscara de grupos activos. Se muestrea
   cada token sobre los 256 bins con temperatura `T`, o se usa argmax.
5. Decodifica a acciones reales `[B, 8, 7]` según §1.1. El gripper se mapea a la
   convención de `vla-env` (−1 abierto, +1 cerrado).
6. Devuelve:
   - `log_probs = Σ log p(tokens) + log p(g)`. El término latente vale 0 en el rollout
     porque `z_old = z_θ_old`.
   - `values = V(h_end[g])`.
   - `extras` con todo lo necesario para reevaluar sin volver a tokenizar:

| clave de `extras` | forma | dtype | qué es |
|---|---|---|---|
| `action_tokens` | `[56]` | int64 | bins elegidos (0…255) |
| `latents` | `[8, 2560]` | bf16 → se guarda en float32 o bf16 | `z_old` |
| `latent_group` | `[]` | int64 | grupo de corte elegido (0…3) |

   Las acciones reales **no** se pueden volver a pasar a tokens: el gripper está
   binarizado y los bins 0 y 1 colapsan. Por eso `evaluate_actions` usa
   `extras["action_tokens"]`, no `actions`. El collector ya guarda los `extras` por
   fila y `GRPO.loss` se los pasa a `evaluate_actions`, así que no hace falta cambiar
   el Learner. Cada fila agrega ~40 KB por los latentes en float16.

### 2.4 `evaluate_actions(inputs, actions, extras)`, con gradientes

*Teacher forcing* en una sola pasada sobre la secuencia completa:

- prompt;
- `<latent_start>`;
- en las posiciones de latente, los **`z_old` guardados como `inputs_embeds`** (en
  su convención, el latente de la posición i es el estado oculto de la posición
  i − 1);
- los `<latent_end>`;
- los 56 ceros de acción;
- la máscara de grupos activos según `latent_group`.

De esa pasada salen los z_θ (estados ocultos en las posiciones previas a cada latente),
los logits de corte de los 4 grupos, los logits de acción y `h_end` para el valor. Con
eso:

```
log π = Σ_j log softmax(action_logits_j / T)[action_tokens_j]          # acción
      + log softmax(end_logits / T)[latent_group]                       # corte
      − Σ_{i activos} ‖z_old_i − z_θ_i‖² / (2 σ²)                       # latentes
```

Al pasar por `GRPO`/`PPO`, `exp(logπ_θ − logπ_old)` da exactamente
`r^a · r^end · r^z` de LAPO, porque `logπ_old` tiene el término latente en 0.

**Diferencia con LAPO:** nuestro `clipped_surrogate` recorta **una sola razón conjunta**
y LAPO recorta cada componente con su peso. Para empezar alcanza. Si la razón conjunta
se dispara (`clip_fraction` alto), se agrega en la fase 3 un `component_log_probs` en
`ActionEvaluation.extras` y una variante `LatentGRPO` que recorta por componente con
pesos 1,0 / 1,0 / 0,1. Es aditivo y no toca a los demás algoritmos.

### 2.5 `imitation_loss(inputs, actions)`

**Solo SFT de acciones:** cross-entropy sobre los 56 tokens de acción. Los latentes se
generan con el propio modelo, sin gradiente, igual que en `act`. Las acciones se pasan a
tokens con el `ActionTokenizer` del original (normaliza con q01/q99 y aplica `digitize`).
La supervisión de latentes contra DINOv3 de su warmup **no se reproduce**: el warmup ya
viene entrenado y publicado. Sirve para BC de ajuste fino, no para preentrenar.

### 2.6 Contrato del modelo envuelto (`_LastR1Model`)

Es lo que `LastR1Policy` le pide a `self.model`: la implementación real con Qwen o un
doble diminuto en CPU para los tests `fast`.

```python
class _LastR1Model(Protocol):
    hidden_size: int
    def generate_latents(self, cond, temperature, deterministic) -> LatentRollout:
        """Prefill + 4 grupos. Devuelve latents [B,8,D], end_logits [B,4] (ya en
        <latent_end>), end_hidden [B,4,D] y el estado necesario para decodificar."""
    def decode_action_logits(self, rollout: LatentRollout, group: Tensor) -> Tensor:
        """Pasada final con la máscara de grupos → logits [B,56,256]."""
    def teacher_forced(self, cond, latents, group) -> TeacherForced:
        """Una pasada con gradiente: z_theta [B,8,D], end_logits [B,4],
        action_logits [B,56,256], end_hidden [B,D] del grupo elegido."""
    def value(self, end_hidden: Tensor) -> Tensor: ...   # [B]
```

### 2.7 Carga, guardado y memoria

- `from_pretrained(checkpoint, unnorm_key="libero", dtype=bfloat16, lora=...)` lee
  `statistics.json`, el `AutoProcessor` y los pesos. En `save_pretrained` se guarda el
  adaptador LoRA (o los pesos completos), `action_stats.pt` y la config, igual que los
  otros adaptadores.
- **Implementación real:** la primera opción es **portar la inyección de latentes
  sobre `transformers` de PyPI** (`Qwen3VLForConditionalGeneration` sin modificar,
  armando nosotros los `inputs_embeds`), sin usar su fork. La cabeza de valor se carga
  aparte desde las claves `value_head.*`. Si el rope 3D de Qwen3-VL (mrope y
  `rope_deltas`) no se deja manejar con `inputs_embeds` y caché sin tocar el modelo,
  la alternativa es tomar su fork de `transformers` como dependencia git fijada por
  commit, igual que hicimos con DiffSynth para `wan`. Se decide en la fase 2 con una
  prueba de factibilidad (LAST-H01).
- **Memoria:**
  - 4,4 B de parámetros en bf16 son ~9,7 GB.
  - Ajuste completo con AdamW: ~70 GB → no entra en nuestro cluster.
  - Por eso se entrena **con LoRA** (`peft`) sobre las proyecciones de atención y MLP
    del texto, más la cabeza de valor completa, con gradient checkpointing y
    `grad_accumulation` (ya existe en `OptimizerManager`). Con `freeze_except` se
    dejan entrenables solo el LoRA y la cabeza.
  - Objetivo: **A40 de 48 GB** (llaima) o **MI210 de 64 GB** (antuco, con un venv
    ROCm). Una TITAN RTX de 24 GB es posible pero justa. Las 1080 Ti y las 2080 no
    sirven (sin bf16 o con poca memoria).
  - `ReferencePolicy` (`clone_frozen`) duplicaría el modelo: usamos `kl_coef: 0`,
    como el original.
- **Dependencias (decidido: ambiente uv aparte):** extra `last_r1` del Learner con
  `transformers==4.57.*`, `accelerate`, `peft` y `qwen-vl-utils` si hace falta. Está
  en conflicto con `openvla` y `pi0` por `transformers` y se declara en
  `[tool.uv].conflicts`. Se instala en un venv propio, igual que `wan`:
  `UV_PROJECT_ENVIRONMENT=.venv-last uv sync --package vla-learner --extra last_r1`.
- **Registro:** `policy: {type: last_r1, pretrained: ..., unnorm_key: libero,
  temperature: 1.6, sigma_latent: 10.0, lora: {r: 32, alpha: 64}, dtype: bfloat16}`.

### 2.8 Estimación de memoria para el ajuste con LoRA

Es una estimación en papel; se confirma con la medición de la fase 2 (punto 6).

**Supuestos:**
- 4,44 B de parámetros. El índice del checkpoint suma 4,83 B porque guarda `lm_head`
  aparte, pero está atado a `embed_tokens`.
- Texto con `hidden` 2560, 36 capas, 32 cabezas de Q y 8 de KV de 128, e
  `intermediate_size` **9728**. Este último es el de Qwen3-4B; hay que confirmarlo en
  el `config.json` del checkpoint.
- LoRA en q, k, v, o, gate, up y down del texto. **La torre de visión queda congelada
  y corre sin gradiente**, porque está antes de todo lo entrenable.
- La secuencia es corta: 95 de prompt + 1 + 12 de latentes + 56 de acción = **164
  tokens**.
- `lm_head` se aplica **solo** a las filas necesarias (256 bins y `<latent_end>`), no
  a las 151 928 de todo el vocabulario.

| Componente | Memoria |
|---|---|
| Pesos congelados en bf16 | **8,3 GiB** |
| LoRA r = 32 (66 M) + cabeza de valor (1,5 M): parámetros, gradientes y AdamW en fp32 (16 B por parámetro) | **1,0 GiB** (r = 16: 0,5; r = 64: 2,0) |
| Activaciones por muestra en `evaluate_actions` | 0,62 GiB sin gradient checkpointing; **0,05 GiB con él** |
| Caché KV del rollout | 23 MiB por ambiente (16 ambientes: 0,4 GiB) |
| Contexto CUDA y fragmentación del allocator | ~1,5 GiB |

**Totales en una GPU, con la política entrenando y haciendo los rollouts:**

| Configuración | Pico estimado |
|---|---|
| r = 32, micro-batch de 8, **con** gradient checkpointing | **~11,5 GiB** |
| r = 32, micro-batch de 8, sin gradient checkpointing | ~16 GiB |
| r = 32, micro-batch de 16, sin gradient checkpointing | ~21 GiB |
| QLoRA (pesos en 4 bits, ~2,3 GiB) + checkpointing | ~5–6 GiB |
| Referencia: ajuste completo con AdamW | ~66 GiB solo de estado, sin activaciones → no cabe |

El batch de GRPO (cientos de filas) vive en CPU y se sube a la GPU por micro-batch con
`grad_accumulation`, así que su tamaño no suma a la GPU. Por fila, los `pixel_values`
ocupan ~1,5 MiB en fp32 y los latentes ~40 KB en bf16. Un batch de 8 ambientes × 30
chunks son unos 360 MiB de RAM.

**Qué GPU sirve:**

| GPU | LoRA bf16 | QLoRA |
|---|---|---|
| A40 48 GB (llaima) / MI210 64 GB (antuco) | Sí, con margen | No hace falta |
| TITAN RTX 24 GB (hydra) | Sí (~11,5–16 GiB). bf16 sin núcleos nativos: más lento | Sí |
| 2080 Ti 11 GB (scylla) | No (8,3 + 1,0 + 1,5 ≈ 11 GiB sin activaciones) | Sí, con riesgo: Turing sin bf16 nativo |
| 1080 Ti 11 GB / 2080 SUPER 8 GB | No | Posible pero no recomendado: sin bf16, el cómputo en fp16 puede desbordarse |

QLoRA cambia los pesos que se usan en la inferencia. La paridad con el original
(LAST-H01) se mide con los pesos en bf16, y la tasa de éxito con QLoRA hay que medirla
aparte antes de entrenar con él. Se agregaría `bitsandbytes` al extra `last_r1`, que en
ROCm (MI210) tiene soporte parcial.

El world model Wan (14,6 GiB) va **en otra GPU**: en la fase 4 son dos GPUs, por
ejemplo dos TITAN RTX o una A40 compartida (14,6 + 11,5 ≈ 26 GiB entran en 48 GB).

---

## 3. Lo que falta fuera del adaptador

El diagnóstico previo identificó cinco bloqueos para RL sobre LIBERO. Con LaST-R1 la
log-prob queda resuelta. Quedan estos:

| # | Problema | Dónde | Fase |
|---|---|---|---|
| P1 | **Recompensa de éxito.** `ScoreItem` no lleva `info`, así que el Reward Model no ve `info["success"]`. Core hoy usa `FakeRewardModel` (distancia en `proprio`), que en LIBERO no tiene sentido | Core | 3 |
| P2 | **GRPO por episodios.** `GroupRelativeAdvantage` normaliza la recompensa **de cada fila** dentro del grupo. Con recompensa de éxito al final, eso castiga los pasos intermedios. Hace falta una ventaja de **resultado por episodio**, repetida en todas sus filas, como en SimpleVLA-RL | Learner | 3 |
| P3 | **Episodios completos.** `collect_env` corta en `num_steps` y reinicia a mitad del batch. GRPO necesita que cada miembro del grupo corra su episodio entero | Learner | 3 |
| P4 | **Tarea y estado inicial por grupo.** `EnvRolloutSource` no pasa `task` (siempre `tasks[0]`). `ResetStartSelector` falla con ambientes declarados | Learner | 3 |
| P5 | **Lazo cerrado en el world model.** `collect_world_model` decide todos los chunks desde la observación inicial y solo entrena el primero | Protocolo, Core, Learner | 4 |
| P6 | **Fidelidad del world model** (fase 7 del WM: WMAP y PERF) sin correr | WM, cluster | antes de la 4 |

---

## 4. Fases

Cada fase cierra con `uv run pytest -m fast`, ruff y pyright en verde y un commit,
como el resto del proyecto. Las fases 1 y 3 se hacen **sin GPU**; las 2, 3b, 4 y 5
necesitan una A40 o una MI210.

### Fase 1 — Adaptador con modelo falso (local, `fast`)

**Archivos:**
- `policy/adapters/last_r1.py`: `LastR1Policy`, `LastR1Processor`,
  `LastR1ActionTokenizer` (port del suyo) y el `Protocol` `_LastR1Model`.
- `testing/fake_last_r1.py`: `TinyLastR1Model`, un transformer de 2 capas en CPU que
  cumple el contrato de §2.6 con caché simple y `D` chico.
- Registro `type: last_r1` en el builder.
- `configs/last_r1_tiny.yaml`.

**Tests** (`tests/test_last_r1.py`, más las suites POL y OBS heredadas):

| ID | Qué verifica |
|---|---|
| LAST-01 | Capacidades `{LOG_PROB, ENTROPY, VALUE}`, `chunk_size` 8 y `action_dim` 7 |
| LAST-02 | `act` devuelve `[B, 8, 7]` en unidades reales: las 6 primeras dims dentro de [q01, q99] y el gripper en {−1, +1} |
| LAST-03 | `deterministic=True` es reproducible; el muestreo con semilla también |
| LAST-04 | **Consistencia de la log-prob:** `act(...).log_probs` == `evaluate_actions(..., extras).log_probs` con los mismos parámetros (atol 1e-5 en float32) |
| LAST-05 | Razón = 1 antes de actualizar; el gradiente llega al LoRA y a la cabeza de valor y no a lo congelado |
| LAST-06 | Término latente: perturbar `z_old` en δ baja la log-prob en exactamente ‖δ‖²/2σ² (solo grupos activos) |
| LAST-07 | Corte: `latent_group` ∈ {0…3}; la máscara deja activos 2(g+1) latentes; la frecuencia empírica coincide con el softmax entre grupos (χ², p > 0,01) |
| LAST-08 | Decodificación: bin k → `bin_centers[255−k]`, bins 0 y 1 iguales, desnormalización q01/q99 con máscara, gripper 0 → +1 y 1 → −1 |
| LAST-09 | Processor: solo `base_0_rgb`, center crop del 90 %, sin rotar; falla con un mensaje claro si falta la cámara |
| LAST-10 | `save_pretrained`/`from_pretrained` con ida y vuelta (estadísticas, config, pesos entrenables) |
| LAST-11 | `imitation_loss` baja en un batch fijo (smoke de SFT de acciones) |
| LAST-12 | `GRPO` y `PPO` aceptan la política (chequeo de capacidades) y dan un paso sin errores con `FakeCoreClient` |

**Cierre:** `fast` en verde, `Learner Design.md` con la sección "Adaptador
`LastR1Policy`" y `Test Learners.md` con la suite LAST.

### Fase 2 — Modelo real y paridad con el original (cluster, `heavy`)

1. **LAST-H01, factibilidad del port:** cargar `last-r1-rl-libero_spatial` con
   `transformers` de PyPI, armar el prefill y los latentes con `inputs_embeds` y caché,
   y comparar contra su código (`_generate_one_step_qwen_oft`) para el mismo input y en
   modo greedy: mismos `latents` (cos > 0,999), mismo corte y mismos tokens de acción.
   Si falla, se cambia al fork fijado por commit (§2.7).
2. Extra `last_r1`, venv `.venv-last` y conflictos en `[tool.uv]`. Se agregan las
   dependencias **tras aprobarlas**.
3. **LAST-H02, imagen:** la `base_0_rgb` de `vla-env` contra `get_libero_image` de su
   código, para el mismo estado inicial. Tienen que ser idénticas o casi (los dos
   rotan 180°).
4. **LAST-H03, LAST-04 con pesos reales en bf16** (tolerancia relativa a fijar con la
   medición).
5. **EVAL con `scripts/eval_success.py`** por Core contra `vla-env` LIBERO
   (`libero_spatial`), con los pesos **RL** y los **warmup**. Los RL tienen que quedar
   cerca de lo publicado (~99 %); los warmup dan la línea base para la fase 3. Se agrega
   `slurm/last_r1_eval.sbatch` (A40 o MI210).
6. Medir memoria y tiempo por chunk (inferencia y `evaluate_actions` con LoRA), que
   fijan `minibatch_size` y `grad_accumulation`.

### Fase 3 — GRPO en el ambiente LIBERO

**3a, local (`fast`/`slow`):**
- **Core, recompensa de éxito (P1):**
  - `ScoreItem` suma `info: dict` (el `info` del `StepResult` siguiente). Es un cambio
    interno de Core y no toca el protocolo del Learner.
  - Nuevo `SuccessRewardModel(coef=5.0)`: devuelve `coef` si `info["success"]` y 0 si
    no.
  - Bloque `reward: {type: success, coef: 5.0}` en el config de Core.
  - Suites RM y una nueva `RWD-SUC` (`fast`).
  - Actualizar `Core Design.md`.
  - El mismo `SuccessRewardModel` sirve en el world model, que ya pone
    `info["success"]` con el clasificador.
- **Learner, ventaja por episodio (P2):** `EpisodeOutcomeAdvantage`, registrado como
  `advantage: {type: group_outcome}`:
  - el retorno de cada episodio es la suma de sus recompensas;
  - se normaliza dentro de su grupo (los episodios con la misma tarea y semilla) y se
    repite en todas las filas del episodio;
  - si el grupo es degenerado (todos éxito o todos fallo), la ventaja es 0.
  - Suite ADV (nuevos casos ADV-GO-01…04).
- **Learner, episodios completos (P3):** `EnvRolloutSource` con `mode: episodes`. Hace
  `reset` de los grupos y corre hasta que **todos** terminan o truncan, sin reiniciar a
  mitad. El tope es `ceil(max_steps / chunk_size)` pasos. `steps_per_batch` deja de
  aplicar en este modo. Suite DATA.
- **Learner, tarea y semilla por grupo (P4):** `data.tasks` (lista o `all`) y
  `data.seeds` (rango). Cada lote rota los pares (tarea, semilla), y los
  `group_size` ambientes de un grupo comparten ese par. En LIBERO, la semilla elige
  `init_states[seed % N]`, así que el grupo arranca exactamente igual. Además,
  `ResetStartSelector` pasa a rotar entre `data.env_ids` en vez de inventar ids. Suite
  DATA. Hay que actualizar `Learner Design.md`: es un cambio chico de builder, sin
  protocolo.
- **E2E local:** GRPO por episodios con `ComposedPolicy` (cabeza `token`) contra
  `vla-env reach` con `success`, con un umbral de mejora como E2E-ENV-02 (`slow`).
  Aísla la lógica nueva del modelo pesado.

**3b, cluster:**
- `configs/last_r1_grpo_libero.yaml` y `configs/core/libero_grpo.yaml`:
  - `group_size: 8`, 8 a 16 procesos `vla-env` LIBERO;
  - `temperature: 1.6`, `clip_ratio: 0.2`, `kl_coef: 0`, `lr: 3e-5` (LoRA);
  - `max_steps` 240 en spatial (el valor del original; nuestro `vla-env` usa 280, así
    que se fija en el config).
- `slurm/last_r1_grpo.sbatch`.
- **Criterio:** partiendo del **warmup** one-shot de `libero_spatial`, la tasa de
  éxito (EVAL) **sube** respecto de la línea base de la fase 2 tras N iteraciones,
  con `approx_kl` y `clip_fraction` acotados. No se busca igualar el 99 % del paper en
  esta fase.

### Fase 4 — GRPO en el world model, en lazo cerrado

Requiere que la fase 7 del WM esté corrida (P6) y que WMAP sea aceptable en la suite
elegida. Wan cubre spatial, object y goal; **no `libero_10`**.

- **Protocolo (P5), opción 2 de `World Model Design.md`:**
  - `rollout` devuelve el `LatentState` final de cada secuencia;
  - `simulate` acepta como `start` un latente devuelto, y opcionalmente una `seed`.
  - Implica actualizar `CoreClient`, `FakeCoreServer`, la suite CORE,
    `Architecture.md`, `Core Design.md` y `World Model Design.md` en el mismo cambio.
- **Learner:** `collect_world_model` en lazo cerrado. Por cada chunk llama a `act`
  sobre la última observación imaginada, guarda **una fila por chunk** con su
  `old_log_prob` y sus `extras`, y avanza con `simulate` desde el latente devuelto.
  Las filas de cada secuencia comparten `episode_id`, así que `group_outcome` funciona
  igual que en el ambiente.
- **Encaje:** el chunk de LaST-R1 (8) coincide con el `native_chunk: 8` de Wan, así que
  cada paso de política es una ventana del modelo.
- **Inicios:** `reset` real de LIBERO por grupo (tarea y semilla, como en la fase 3).
  El `encode` de Wan arranca del cuadro del `reset`, igual que RLinf.
- **Costo:** ~6,6 s por ventana con `max_batch: 2` (job 37632). Un episodio de 240
  pasos son 30 ventanas, ~200 s por cada par de secuencias, así que un grupo de 8
  tarda ~13 min. Política y WM van en GPUs distintas (~10 GB + LoRA, contra 14,6 GiB).
- **Criterio:**
  - la tasa de éxito **en LIBERO real** (EVAL) sube tras entrenar solo en el world
    model;
  - la mezcla `mixed` (ambiente + WM) no empeora contra solo ambiente con el mismo
    tiempo de GPU.

### Fase 5 (opcional) — El crítico

LaST-R1 ya trae lo que se pidió como "modelo crítico que estime E(G_t)": su **cabeza de
valor** sobre `<latent_end>`. Hay dos usos, independientes de GRPO:

1. **PPO + GAE, equivalente a LAPO:** el Learner ya tiene `PPO` y `GAE`, y la política
   declara `VALUE`. Basta un config. Sirve para comparar contra GRPO con el mismo
   presupuesto.
2. **Crítico como *shaping* de recompensa:**
   `r_t = r_éxito + γ V(s_{t+1}) − V(s_t)` en un `ValueRewardModel` de Core. Al ser
   basado en potencial, no cambia la política óptima y da señal densa en episodios
   largos (`libero_10`).
   - Si el crítico es la misma cabeza de valor, vive en el Learner, así que conviene
     calcular el shaping en el Learner (una variante de la ventaja), no en Core.
   - Un crítico separado en Core solo tiene sentido si es un modelo aparte.
   - Se decide con los resultados de la fase 3.

---

## 5. Decisiones abiertas

1. **Port sobre `transformers` de PyPI o fork fijado.** Se decide con LAST-H01. La
   preferencia es el port.
2. **Recorte conjunto o por componente** (`GRPO` o `LatentGRPO`). Se empieza conjunto;
   se cambia si `clip_fraction` o `approx_kl` lo piden.
3. **Dónde vive el crítico de *shaping*** (§4, fase 5).
4. **GPU:** A40 (cola en llaima) o un venv ROCm en antuco (MI210). Al escribir este
   plan, `sfree` mostraba hydra y llaima llenas y antuco libre.
5. **Licencia de los pesos:** HF dice apache-2.0 y el repo dice MIT. Hay que confirmar
   antes de redistribuir checkpoints derivados.

## 6. Riesgos

| Riesgo | Fase | Mitigación |
|---|---|---|
| El rope 3D de Qwen3-VL no admite la inyección de latentes sin el fork | 2 | LAST-H01 lo decide pronto; la alternativa es el fork fijado por commit |
| bf16 en TITAN RTX (Turing) emulado y lento | 2, 3 | Apuntar a A40 o MI210 |
| Torch ROCm en MI210 incompatible con alguna dependencia (flash-attn) | 2 | Usar `sdpa` (el original no fija `attn_implementation`); flash-attn no es obligatorio |
| Memoria de `extras` (latentes de 8×2560 por fila) | 3, 4 | Guardarlos en bf16 (~40 KB por fila); 8 × 30 filas por grupo es poco |
| Grupos degenerados (todo éxito con el modelo RL, todo fallo con un warmup débil) que dan ventaja 0 | 3 | Partir del warmup; filtrar tareas con tasa 0 o 1, como SimpleVLA-RL; monitorear la fracción de grupos degenerados |
| La razón conjunta (con 56 tokens) se sale del recorte | 3 | Monitorear `clip_fraction`; pasar a `LatentGRPO` |
| WM poco fiel: la política aprende a engañar al clasificador | 4 | Requisito WMAP y criterio de éxito medido en LIBERO real, nunca en el WM |
| Diferencias de imagen o gripper con su pipeline | 2 | LAST-H02, LAST-08 y EVAL de los pesos RL contra lo publicado |
