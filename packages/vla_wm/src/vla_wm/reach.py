"""``ReachWorldModel``: world model de referencia (``type: reach``).

Definido en ``docs/world-model/World Model Architecture.md``. Imagina la misma
dinámica que el ``ReachEnvironment`` de ``vla_env``, de forma exacta: un punto en
2D debe llegar a una meta. Sirve de **plantilla** de adaptador, de base de las
suites del servidor y la CLI, y de modelo de la integración con Core y el
Learner, donde imaginar y actuar tienen que coincidir (WDIST-02).

Reglas copiadas de ``ReachEnvironment`` (y de ``GymEnvironment``), que
REACH-WM-01 verifica contra el ambiente real:

- la posición se recorta a ``[-BOUND, BOUND]`` tras cada acción;
- éxito si la distancia a la meta es **menor** que ``threshold``; la secuencia se
  corta en esa acción (``terminated``);
- ``max_steps`` cuenta acciones de bajo nivel; al llegar se corta
  (``truncated``), a mitad de chunk si hace falta;
- la observación es la cámara ``front`` (negra, 8×8) y
  ``proprio = [pos_x, pos_y, goal_x, goal_y]``.

``vla_wm`` no depende de ``vla_env``: las constantes se repiten aquí y un test
verifica que coinciden.
"""

from __future__ import annotations

import numpy as np

from vla_common.types import ActionChunk, Observation, StepResult
from vla_common.world_model import (
    LatentState,
    WorldModel,
    WorldModelSpec,
    check_action_sequences,
    check_step_latents,
)

BOUND = 1.0
THRESHOLD = 0.1
TASK = "reach the goal"
IMAGE_SIZE = 8
CAMERA = "front"
TYPE = "reach"


def _observation(pos: np.ndarray, goal: np.ndarray, instruction: str) -> Observation:
    return Observation(
        images={CAMERA: np.zeros((3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)},
        proprio=np.concatenate([pos, goal]).astype(np.float32),
        instruction=instruction,
    )


class ReachWorldModel(WorldModel):
    def __init__(self, max_steps: int = 20, threshold: float = THRESHOLD) -> None:
        # ``threshold=inf`` hace que toda acción cuente como éxito: es lo que usa
        # la fábrica de la suite WM para ``always_success``.
        self._threshold = threshold
        self._spec = WorldModelSpec(
            action_dim=2,
            cameras=[CAMERA],
            max_steps=max_steps,
            native_chunk=1,
            image_size=IMAGE_SIZE,
        )

    @property
    def spec(self) -> WorldModelSpec:
        return self._spec

    def smoke_start(self, seed: int = 0) -> Observation:
        """Un inicio para ``vla-wm --smoke``: el mismo que da ``ReachEnvironment``
        con ``reset(seed=seed)``."""
        rng = np.random.default_rng(seed)
        pos = rng.uniform(-BOUND, BOUND, size=2).astype(np.float32)
        goal = rng.uniform(-BOUND, BOUND, size=2).astype(np.float32)
        return _observation(pos, goal, TASK)

    def encode(self, observation: Observation) -> LatentState:
        if CAMERA not in observation.images:
            raise ValueError(f"falta la cámara {CAMERA!r} en la observación")
        proprio = np.asarray(observation.proprio, dtype=np.float32)
        if proprio.shape != (4,):
            raise ValueError(f"se esperaba proprio [pos, goal] de forma (4,); vino {proprio.shape}")
        return LatentState(
            values=proprio.copy(),
            info={"type": TYPE, "step": 0, "instruction": observation.instruction},
        )

    def rollout(
        self, latent: LatentState, action_sequences: list[list[ActionChunk]]
    ) -> list[list[StepResult]]:
        check_action_sequences(action_sequences, self._spec.action_dim)
        if latent.info.get("type", TYPE) != TYPE:
            raise ValueError(f"latente de otro modelo: {latent.info.get('type')!r}")
        instruction = str(latent.info.get("instruction", TASK))
        inicio = int(latent.info.get("step", 0))
        return [
            self._imaginar(latent, secuencia, instruction, inicio) for secuencia in action_sequences
        ]

    def rollout_step(
        self, latents: list[LatentState], chunks: list[ActionChunk]
    ) -> list[tuple[StepResult, LatentState]]:
        check_step_latents(latents, chunks, self._spec.action_dim)
        salida: list[tuple[StepResult, LatentState]] = []
        for latent, chunk in zip(latents, chunks, strict=True):
            if latent.info.get("type", TYPE) != TYPE:
                raise ValueError(f"latente de otro modelo: {latent.info.get('type')!r}")
            instruction = str(latent.info.get("instruction", TASK))
            (paso,) = self._imaginar(latent, [chunk], instruction, int(latent.info.get("step", 0)))
            siguiente = LatentState(
                values=np.asarray(paso.observation.proprio, dtype=np.float32).copy(),
                info={
                    "type": TYPE,
                    "step": int(paso.info["wm_steps"]),
                    "instruction": instruction,
                    "done": bool(paso.terminated or paso.truncated),
                },
            )
            salida.append((paso, siguiente))
        return salida

    def _imaginar(
        self, latent: LatentState, secuencia: list[ActionChunk], instruction: str, inicio: int
    ) -> list[StepResult]:
        pos = np.asarray(latent.values[:2], dtype=np.float32).copy()
        goal = np.asarray(latent.values[2:4], dtype=np.float32).copy()
        acciones = inicio
        pasos: list[StepResult] = []
        for chunk in secuencia:
            exito = False
            for action in chunk:
                pos = np.clip(pos + np.asarray(action.values, dtype=np.float32), -BOUND, BOUND)
                pos = pos.astype(np.float32)
                acciones += 1
                exito = float(np.linalg.norm(pos - goal)) < self._threshold
                if exito or acciones >= self._spec.max_steps:
                    break
            truncated = not exito and acciones >= self._spec.max_steps
            pasos.append(
                StepResult(
                    observation=_observation(pos, goal, instruction),
                    reward=None,  # la agrega Core
                    terminated=exito,
                    truncated=truncated,
                    info={"success": exito, "wm_steps": acciones, "proprio_predicted": True},
                )
            )
            if exito or truncated:
                break
        return pasos
