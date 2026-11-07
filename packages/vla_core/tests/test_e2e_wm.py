"""Suite E2E-WM: el Learner real entrena por Core contra un proceso ``vla-wm``.

Es la misma tesis que E2E-ENV-02 —RL en world model con inicios reales hace
avanzar el entrenamiento—, pero con el WorldModel fuera de Core: un proceso
``vla-wm`` (``reach``) que Core consume por la red, armado desde el bloque
``world_model``. El Learner no cambia. ``ReachWorldModel`` imagina exactamente
la dinámica de ``ReachEnvironment`` (REACH-WM-01, WDIST-02), así que valen los
**mismos umbrales** que E2E-ENV-02.

Marcada ``slow``: levanta 16 procesos ``vla-env``, uno ``vla-wm`` y entrena en CPU.
"""

from __future__ import annotations

import pytest
from conftest import ENV_IDS, core_con_procesos
from test_e2e_env import _learner, _policy

from vla_learner.testing.evaluation import success_rate
from vla_learner.types import Batch, RolloutBatch

pytestmark = pytest.mark.slow

GRPO = {
    "type": "grpo",
    "clip_ratio": 0.2,
    "update_epochs": 10,
    "minibatch_size": 256,
    "advantage": {"type": "group_relative"},
}
WORLD_MODEL = {
    "type": "world_model",
    "env_ids": ENV_IDS,
    "sequences_per_start": 8,
    "horizon": 1,
    "num_starts": 8,
}


def test_e2e_wm01_rl_en_world_model_contra_vla_wm(tmp_path) -> None:
    with core_con_procesos(world_model=True) as server:
        learner = _learner(
            server.address, tmp_path, _policy(init_log_std=-0.5), GRPO, WORLD_MODEL, lr=2e-3
        )
        antes = success_rate(learner.policy)
        learner.train(350)
        despues = success_rate(learner.policy)
        assert despues > antes + 0.3 and despues > 0.6


def test_e2e_wm02_mezcla_de_ambiente_y_world_model(tmp_path) -> None:
    datos = {
        "type": "mixed",
        "weights": [0.5, 0.5],
        "sources": [
            {"type": "env_rollout", "env_ids": ENV_IDS, "steps_per_batch": 128, "group_size": 8},
            WORLD_MODEL,
        ],
    }
    with core_con_procesos(world_model=True) as server:
        learner = _learner(
            server.address, tmp_path, _policy(init_log_std=-0.5), GRPO, datos, lr=2e-3
        )
        # Se registra el ``source`` de cada batch sin tocar el Learner.
        fuentes: list[str] = []
        siguiente = learner.data_source.next_batch

        def registrar(policy) -> Batch:  # noqa: ANN001
            batch = siguiente(policy)
            assert isinstance(batch, RolloutBatch)
            fuentes.append(batch.source)
            return batch

        learner.data_source.next_batch = registrar  # type: ignore[method-assign]

        antes = success_rate(learner.policy)
        learner.train(200)
        despues = success_rate(learner.policy)
        assert set(fuentes) == {"env", "world_model"}
        assert despues > antes + 0.3
