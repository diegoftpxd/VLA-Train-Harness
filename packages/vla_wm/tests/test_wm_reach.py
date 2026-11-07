"""Suite WM contra ``ReachWorldModel`` y REACH-WM-01 (``docs/world-model/Test World Model.md``).

REACH-WM-01 compara el modelo con el ``ReachEnvironment`` real: ``vla_wm`` no
depende de ``vla_env`` en runtime, pero en los tests sí lo importa.
"""

from __future__ import annotations

import numpy as np
import pytest

import vla_env.reach as env_reach
from vla_common.testing.contracts import WorldModelContract
from vla_common.types import Action, ActionChunk, Observation
from vla_env.reach import ReachEnvironment
from vla_wm import reach
from vla_wm.reach import ReachWorldModel

pytestmark = pytest.mark.fast


def _make(max_steps: int | None = None, always_success: bool = False) -> ReachWorldModel:
    return ReachWorldModel(
        max_steps=max_steps or 20,
        threshold=float("inf") if always_success else reach.THRESHOLD,
    )


class TestReachWorldModel(WorldModelContract):
    @pytest.fixture
    def make_world_model(self):  # noqa: ANN201
        return _make

    @pytest.fixture
    def sample_observation(self) -> Observation:
        return ReachEnvironment().reset(None, 0)

    @pytest.fixture
    def sample_chunk(self) -> ActionChunk:
        return [Action(values=np.zeros(2, dtype=np.float32))]


def test_reach_wm01_mismas_constantes_que_el_ambiente() -> None:
    assert (reach.BOUND, reach.THRESHOLD, reach.TASK, reach.IMAGE_SIZE) == (
        env_reach.BOUND,
        env_reach.THRESHOLD,
        env_reach.TASK,
        env_reach.IMAGE_SIZE,
    )
    assert ReachWorldModel().spec.max_steps == ReachEnvironment().max_steps
    assert ReachWorldModel().spec.cameras == ReachEnvironment().spec.cameras


@pytest.mark.parametrize("chunk_size", [1, 3, 7])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_reach_wm01_imaginar_es_actuar(seed: int, chunk_size: int) -> None:
    """Misma partida y mismas acciones: el modelo y el ambiente dan, paso a paso,
    la misma observación y las mismas banderas (exacto, es la misma dinámica).
    Cubre el éxito y el corte por ``max_steps`` a mitad de chunk."""
    env = ReachEnvironment()
    inicio = env.reset(None, seed)
    np.testing.assert_array_equal(inicio.proprio, ReachWorldModel().smoke_start(seed).proprio)

    rng = np.random.default_rng(100 + seed)
    # Acciones que apuntan a la meta con ruido: unas secuencias llegan y otras no.
    meta = inicio.proprio[2:4] - inicio.proprio[:2]
    chunks = [
        [
            Action(values=(meta / 12 + rng.normal(0, 0.05, 2)).astype(np.float32))
            for _ in range(chunk_size)
        ]
        for _ in range(30)
    ]

    model = ReachWorldModel()
    imaginados = model.rollout(model.encode(inicio), [chunks])[0]
    for j, imaginado in enumerate(imaginados):
        real = env.step(chunks[j])
        np.testing.assert_array_equal(imaginado.observation.proprio, real.observation.proprio)
        np.testing.assert_array_equal(
            imaginado.observation.images["front"], real.observation.images["front"]
        )
        assert imaginado.terminated == real.terminated
        assert imaginado.truncated == real.truncated
        assert imaginado.info["success"] == real.info["success"]
    # Las dos secuencias terminan en el mismo chunk.
    assert imaginados[-1].terminated or imaginados[-1].truncated


def test_reach_wm01_encode_rechaza_una_observacion_ajena() -> None:
    model = ReachWorldModel()
    obs = ReachEnvironment().reset(None, 0)
    with pytest.raises(ValueError, match="front"):
        model.encode(Observation(images={}, proprio=obs.proprio, instruction=obs.instruction))
    with pytest.raises(ValueError, match="proprio"):
        model.encode(
            Observation(images=obs.images, proprio=np.zeros(3, np.float32), instruction="x")
        )
