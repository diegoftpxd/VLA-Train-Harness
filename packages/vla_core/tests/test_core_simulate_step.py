"""Imaginación en lazo cerrado (``Core.simulate_step``) y recompensa de éxito.

Suites SIMS (``simulate_step`` directo sobre el ``Core`` con componentes fake) y
RWD-SUC (``SuccessRewardModel``, ``ScoreItem.info`` y el bloque ``reward`` de la
config). Ver ``docs/learner/LaST-R1 Implementation Plan.md`` (fases 3 y 4).
"""

from __future__ import annotations

import numpy as np
import pytest

from vla_common import Action, ActionChunk, serialization
from vla_core.builder import build_reward_model
from vla_core.reward import (
    RewardModel,
    ScoreItem,
    SuccessRewardModel,
    _item_from_wire,
    _item_to_wire,
)
from vla_core.testing.fakes import FakeWorldModel, make_fake_core

pytestmark = pytest.mark.fast


def _chunk(x: float = 0.01, y: float = -0.01) -> ActionChunk:
    return [Action(values=np.asarray([x, y], dtype=np.float32))]


class _Espia(RewardModel):
    def __init__(self) -> None:
        self.llamadas: list[list[ScoreItem]] = []

    def score(self, items: list[ScoreItem]) -> list[float]:
        self.llamadas.append(items)
        return [float(i) for i in range(len(items))]


def test_sims01_un_score_por_paso_y_latente_por_secuencia():
    espia = _Espia()
    core = make_fake_core(reward_model=espia)
    ((_, obs),) = core.reset(["e0"], seed=0)
    pasos = core.simulate_step([obs, obs, obs], [None, None, None], [_chunk()] * 3, True)
    assert len(espia.llamadas) == 1 and len(espia.llamadas[0]) == 3
    assert [p.reward for p, _ in pasos] == [0.0, 1.0, 2.0]
    # El item lleva la observación desde la que se actuó y el info del paso predicho.
    item = espia.llamadas[0][0]
    assert item.observation is obs and "success" in item.info


def test_sims02_encadenar_equivale_a_simulate():
    core = make_fake_core()
    ((_, obs),) = core.reset(["e0"], seed=1)
    completo = core.simulate(obs, [[_chunk()] * 4], with_reward=True)[0]
    observacion, latente = obs, None
    for esperado in completo:
        ((paso, latente),) = core.simulate_step([observacion], [latente], [_chunk()], True)
        assert paso.reward == pytest.approx(esperado.reward)
        assert paso.terminated == esperado.terminated and paso.truncated == esperado.truncated
        np.testing.assert_array_equal(paso.observation.proprio, esperado.observation.proprio)
        observacion = paso.observation


def test_sims03_entradas_invalidas():
    core = make_fake_core(world_model=FakeWorldModel(always_success=True))
    ((_, obs),) = core.reset(["e0"], seed=0)
    with pytest.raises(ValueError, match="observaciones"):
        core.simulate_step([obs, obs], [None], [_chunk()], True)
    with pytest.raises(ValueError, match="secuencia 0"):
        core.simulate_step([obs], [None], [[Action(values=np.zeros(3, np.float32))]], True)
    ((paso, latente),) = core.simulate_step([obs], [None], [_chunk()], True)
    assert paso.terminated and latente.info["done"]
    with pytest.raises(ValueError, match="terminado"):
        core.simulate_step([paso.observation], [latente], [_chunk()], True)


def test_sims04_sin_recompensa_no_llama_a_score():
    espia = _Espia()
    core = make_fake_core(reward_model=espia)
    ((_, obs),) = core.reset(["e0"], seed=0)
    ((paso, _),) = core.simulate_step([obs], [None], [_chunk()], with_reward=False)
    assert paso.reward is None and not espia.llamadas


def test_rwd_suc01_recompensa_de_exito():
    modelo = SuccessRewardModel(coef=5.0)
    obs = make_fake_core().reset(["e0"], seed=0)[0][1]
    items = [
        ScoreItem("t", obs, _chunk(), obs, {"success": True}),
        ScoreItem("t", obs, _chunk(), obs, {"success": False}),
        ScoreItem("t", obs, _chunk(), obs),
    ]
    assert modelo.score(items) == [5.0, 0.0, 0.0]


def test_rwd_suc02_el_info_viaja_por_el_wire():
    obs = make_fake_core().reset(["e0"], seed=0)[0][1]
    item = ScoreItem("t", obs, _chunk(), obs, {"success": True, "wm_steps": 3})
    vuelta = _item_from_wire(serialization.decode(serialization.encode(_item_to_wire(item))))
    assert vuelta.info == {"success": True, "wm_steps": 3}


def test_rwd_suc03_el_step_del_ambiente_pasa_el_info():
    core = make_fake_core(reward_model=SuccessRewardModel(coef=5.0))
    core.reset(["e0"], seed=0)
    (resultado,) = core.step(["e0"], [_chunk(0.0, 0.0)], with_reward=True)
    esperado = 5.0 if resultado.info.get("success") else 0.0
    assert resultado.reward == esperado


def test_rwd_suc04_bloque_reward_de_la_config():
    assert build_reward_model({"type": "fake"}) is None
    modelo = build_reward_model({"type": "success", "coef": 5.0})
    assert isinstance(modelo, SuccessRewardModel) and modelo.coef == 5.0
    with pytest.raises(ValueError, match="desconocidas"):
        build_reward_model({"type": "success", "coeficiente": 5.0})
    with pytest.raises(ValueError, match="desconocido"):
        build_reward_model({"type": "otro"})
