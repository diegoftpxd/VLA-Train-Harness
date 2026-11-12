"""GRPO por episodios y el lazo LIBERO → VLA → WorldModel, contra ``FakeCoreClient``.

Suites ADV-GO (``EpisodeOutcomeAdvantage``) y DATA-EP (``collect_env_episodes``,
``collect_world_model_episodes``, ``StartRotation`` y sus fuentes) de
``docs/learner/LaST-R1 Implementation Plan.md``. La política es el LaST-R1
diminuto con una escala de acciones de juguete (el reach de prueba es 2D, así que
se usa una política compuesta de 2 dims donde hace falta la dinámica).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vla_learner.algorithms.advantages import EpisodeOutcomeAdvantage
from vla_learner.algorithms.grpo import GRPO, GRPOConfig
from vla_learner.data.collector import RolloutCollector
from vla_learner.data.sources import EnvEpisodeSource, StartRotation, WorldModelEpisodeSource
from vla_learner.policy import (
    ActionNormalizer,
    ActionStats,
    ComposedPolicy,
    SimpleProcessor,
    TokenActionHead,
)
from vla_learner.testing.data import make_observations
from vla_learner.testing.fake_core import FakeCoreClient
from vla_learner.testing.tiny_backbone import TinyBackbone
from vla_learner.types import ModelInput, RolloutBatch

pytestmark = pytest.mark.fast


def _batch(rewards, episodes, steps, groups) -> RolloutBatch:
    n = len(rewards)
    return RolloutBatch(
        inputs=ModelInput(tensors={"x": torch.zeros(n, 1)}, batch_size=n),
        actions=torch.zeros(n, 1, 2),
        old_log_probs=torch.zeros(n),
        rewards=torch.tensor(rewards, dtype=torch.float32),
        terminated=torch.zeros(n, dtype=torch.bool),
        truncated=torch.zeros(n, dtype=torch.bool),
        episode_ids=list(episodes),
        step_ids=torch.tensor(steps),
        source="env",
        group_ids=torch.tensor(groups),
    )


def test_adv_go01_resultado_por_episodio_repetido_en_sus_filas():
    # Grupo 0: episodio a (3 filas, éxito 5 al final) y b (1 fila, fallo).
    batch = _batch([0.0, 0.0, 5.0, 0.0], ["a", "a", "a", "b"], [0, 1, 2, 0], [0, 0, 0, 0])
    ventajas, retornos = EpisodeOutcomeAdvantage().compute(batch)
    assert torch.allclose(ventajas, torch.tensor([1.0, 1.0, 1.0, -1.0]))
    assert torch.allclose(retornos, torch.tensor([5.0, 5.0, 5.0, 0.0]))


def test_adv_go02_media_sobre_episodios_no_filas():
    # a tiene 3 filas y b una: si la media fuera por filas, b no quedaría simétrico.
    batch = _batch([1.0, 0.0, 0.0, 0.0], ["a", "a", "a", "b"], [0, 1, 2, 0], [0, 0, 0, 0])
    ventajas, _ = EpisodeOutcomeAdvantage(normalize_std=False).compute(batch)
    assert torch.allclose(ventajas, torch.tensor([0.5, 0.5, 0.5, -0.5]))


def test_adv_go03_grupo_degenerado_da_cero():
    batch = _batch([1.0, 1.0, 0.0], ["a", "b", "c"], [0, 0, 0], [0, 0, 1])
    ventajas, _ = EpisodeOutcomeAdvantage().compute(batch)
    assert torch.equal(ventajas, torch.zeros(3))


def test_adv_go04_episodio_en_dos_grupos_es_error():
    batch = _batch([1.0, 0.0], ["a", "a"], [0, 1], [0, 1])
    with pytest.raises(ValueError, match="varios grupos"):
        EpisodeOutcomeAdvantage().compute(batch)


def test_data_ep01_rotacion_de_inicios():
    rotacion = StartRotation(["t1", "t2"], [0, 1, 2], shuffle_seed=0)
    primera = rotacion.next(6)
    assert sorted(primera, key=str) == sorted(
        [(t, s) for t in ["t1", "t2"] for s in [0, 1, 2]], key=str
    )
    assert len(rotacion.next(4)) == 4
    assert StartRotation().next(2) == [(None, None), (None, None)]


def _politica_reach() -> ComposedPolicy:
    stats = ActionStats(
        mean=np.zeros(2, np.float32),
        std=np.full(2, 0.1, np.float32),
        min=np.full(2, -0.2, np.float32),
        max=np.full(2, 0.2, np.float32),
        q01=np.full(2, -0.2, np.float32),
        q99=np.full(2, 0.2, np.float32),
    )
    policy = ComposedPolicy(
        backbone=TinyBackbone(16, seq_len=1),
        action_head=TokenActionHead(16, 2, 1, bins=21),
        processor=SimpleProcessor(["front"]),
        normalizer=ActionNormalizer({"default": stats}, mode="mean_std"),
    )
    policy.act(
        policy.processor(
            make_observations(2, cameras=["front"], seed=0, proprio_dim=4, image_size=8)
        )
    )
    return policy


def test_data_ep02_episodios_completos_en_el_ambiente():
    client = FakeCoreClient(seed=0)
    policy = _politica_reach()
    batch = RolloutCollector(client).collect_env_episodes(
        policy, ["a", "b", "c", "d"], [(None, 1), (None, 2)], group_size=2, max_chunks=50
    )
    assert batch.group_ids is not None
    for ep in set(batch.episode_ids):
        filas = [i for i, e in enumerate(batch.episode_ids) if e == ep]
        pasos = batch.step_ids[filas].tolist()
        assert pasos == list(range(len(filas)))  # sin reinicios a mitad
        ultimo = filas[-1]
        assert bool(batch.terminated[ultimo] or batch.truncated[ultimo])
        assert len({int(batch.group_ids[f]) for f in filas}) == 1
    # Un reset por grupo, con la semilla del grupo para todos sus miembros.
    resets = [kw for nombre, kw in client.calls if nombre == "reset"]
    assert [(r["env_ids"], r["seed"]) for r in resets] == [(["a", "b"], 1), (["c", "d"], 2)]


def test_data_ep03_lazo_ambiente_vla_world_model():
    """1) reset real, 2) la política actúa, 3) un chunk en el WM; y así hasta terminar."""
    client = FakeCoreClient(seed=0)
    policy = _politica_reach()
    batch = RolloutCollector(client).collect_world_model_episodes(
        policy, ["env-0"], [(None, 3), (None, 4)], group_size=3, max_chunks=30
    )
    assert batch.source == "world_model"
    llamadas = [nombre for nombre, _ in client.calls]
    assert llamadas[:2] == ["reset", "reset"]  # un inicio real por grupo
    assert set(llamadas[2:]) == {"simulate_step"}
    pasos = [kw for nombre, kw in client.calls if nombre == "simulate_step"]
    # El primer paso parte de las observaciones reales sin latente; los siguientes,
    # de lo imaginado con el latente devuelto.
    assert all(lat is None for lat in pasos[0]["latents"]) and len(pasos[0]["latents"]) == 6
    assert all(lat is not None for p in pasos[1:] for lat in p["latents"])
    assert len(set(batch.episode_ids)) == 6
    assert batch.group_ids is not None and set(batch.group_ids.tolist()) == {0, 1}
    # Las secuencias divergen: no todas tienen el mismo largo ni el mismo final.
    for ep in set(batch.episode_ids):
        filas = [i for i, e in enumerate(batch.episode_ids) if e == ep]
        assert batch.step_ids[filas].tolist() == list(range(len(filas)))


def test_data_ep04_fuentes_y_grpo_de_punta_a_punta():
    client = FakeCoreClient(seed=0)
    policy = _politica_reach()
    algoritmo = GRPO(GRPOConfig(group_size=2), EpisodeOutcomeAdvantage())
    for fuente in (
        EnvEpisodeSource(
            RolloutCollector(client), ["a", "b"], 2, StartRotation(None, [0, 1]), max_chunks=20
        ),
        WorldModelEpisodeSource(
            RolloutCollector(client), ["a"], 2, 2, StartRotation(None, [0, 1]), max_chunks=20
        ),
    ):
        batch = algoritmo.prepare(fuente.next_batch(policy), policy)
        assert isinstance(batch, RolloutBatch) and batch.advantages is not None
        perdida = algoritmo.loss(policy, batch)
        assert torch.isfinite(perdida.loss)


def test_data_ep05_last_r1_en_el_lazo_world_model():
    """El LaST-R1 diminuto conduce el lazo con sus extras (tokens, latentes, grupo)."""
    from vla_common.world_model import LatentState  # noqa: PLC0415
    from vla_learner.testing.fake_last_r1 import make_tiny_last_r1  # noqa: PLC0415

    class _CoreLibero:
        """Core mínimo con observaciones de cámara LIBERO y acciones de 7 dims."""

        def __init__(self) -> None:
            self.pasos = 0

        def _obs(self, i: int):
            (obs,) = make_observations(1, cameras=["observation.images.base_0_rgb"], seed=i)
            return obs

        def reset(self, env_ids, task=None, seed=None):
            return [(f"{e}-ep", self._obs(seed or 0)) for e in env_ids]

        def simulate_step(self, observations, latents, actions, with_reward):
            from vla_common import StepResult  # noqa: PLC0415

            salida = []
            for i, (lat, chunk) in enumerate(zip(latents, actions, strict=True)):
                assert len(chunk) == 8 and chunk[0].values.shape == (7,)
                paso = 0 if lat is None else int(lat.values[0])
                fin = paso + 1 >= 3
                exito = fin and i % 2 == 0
                salida.append(
                    (
                        StepResult(
                            self._obs(paso + 10),
                            5.0 if exito else 0.0,
                            exito,
                            fin and not exito,
                            {"success": exito},
                        ),
                        LatentState(values=np.array([paso + 1.0], np.float32), info={"done": fin}),
                    )
                )
            return salida

    policy = make_tiny_last_r1(seed=0)
    batch = RolloutCollector(_CoreLibero()).collect_world_model_episodes(  # type: ignore[arg-type]
        policy, ["libero-0"], [("t", 0)], group_size=4, max_chunks=10
    )
    assert len(batch) == 12  # 4 secuencias × 3 chunks
    assert set(batch.extras) == {"action_tokens", "latents", "latent_group"}
    algoritmo = GRPO(GRPOConfig(group_size=4), EpisodeOutcomeAdvantage())
    preparado = algoritmo.prepare(batch, policy)
    assert isinstance(preparado, RolloutBatch) and preparado.advantages is not None
    assert {round(float(a), 4) for a in preparado.advantages} == {1.0, -1.0}
    perdida = algoritmo.loss(policy, preparado)
    assert perdida.metrics["approx_kl"] == pytest.approx(0.0, abs=1e-5)
