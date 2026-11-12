"""Suite LAST: el adaptador ``LastR1Policy`` con el modelo diminuto en CPU.

Hereda las suites POL (``VLAPolicy``) y OBS (``ObservationProcessor``) y agrega
LAST-01…12 de ``docs/learner/LaST-R1 Implementation Plan.md``. No descarga pesos:
``TinyLastR1Model`` reproduce la mecánica de LaST-R1 (latentes autorregresivos,
corte por grupos, acciones en paralelo) a escala de juguete.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from vla_learner.algorithms.advantages import GAE, GroupRelativeAdvantage
from vla_learner.algorithms.grpo import GRPO, GRPOConfig
from vla_learner.algorithms.ppo import PPO, PPOConfig
from vla_learner.policy.adapters.last_r1 import (
    LastR1ActionTokenizer,
    LastR1Policy,
    LastR1Processor,
    LastR1Stats,
)
from vla_learner.policy.interfaces import Capability
from vla_learner.testing.contracts.observation_processor_contract import (
    ObservationProcessorContract,
)
from vla_learner.testing.contracts.policy_contract import VLAPolicyContract
from vla_learner.testing.data import make_observations
from vla_learner.testing.fake_last_r1 import make_tiny_last_r1
from vla_learner.types import ModelInput, RolloutBatch

pytestmark = pytest.mark.fast

CAMERA = "observation.images.base_0_rgb"


@pytest.fixture
def policy() -> LastR1Policy:
    return make_tiny_last_r1(seed=0)


@pytest.fixture
def inputs(policy: LastR1Policy) -> ModelInput:
    return policy.processor(make_observations(4, cameras=[CAMERA], seed=0, image_size=40))


class TestLastR1Policy(VLAPolicyContract):
    @pytest.fixture
    def policy(self) -> LastR1Policy:
        return make_tiny_last_r1(seed=0)


class TestLastR1Processor(ObservationProcessorContract):
    @pytest.fixture
    def processor(self) -> LastR1Processor:
        return make_tiny_last_r1(seed=0).processor


def test_last01_capacidades_y_formas(policy):
    assert policy.capabilities == {Capability.LOG_PROB, Capability.ENTROPY, Capability.VALUE}
    assert policy.chunk_size == 8
    assert policy.action_dim == 7
    assert policy.LOG_PROB_NEEDS_EXTRAS


def test_last02_acciones_en_unidades_reales(policy, inputs):
    torch.manual_seed(0)
    out = policy.act(inputs)
    assert out.actions.shape == (4, 8, 7)
    assert (out.actions[..., :6].abs() <= 5.0 + 1e-5).all()
    assert set(out.actions[..., 6].unique().tolist()) <= {-1.0, 1.0}
    assert out.extras["action_tokens"].shape == (4, 56)
    assert out.extras["latents"].shape == (4, 8, policy.model.hidden_size)
    assert out.extras["latent_group"].shape == (4,)


def test_last03_muestreo_con_semilla_reproducible(policy, inputs):
    torch.manual_seed(3)
    a = policy.act(inputs)
    torch.manual_seed(3)
    b = policy.act(inputs)
    assert torch.equal(a.extras["action_tokens"], b.extras["action_tokens"])
    assert torch.equal(a.extras["latent_group"], b.extras["latent_group"])


def test_last04_logprob_de_act_igual_a_evaluate(policy, inputs):
    for semilla in range(3):
        torch.manual_seed(semilla)
        out = policy.act(inputs)
        ev = policy.evaluate_actions(inputs, out.actions, out.extras)
        assert out.log_probs is not None
        assert torch.allclose(out.log_probs, ev.log_probs, atol=1e-5)
        assert out.values is not None and ev.values is not None
        assert torch.allclose(out.values, ev.values, atol=1e-5)


def test_last05_razon_uno_y_gradientes(policy, inputs):
    policy.freeze_except(["action_head", "value_head"])
    out = policy.act(inputs)
    policy.zero_grad(set_to_none=True)
    ev = policy.evaluate_actions(inputs, out.actions, out.extras)
    assert out.log_probs is not None
    razon = torch.exp(ev.log_probs - out.log_probs)
    assert torch.allclose(razon, torch.ones_like(razon), atol=1e-5)
    assert ev.values is not None
    (ev.log_probs.sum() + ev.values.sum()).backward()
    for nombre, parametro in policy.model.named_parameters():
        if "action_head" in nombre or "value_head" in nombre:
            assert parametro.grad is not None, nombre
        else:
            assert parametro.grad is None, nombre


def test_last06_termino_latente_gaussiano(policy, inputs):
    """Perturbar un latente guardado resta exactamente ‖z_old − z_θ‖²/2σ² sobre las
    ranuras activas (más lo que cambien tokens y corte, que se recalculan)."""
    torch.manual_seed(0)
    out = policy.act(inputs)
    grupo = out.extras["latent_group"]
    activos = policy._active_mask(grupo)  # noqa: SLF001
    ultima = (grupo + 1) * policy.latents_per_group - 1
    delta = torch.zeros_like(out.extras["latents"])
    delta[torch.arange(4), ultima, 0] = 0.5
    extras = {**out.extras, "latents": out.extras["latents"] + delta}
    perturbada = policy.evaluate_actions(inputs, out.actions, extras)
    salida = policy.model.teacher_forced(dict(inputs.tensors), extras["latents"], grupo)
    distancia = ((extras["latents"] - salida.latent_pred) ** 2).sum(-1)
    termino = -(distancia * activos.float()).sum(-1) / (2 * policy.sigma_latent**2)
    tokens = torch.log_softmax(salida.action_logits / policy.temperature, -1)
    logp_tokens = tokens.gather(-1, out.extras["action_tokens"].unsqueeze(-1)).squeeze(-1).sum(-1)
    grupos = torch.log_softmax(salida.end_logits / policy.temperature, -1)
    logp_grupo = grupos.gather(-1, grupo.unsqueeze(-1)).squeeze(-1)
    assert (termino < 0).all()
    assert torch.allclose(perturbada.log_probs, logp_tokens + logp_grupo + termino, atol=1e-5)


def test_last07_corte_por_grupos(policy, inputs):
    rollout = policy.model.latent_rollout(inputs.tensors)
    probabilidades = torch.softmax(rollout.end_logits[0] / policy.temperature, -1)
    torch.manual_seed(0)
    n = 4000
    muestras = torch.stack([policy._sample_group(rollout.end_logits[:1]) for _ in range(n)])  # noqa: SLF001
    conteos = torch.bincount(muestras.flatten(), minlength=4).float()
    esperados = probabilidades * n
    chi2 = float((((conteos - esperados) ** 2) / esperados.clamp_min(1e-6)).sum())
    assert chi2 < 16.27  # χ² con 3 g.l., p = 0,001
    grupo = torch.tensor([0, 1, 2, 3])
    activos = policy._active_mask(grupo)  # noqa: SLF001
    assert activos.sum(-1).tolist() == [2, 4, 6, 8]


def test_last08_decodificacion_de_tokens():
    tok = LastR1ActionTokenizer(256)
    valores = tok.decode(torch.tensor([0, 1, 2, 255]))
    assert valores[0] == valores[1] == pytest.approx(tok.centers[254])
    assert valores[2] == pytest.approx(tok.centers[253])
    assert valores[3] == pytest.approx(tok.centers[0])
    # Ida y vuelta estable sobre los centros (salvo el bin colapsado 0).
    tokens = torch.arange(1, 256)
    assert torch.equal(tok.encode(tok.decode(tokens)), tokens)

    stats = LastR1Stats(
        q01=np.array([-2.0] * 6 + [0.0], np.float32),
        q99=np.array([2.0] * 6 + [1.0], np.float32),
        mask=np.array([True] * 6 + [False]),
    )
    policy = make_tiny_last_r1(seed=0)
    policy = LastR1Policy(policy.model, policy.processor, stats)
    # Token 255 → normalizado ≈ −1 → q01; gripper: bin alto (≥ 0,5) → 1 → −1 (abierto).
    tokens = torch.full((1, 56), 255)
    tokens[0, 6::7] = 0  # gripper en el bin 0 → normalizado ≈ +1 → 1 → −1
    acciones = policy.tokens_to_actions(tokens)
    assert torch.allclose(acciones[0, :, :6], torch.full((8, 6), -2.0), atol=0.02)
    assert torch.equal(acciones[0, :, 6], torch.full((8,), -1.0))
    tokens[0, 6::7] = 255  # normalizado ≈ −1 → 0 → +1 (cerrado)
    assert torch.equal(policy.tokens_to_actions(tokens)[0, :, 6], torch.full((8,), 1.0))
    # actions_to_tokens invierte tokens_to_actions sobre las acciones decodificadas.
    torch.manual_seed(0)
    aleatorios = torch.randint(1, 256, (2, 56))
    reales = policy.tokens_to_actions(aleatorios)
    assert torch.equal(policy.tokens_to_actions(policy.actions_to_tokens(reales)), reales)


def test_last09_processor_recorta_sin_rotar():
    processor = LastR1Processor(CAMERA, image_size=10, crop_scale=0.5)
    imagen = np.zeros((3, 20, 20), np.float32)
    imagen[:, :10, :10] = 1.0  # cuadrante superior izquierdo blanco
    salida = processor.preprocess_image(imagen)
    assert salida.shape == (10, 10, 3) and salida.dtype == np.uint8
    # El recorte central del 50 % es [5:15]: su cuadrante superior izquierdo es blanco
    # y el inferior derecho negro; sin rotación, se conserva la orientación.
    assert salida[1, 1, 0] == 255 and salida[8, 8, 0] == 0
    with pytest.raises(ValueError, match=CAMERA):
        processor(make_observations(1, cameras=["otra"], seed=0))


def test_last10_guardar_y_cargar(policy, inputs, tmp_path):
    torch.manual_seed(0)
    antes = policy.act(inputs, deterministic=True)
    policy.save_pretrained(tmp_path)
    recargada = LastR1Policy.from_pretrained(tmp_path)
    despues = recargada.act(inputs, deterministic=True)
    assert torch.equal(antes.extras["action_tokens"], despues.extras["action_tokens"])
    assert torch.allclose(antes.actions, despues.actions)
    assert recargada.temperature == policy.temperature
    assert np.allclose(recargada.stats.q99, policy.stats.q99)


def test_last11_imitacion_baja_la_loss(policy, inputs):
    objetivo = torch.zeros(4, 8, 7)
    objetivo[..., 6] = 1.0
    optimizador = torch.optim.Adam(policy.parameters(), lr=1e-2)
    inicial = float(policy.imitation_loss(inputs, objetivo).loss)
    for _ in range(40):
        optimizador.zero_grad()
        policy.imitation_loss(inputs, objetivo).loss.backward()
        optimizador.step()
    final = float(policy.imitation_loss(inputs, objetivo).loss)
    assert final < 0.5 * inicial


def _rollout_batch(policy: LastR1Policy, inputs: ModelInput) -> RolloutBatch:
    torch.manual_seed(0)
    out = policy.act(inputs)
    assert out.log_probs is not None
    return RolloutBatch(
        inputs=inputs,
        actions=out.actions,
        old_log_probs=out.log_probs,
        rewards=torch.tensor([1.0, 0.0, 1.0, 0.0]),
        terminated=torch.ones(4, dtype=torch.bool),
        truncated=torch.zeros(4, dtype=torch.bool),
        episode_ids=["a", "b", "c", "d"],
        step_ids=torch.zeros(4, dtype=torch.long),
        source="env",
        old_values=out.values,
        group_ids=torch.tensor([0, 0, 1, 1]),
        extras=out.extras,
    )


@pytest.mark.parametrize("algoritmo", ["grpo", "ppo"])
def test_last12_grpo_y_ppo_aceptan_la_politica(policy, inputs, algoritmo):
    if algoritmo == "grpo":
        alg = GRPO(GRPOConfig(group_size=2), GroupRelativeAdvantage())
    else:
        alg = PPO(PPOConfig(), GAE())
    assert alg.required_capabilities <= policy.capabilities
    batch = alg.prepare(_rollout_batch(policy, inputs), policy)
    resultado = alg.loss(policy, batch)
    assert torch.isfinite(resultado.loss)
    resultado.loss.backward()
    assert any(p.grad is not None for p in policy.parameters())
    assert math.isfinite(resultado.metrics["loss"])
