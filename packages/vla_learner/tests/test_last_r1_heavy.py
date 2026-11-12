"""LaST-R1 con pesos reales (``heavy``): LAST-H01, H03, H04 y H05.

No corren en la máquina de desarrollo. En el cluster, con el extra ``last_r1``::

    UV_PROJECT_ENVIRONMENT=.venv-last uv run --no-sync pytest -m heavy \\
        packages/vla_learner/tests/test_last_r1_heavy.py -s

``LAST_R1_CHECKPOINT`` elige el checkpoint (por defecto, el RL de
``libero_spatial``). Cada test imprime lo que mide (memoria, tiempos,
discrepancias), que fija las tolerancias del plan.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
import torch

from vla_common import Observation
from vla_learner.policy.interfaces import Capability

pytestmark = pytest.mark.heavy

CHECKPOINT = os.environ.get(
    "LAST_R1_CHECKPOINT", "chenhao01/LaST-R1/LaST-R1-RL/last-r1-rl-libero_spatial"
)
CAMERA = "observation.images.base_0_rgb"
INSTRUCTION = "pick up the black bowl between the plate and the ramekin and place it on the plate"


def _observaciones(n: int) -> list[Observation]:
    rng = np.random.default_rng(0)
    salida = []
    for _ in range(n):
        imagen = rng.random((3, 256, 256), dtype=np.float32)
        salida.append(
            Observation(
                images={CAMERA: imagen}, proprio=np.zeros(8, np.float32), instruction=INSTRUCTION
            )
        )
    return salida


@pytest.fixture(scope="module")
def policy():
    if not torch.cuda.is_available():
        pytest.skip("LaST-R1 con pesos reales necesita GPU")
    from vla_learner.policy.adapters.last_r1_qwen import (  # noqa: PLC0415
        describe_checkpoint,
        load_original_last_r1,
    )

    print("checkpoint:", describe_checkpoint(CHECKPOINT))
    torch.cuda.reset_peak_memory_stats()
    inicio = time.time()
    politica = load_original_last_r1(
        CHECKPOINT,
        device="cuda",
        lora={"r": 32, "alpha": 64},
        gradient_checkpointing=True,
    )
    print(
        f"carga: {time.time() - inicio:.1f} s, "
        f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB asignados"
    )
    return politica


def test_last_h01_act_con_pesos_reales(policy):
    """Formas, unidades y tiempos de ``act`` (estocástico y determinista)."""
    assert policy.capabilities == {Capability.LOG_PROB, Capability.ENTROPY, Capability.VALUE}
    inputs = policy.processor(_observaciones(4))
    for determinista in (True, False):
        torch.cuda.synchronize()
        inicio = time.time()
        salida = policy.act(inputs, deterministic=determinista)
        torch.cuda.synchronize()
        print(
            f"act(B=4, deterministic={determinista}): {time.time() - inicio:.2f} s; "
            f"grupos {salida.extras['latent_group'].tolist()}"
        )
        assert salida.actions.shape == (4, 8, 7)
        assert torch.isfinite(salida.actions).all()
        assert set(salida.actions[..., 6].unique().tolist()) <= {-1.0, 1.0}
        q01 = torch.as_tensor(policy.stats.q01[:6]).to(salida.actions)
        q99 = torch.as_tensor(policy.stats.q99[:6]).to(salida.actions)
        assert (
            (salida.actions[..., :6] >= q01 - 1e-3) & (salida.actions[..., :6] <= q99 + 1e-3)
        ).all()


def test_last_h03_logprob_de_act_igual_a_evaluate(policy):
    """POL-08 con pesos reales en bf16. Imprime la discrepancia para fijar la
    tolerancia; falla si supera 0,5 nats en la suma de 57 términos."""
    inputs = policy.processor(_observaciones(4))
    torch.manual_seed(0)
    salida = policy.act(inputs)
    with torch.no_grad():
        evaluacion = policy.evaluate_actions(inputs, salida.actions, salida.extras)
        tf = policy.model.teacher_forced(
            {k: v.cuda() for k, v in inputs.tensors.items()},
            salida.extras["latents"].cuda(),
            salida.extras["latent_group"].cuda(),
        )
    assert salida.log_probs is not None
    diferencia = (salida.log_probs - evaluacion.log_probs).abs()
    coseno = torch.nn.functional.cosine_similarity(
        tf.latent_pred.float(), salida.extras["latents"].float(), dim=-1
    )
    print(f"|Δ log π| = {diferencia.tolist()}; cos(z_old, z_θ) mín = {float(coseno.min()):.5f}")
    assert float(coseno.min()) > 0.99
    assert float(diferencia.max()) < 0.5


def test_last_h04_lora_gradientes_y_memoria(policy):
    """Un paso de ``evaluate_actions`` con LoRA + gradient checkpointing: gradiente
    solo en LoRA y la cabeza de valor, y el pico de memoria (§2.8 del plan)."""
    policy.train()
    inputs = policy.processor(_observaciones(8))
    torch.manual_seed(0)
    salida = policy.act(inputs)
    torch.cuda.reset_peak_memory_stats()
    policy.zero_grad(set_to_none=True)
    evaluacion = policy.evaluate_actions(inputs, salida.actions, salida.extras)
    assert evaluacion.values is not None
    (evaluacion.log_probs.mean() + evaluacion.values.pow(2).mean()).backward()
    pico = torch.cuda.max_memory_allocated() / 2**30
    print(f"pico con micro-batch 8 (LoRA r=32, checkpointing): {pico:.2f} GiB")
    con_grad = [n for n, p in policy.model.named_parameters() if p.grad is not None]
    assert con_grad
    assert all("lora_" in n or n.startswith("value_head.") for n in con_grad)
    entrenables = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"parámetros entrenables: {entrenables / 1e6:.1f} M")
    policy.zero_grad(set_to_none=True)
    policy.eval()


def test_last_h05_guardar_y_cargar_lora(policy, tmp_path):
    from vla_learner.policy.adapters.last_r1 import LastR1Policy  # noqa: PLC0415

    inputs = policy.processor(_observaciones(2))
    antes = policy.act(inputs, deterministic=True)
    policy.save_pretrained(tmp_path)
    tamano = sum(p.stat().st_size for p in tmp_path.iterdir()) / 2**20
    print(f"checkpoint del harness: {tamano:.1f} MiB (solo LoRA + valor)")
    recargada = LastR1Policy.from_pretrained(tmp_path)
    recargada.model.to("cuda")
    despues = recargada.act(recargada.processor(_observaciones(2)), deterministic=True)
    assert torch.equal(antes.extras["action_tokens"], despues.extras["action_tokens"])
