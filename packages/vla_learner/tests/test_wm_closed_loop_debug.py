"""Suite WMDBG: ``scripts/wm_closed_loop_debug.py`` contra ``FakeCoreClient``.

El script repite el lazo de ``collect_world_model_episodes`` guardando cuadros,
acciones, recompensas y tiempos por secuencia, para depurar las corridas de
cluster (``slurm/last_r1_full.sbatch``).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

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

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[3]


def _script():
    ruta = REPO / "scripts" / "wm_closed_loop_debug.py"
    spec = importlib.util.spec_from_file_location("wm_closed_loop_debug", ruta)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo  # dataclasses lo busca ahí al definir las clases
    spec.loader.exec_module(modulo)
    return modulo


DBG = _script()


def _politica() -> ComposedPolicy:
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


def test_wmdbg01_lazo_registra_cada_secuencia(tmp_path):
    client = FakeCoreClient(seed=0)
    tiempos: list[dict[str, float]] = []
    registros = DBG.run_closed_loop(
        _politica(), client, "env-0", None, 3, sequences=2, max_chunks=30, timings=tiempos
    )
    llamadas = [nombre for nombre, _ in client.calls]
    assert llamadas[0] == "reset" and set(llamadas[1:]) == {"simulate_step"}
    assert len(tiempos) == llamadas.count("simulate_step")
    for r in registros:
        assert r.chunks == len(r.actions) == len(r.rewards) == len(r.frames) - 1
        assert r.chunks <= 30
        assert r.frames[0].dtype == np.uint8 and r.frames[0].shape[-1] == 3
        assert r.outcome in {"success", "terminated", "truncated", "unfinished"}
        if r.chunks < 30:  # paró antes del tope: terminó o truncó
            assert r.terminated or r.truncated

    rutas = DBG.save_records(registros, tmp_path, start=0)
    assert len(rutas) == 2
    datos = np.load(rutas[0])
    meta = json.loads(str(datos["meta"]))
    assert datos["frames"].shape[0] == meta["chunks"] + 1
    assert datos["actions"].shape[0] == meta["chunks"]


def test_wmdbg02_imagen_chw_a_hwc_uint8():
    imagen = np.zeros((3, 4, 5), np.float32)
    imagen[0] = 1.0
    salida = DBG._to_uint8(imagen)
    assert salida.shape == (4, 5, 3) and salida.dtype == np.uint8
    assert (salida[..., 0] == 255).all() and (salida[..., 1] == 0).all()
