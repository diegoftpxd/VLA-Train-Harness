"""Los configs de ejemplo de ``configs/core/`` se construyen y atienden.

``build_core`` arma el ``CoreServer`` desde el YAML tal como lo hace la CLI
``vla-core``; estas pruebas levantan cada config y hacen un round-trip real con
el ``CoreClient`` del Learner, para que un ejemplo roto no pase inadvertido.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from vla_core.builder import build_core
from vla_core.server import CoreServer
from vla_learner.data.core_client import CoreClient

pytestmark = pytest.mark.fast

CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "core"


@contextmanager
def _servir(nombre: str) -> Iterator[CoreServer]:
    config = yaml.safe_load((CONFIGS / nombre).read_text(encoding="utf-8"))
    # Puerto efímero para el test, sin pisar la dirección fija del YAML.
    config["server"] = {"address": "tcp://127.0.0.1:0"}
    server = build_core(config)
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.mark.parametrize("nombre", ["fake.yaml", "echo.yaml", "local.yaml", "local_openvla.yaml"])
def test_config_se_construye_y_responde(nombre: str) -> None:
    with _servir(nombre) as server:
        client = CoreClient(server.address, timeout_s=5.0)
        try:
            ((episode_id, obs),) = client.reset(["e0"], seed=0)
            assert episode_id.startswith("e0")
            assert obs.proprio.dtype.kind == "f"
        finally:
            client.close()


def test_local_openvla_sirve_demos_compatibles() -> None:
    # Primera prueba de integración del flujo supervisado: el dataset `local`
    # de `local_openvla.yaml` entrega lo que OpenVLA consume (cámara `primary` y
    # acciones de 7 dims en unidades reales), viajando por la red vía CoreClient.
    with _servir("local_openvla.yaml") as server:
        client = CoreClient(server.address, timeout_s=5.0)
        try:
            pares = client.sample_supervised(4)
            assert len(pares) == 4
            obs, chunk = pares[0]
            assert "primary" in obs.images
            assert obs.images["primary"].ndim == 3  # [H, W, 3]
            assert len(chunk) == 1  # demo_chunk_size=1
            assert chunk[0].values.shape == (7,)
        finally:
            client.close()


def test_cfg04_env_reach_se_construye() -> None:
    # Sus ambientes son procesos vla-env aparte (ver test_env_processes.py): aquí
    # solo se verifica que el YAML arma el registro con los ids declarados.
    with _servir("env_reach.yaml"):
        pass
    config = yaml.safe_load((CONFIGS / "env_reach.yaml").read_text(encoding="utf-8"))
    assert [e["id"] for e in config["environments"]] == ["reach-0", "reach-1"]


def test_cfg04_libero_se_construye() -> None:
    # Ambientes en procesos aparte (extra `libero`, cluster): solo se arma el registro.
    with _servir("libero.yaml"):
        pass


def test_cfg_last_r1_wm_se_construye() -> None:
    # Ambiente y world model en procesos aparte (cluster): se verifica que el YAML
    # arma el Core con la recompensa de éxito de LaST-R1.
    with _servir("last_r1_wm.yaml"):
        pass
    config = yaml.safe_load((CONFIGS / "last_r1_wm.yaml").read_text(encoding="utf-8"))
    assert config["reward"] == {"type": "success", "coef": 5.0}
