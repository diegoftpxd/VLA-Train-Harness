"""Suite WSRV: un world model servido por ``WorldModelServer`` y consumido por el
``WorldModelClient`` real de Core (``docs/world-model/Test World Model.md``).

``vla_wm`` no depende de ``vla_core`` en runtime; en los tests sí lo importa,
para probar el cliente real contra el servidor real.
"""

from __future__ import annotations

from collections.abc import Iterator

import msgpack
import numpy as np
import pytest
import zmq

from vla_common.serialization import encode
from vla_common.testing.contracts import WorldModelContract
from vla_common.types import Action, ActionChunk, Observation
from vla_common.world_model import LatentState, WorldModel, latent_to_wire
from vla_core.rpc import RpcChannel
from vla_core.world_model import WorldModelClient
from vla_env.reach import ReachEnvironment
from vla_wm import reach
from vla_wm.reach import ReachWorldModel
from vla_wm.server import WorldModelServer
from vla_wm.success import NullSuccessDetector
from vla_wm.testing import FakeVideoWorldModel

pytestmark = pytest.mark.fast


def _chunk(*valores: float) -> ActionChunk:
    return [Action(values=np.asarray(valores, dtype=np.float32))]


@pytest.fixture
def servido() -> Iterator[tuple[WorldModelServer, WorldModelClient]]:
    with WorldModelServer(ReachWorldModel()) as server:
        client = WorldModelClient(server.address, timeout_s=5.0)
        try:
            yield server, client
        finally:
            client.close()


class TestReachPorLaRed(WorldModelContract):
    """La suite WM completa, a través del wire."""

    @pytest.fixture
    def make_world_model(self) -> Iterator:
        abiertos: list[tuple[WorldModelServer, WorldModelClient]] = []

        def make(max_steps: int | None = None, always_success: bool = False) -> WorldModel:
            model = ReachWorldModel(
                max_steps=max_steps or 20,
                threshold=float("inf") if always_success else reach.THRESHOLD,
            )
            server = WorldModelServer(model)
            client = WorldModelClient(server.start(), timeout_s=5.0)
            abiertos.append((server, client))
            return client

        yield make
        for server, client in abiertos:
            client.close()
            server.stop()

    @pytest.fixture
    def sample_observation(self) -> Observation:
        return ReachEnvironment().reset(None, 0)

    @pytest.fixture
    def sample_chunk(self) -> ActionChunk:
        return _chunk(0.0, 0.0)


def test_wsrv01_mismo_resultado_que_en_memoria(
    servido: tuple[WorldModelServer, WorldModelClient],
) -> None:
    _, client = servido
    local = ReachWorldModel()
    inicio = ReachEnvironment().reset(None, 3)
    secuencias = [[_chunk(0.123456789, -0.987654321)] * 3, [_chunk(0.01, 0.02)]]
    assert client.spec == local.spec
    remotos = client.rollout(client.encode(inicio), secuencias)
    locales = local.rollout(local.encode(inicio), secuencias)
    for seq_r, seq_l in zip(remotos, locales, strict=True):
        assert len(seq_r) == len(seq_l)
        for r, loc in zip(seq_r, seq_l, strict=True):
            assert r.observation.proprio.tobytes() == loc.observation.proprio.tobytes()
            assert (r.terminated, r.truncated, r.info) == (loc.terminated, loc.truncated, loc.info)


def test_wsrv02_error_de_dominio_y_el_servidor_sigue(
    servido: tuple[WorldModelServer, WorldModelClient],
) -> None:
    _, client = servido
    latent = client.encode(ReachEnvironment().reset(None, 0))
    with pytest.raises(RuntimeError, match="ValueError: secuencia 0, chunk 0"):
        client.rollout(latent, [[_chunk(0.0, 0.0, 0.0)]])
    assert len(client.rollout(latent, [[_chunk(0.0, 0.0)]])[0]) == 1


def test_wsrv03_llamada_desconocida_no_mata_el_proceso(
    servido: tuple[WorldModelServer, WorldModelClient],
) -> None:
    server, client = servido
    canal = RpcChannel(server.address, timeout_s=5.0, retries=0)
    try:
        with pytest.raises(RuntimeError, match="desconocida"):
            canal.call({"call": "teleport"})
    finally:
        canal.close()
    assert client.spec.action_dim == 2


class _CuentaCierres(ReachWorldModel):
    def __init__(self) -> None:
        super().__init__()
        self.cierres = 0

    def close(self) -> None:
        self.cierres += 1


def test_wsrv04_stop_cierra_el_modelo_y_libera_el_puerto() -> None:
    modelo = _CuentaCierres()
    server = WorldModelServer(modelo)
    address = server.start()
    server.stop()
    assert modelo.cierres == 1
    try:
        with WorldModelServer(ReachWorldModel(), address) as otro:
            assert otro.address == address
    except zmq.ZMQError as error:  # pragma: no cover - solo si el puerto quedó tomado
        pytest.fail(f"el puerto no se liberó: {error}")


def test_wsrv05_el_latente_viaja_sin_pickle() -> None:
    latent = LatentState(
        values=np.arange(4, dtype=np.float32),
        extras={"start_images.front": np.zeros((3, 8, 8), dtype=np.float32)},
        info={"type": "reach", "step": 0, "instruction": "x"},
    )
    frames = encode({"call": "rollout", "latent": latent_to_wire(latent)})
    # Un encabezado msgpack más un buffer crudo por array, sin nada de pickle.
    encabezado = msgpack.unpackb(frames[0], raw=False)
    assert encabezado["call"] == "rollout"
    assert len(frames) == 1 + 2
    assert frames[1] == latent.values.tobytes()
    assert all(not f.startswith(b"\x80") for f in frames)  # marca de protocolo de pickle


def test_wsrv06_acepta_el_latente_viejo(
    servido: tuple[WorldModelServer, WorldModelClient],
) -> None:
    server, _ = servido
    canal = RpcChannel(server.address, timeout_s=5.0, retries=0)
    try:
        respuesta = canal.call(
            {
                "call": "rollout",
                "latent": {"values": np.array([0.0, 0.0, 0.5, 0.5], dtype=np.float32)},
                "action_sequences": [[[np.zeros(2, dtype=np.float32)]]],
            }
        )
    finally:
        canal.close()
    assert len(respuesta["sequences"]) == 1


class TestFakeVideoPorLaRed(WorldModelContract):
    """La suite WM completa contra la base de video, a través del wire (el latente
    lleva contexto, cuadros de inicio y proprio en ``extras``)."""

    @pytest.fixture
    def make_world_model(self) -> Iterator:
        abiertos: list[tuple[WorldModelServer, WorldModelClient]] = []

        def make(max_steps: int | None = None, always_success: bool = False) -> WorldModel:
            model = FakeVideoWorldModel(
                max_steps=max_steps or 20,
                success=NullSuccessDetector(threshold=0.0 if always_success else 0.5),
            )
            server = WorldModelServer(model)
            client = WorldModelClient(server.start(), timeout_s=5.0)
            abiertos.append((server, client))
            return client

        yield make
        for server, client in abiertos:
            client.close()
            server.stop()

    @pytest.fixture
    def sample_observation(self) -> Observation:
        return FakeVideoWorldModel().smoke_start()

    @pytest.fixture
    def sample_chunk(self) -> ActionChunk:
        return _chunk(0.0, 0.0)
