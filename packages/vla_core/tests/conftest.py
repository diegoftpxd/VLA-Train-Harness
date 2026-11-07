"""Fixtures compartidas de los tests de Core.

``lanzar_vla_env`` levanta procesos ``vla-env`` reales (``reach``) como
subprocesos, con ``python -m vla_env.cli``, y ``lanzar_vla_wm`` lo mismo con un
proceso ``vla-wm`` (``python -m vla_wm.cli``): Core habla con ellos solo por la
red, sin importar ``vla_env`` ni ``vla_wm``. ``core_con_procesos`` arma además un
Core conectado a ellos. Los usan los tests ``distributed`` de la integración con Core y los
``slow`` de punta a punta con el Learner.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from vla_core.builder import build_core
from vla_core.environments import EnvironmentClient
from vla_core.errors import DownstreamTimeout
from vla_core.server import CoreServer
from vla_core.world_model import WorldModelClient

RAIZ = Path(__file__).resolve().parents[3]
REACH_CONFIG = RAIZ / "configs" / "env" / "reach.yaml"
WM_REACH_CONFIG = RAIZ / "configs" / "wm" / "reach.yaml"
ESPERA_MAXIMA_S = 60.0
N_AMBIENTES = 16
ENV_IDS = [f"reach-{i}" for i in range(N_AMBIENTES)]


def _puerto_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _esperar_listo(
    address: str,
    proceso: subprocess.Popen,
    cliente_de: type[EnvironmentClient] | type[WorldModelClient] = EnvironmentClient,
) -> None:
    """Espera a que el proceso responda un ``spec`` (o falla si muere o tarda)."""
    limite = time.monotonic() + ESPERA_MAXIMA_S
    while time.monotonic() < limite:
        if proceso.poll() is not None:
            raise RuntimeError(f"el proceso terminó al arrancar (código {proceso.returncode})")
        cliente = cliente_de(address, timeout_s=0.5, retries=0)
        try:
            cliente.spec  # noqa: B018 - solo se espera la respuesta
            return
        except DownstreamTimeout:
            continue
        finally:
            cliente._channel.close()  # noqa: SLF001 - sin mandar close al proceso
    raise TimeoutError(f"el proceso no respondió en {address} tras {ESPERA_MAXIMA_S} s")


@contextmanager
def lanzar_vla_env(
    n: int, config: Path = REACH_CONFIG
) -> Iterator[list[tuple[str, subprocess.Popen]]]:
    """Levanta ``n`` procesos ``vla-env`` y devuelve ``(dirección, proceso)`` de cada uno."""
    procesos: list[tuple[str, subprocess.Popen]] = []
    try:
        for _ in range(n):
            address = f"tcp://127.0.0.1:{_puerto_libre()}"
            comando = [sys.executable, "-m", "vla_env.cli", "--config", str(config)]
            proceso = subprocess.Popen([*comando, "--address", address], cwd=RAIZ)
            procesos.append((address, proceso))
        for address, proceso in procesos:
            _esperar_listo(address, proceso)
        yield procesos
    finally:
        for _, proceso in procesos:
            proceso.kill()
            proceso.wait(timeout=10)


@contextmanager
def lanzar_vla_wm(
    config: Path = WM_REACH_CONFIG, address: str | None = None
) -> Iterator[tuple[str, subprocess.Popen]]:
    """Levanta un proceso ``vla-wm`` y devuelve ``(dirección, proceso)``.

    ``address`` permite relanzarlo en la misma dirección (WDIST-03).
    """
    address = address or f"tcp://127.0.0.1:{_puerto_libre()}"
    comando = [sys.executable, "-m", "vla_wm.cli", "--config", str(config)]
    proceso = subprocess.Popen([*comando, "--address", address], cwd=RAIZ)
    try:
        _esperar_listo(address, proceso, WorldModelClient)
        yield address, proceso
    finally:
        proceso.kill()
        proceso.wait(timeout=10)


@contextmanager
def core_con_procesos(n: int = N_AMBIENTES, world_model: bool = False) -> Iterator[CoreServer]:
    """Core real (resto de componentes fake) conectado a ``n`` procesos ``vla-env``
    y, con ``world_model=True``, a un proceso ``vla-wm`` (``reach``)."""
    with ExitStack() as pila:
        procesos = pila.enter_context(lanzar_vla_env(n))
        config = {
            "server": {"address": "tcp://127.0.0.1:0"},
            "backend": {"type": "fake"},
            "environments": [
                {"id": env_id, "address": address}
                for env_id, (address, _) in zip(ENV_IDS, procesos, strict=False)
            ],
            "timeouts": {"environment_s": 5, "world_model_s": 10, "retries": 1},
        }
        if world_model:
            wm_address, _ = pila.enter_context(lanzar_vla_wm())
            config["world_model"] = {"address": wm_address}
        server = build_core(config)
        server.start()
        try:
            yield server
        finally:
            server.shutdown()
