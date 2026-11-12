"""Construcción de Core desde configuración (``build_core``).

Definido en ``docs/core/Core Design.md``. Arma el backend que cumple
``CoreInterface`` y lo envuelve en un ``CoreServer``.

Backends: ``static`` (eco de transporte) y ``fake`` (el gateway ``Core`` con
componentes fake). Sobre ``fake``, tres bloques opcionales reemplazan piezas por
las reales: ``dataset`` (vía ``build_dataset``), ``environments`` (un
``EnvironmentClient`` por proceso ``vla-env``; ver
``docs/environment/Environment Design.md``) y ``world_model`` (un
``WorldModelClient`` hacia un proceso ``vla-wm``; ver
``docs/world-model/World Model Design.md``), con los ``timeouts`` de la config.
"""

from __future__ import annotations

from typing import Any

from vla_common import CoreInterface
from vla_core.environments import EnvironmentClient, EnvironmentRegistry
from vla_core.reward import RewardModel, RewardModelClient, SuccessRewardModel
from vla_core.server import CoreServer
from vla_core.testing.static_backend import StaticCoreBackend
from vla_core.world_model import WorldModelClient

# Defaults de "Manejo de fallas" en Core Design.md (Environment: 5 s, 1 reintento;
# WorldModel: 10 s, 1 reintento). ``retries`` de la config vale para los dos.
ENVIRONMENT_TIMEOUT_S = 5.0
ENVIRONMENT_RETRIES = 1
WORLD_MODEL_TIMEOUT_S = 10.0
WORLD_MODEL_RETRIES = 1

REWARD_MODEL_TIMEOUT_S = 10.0

_CLAVES_TIMEOUTS = {"environment_s", "world_model_s", "reward_model_s", "retries"}
_CLAVES_WORLD_MODEL = {"address"}


def _check_timeouts(timeouts: dict[str, Any] | None) -> dict[str, Any]:
    timeouts = timeouts or {}
    desconocidas = sorted(set(timeouts) - _CLAVES_TIMEOUTS)
    if desconocidas:
        validas = sorted(_CLAVES_TIMEOUTS)
        raise ValueError(f"claves desconocidas en `timeouts`: {desconocidas}. Válidas: {validas}")
    return timeouts


def build_world_model_client(
    config: dict[str, Any], timeouts: dict[str, Any] | None = None
) -> WorldModelClient:
    """``WorldModelClient`` hacia el proceso ``vla-wm`` del bloque ``{address}``.

    Conecta perezosamente: el ``spec`` se pide en el primer ``simulate``, que lo
    valida contra los ambientes (``Core._validar_world_model``).
    """
    desconocidas = sorted(set(config) - _CLAVES_WORLD_MODEL)
    if desconocidas:
        validas = sorted(_CLAVES_WORLD_MODEL)
        raise ValueError(
            f"claves desconocidas en `world_model`: {desconocidas}. Válidas: {validas}"
        )
    if "address" not in config:
        raise ValueError("el bloque `world_model` necesita `address`")
    timeouts = _check_timeouts(timeouts)
    return WorldModelClient(
        str(config["address"]),
        timeout_s=float(timeouts.get("world_model_s", WORLD_MODEL_TIMEOUT_S)),
        retries=int(timeouts.get("retries", WORLD_MODEL_RETRIES)),
    )


def build_reward_model(
    config: dict[str, Any], timeouts: dict[str, Any] | None = None
) -> RewardModel | None:
    """Reward Model del bloque ``reward`` (``None`` = el ``FakeRewardModel``).

    - ``{type: fake}``: la recompensa de prueba de ``reach`` (distancia a la meta).
    - ``{type: success, coef: 5.0, failure: 0.0}``: ``SuccessRewardModel``, la de
      LaST-R1 y GRPO por episodios en LIBERO.
    - ``{type: remote, address}``: un proceso Reward Model por ZeroMQ.
    """
    datos = dict(config)
    tipo = datos.pop("type", "fake")
    if tipo == "fake":
        if datos:
            raise ValueError(f"`reward` fake no acepta opciones: {sorted(datos)}")
        return None
    if tipo == "success":
        desconocidas = sorted(set(datos) - {"coef", "failure"})
        if desconocidas:
            raise ValueError(f"claves desconocidas en `reward`: {desconocidas}")
        return SuccessRewardModel(**datos)
    if tipo == "remote":
        if set(datos) != {"address"}:
            raise ValueError("`reward` remote necesita solo `address`")
        timeouts = _check_timeouts(timeouts)
        return RewardModelClient(
            str(datos["address"]),
            timeout_s=float(timeouts.get("reward_model_s", REWARD_MODEL_TIMEOUT_S)),
            retries=int(timeouts.get("retries", 1)),
        )
    raise ValueError(f"tipo de `reward` desconocido: {tipo!r} (fake, success o remote)")


def build_environments(
    entries: list[dict[str, Any]], timeouts: dict[str, Any] | None = None
) -> EnvironmentRegistry:
    """Registro con un ``EnvironmentClient`` por entrada ``{id, address}``.

    No hay autoregistro: un ``env_id`` fuera de la config es
    ``UnknownEnvironment``. Los clientes conectan perezosamente (el ``spec`` se
    pide al primer uso), así que el orden de arranque de los procesos no importa.
    """
    if not entries:
        raise ValueError("el bloque `environments` está vacío")
    timeouts = timeouts or {}
    timeout_s = float(timeouts.get("environment_s", ENVIRONMENT_TIMEOUT_S))
    retries = int(timeouts.get("retries", ENVIRONMENT_RETRIES))
    registro = EnvironmentRegistry()
    for entrada in entries:
        if "id" not in entrada or "address" not in entrada:
            raise ValueError(f"cada ambiente necesita `id` y `address`: {entrada}")
        env_id = str(entrada["id"])
        if env_id in registro.registered():
            raise ValueError(f"ambiente repetido en la config: {env_id!r}")
        registro.register(env_id, EnvironmentClient(entrada["address"], timeout_s, retries))
    return registro


def _build_backend(
    config: dict[str, Any],
    dataset_config: dict[str, Any] | None = None,
    environments_config: list[dict[str, Any]] | None = None,
    timeouts: dict[str, Any] | None = None,
    world_model_config: dict[str, Any] | None = None,
    reward_config: dict[str, Any] | None = None,
) -> CoreInterface:
    tipo = config.get("type", "static")
    if tipo == "static":
        if world_model_config is not None:
            raise ValueError("el bloque `world_model` necesita el backend `fake`")
        if reward_config is not None:
            raise ValueError("el bloque `reward` necesita el backend `fake`")
        return StaticCoreBackend()
    if tipo == "fake":
        # Gateway Core real con componentes fake en memoria, salvo lo que la
        # config reemplace: `dataset` elige el Dataset vía build_dataset (Core
        # queda agnóstico del formato) y `environments` conecta procesos vla-env
        # (sin él, cualquier env_id obtiene un FakeEnvironment al vuelo) y
        # `world_model` conecta un proceso vla-wm (sin él, FakeWorldModel).
        from vla_core.dataset import build_dataset
        from vla_core.testing.fakes import make_fake_core

        dataset = build_dataset(dataset_config) if dataset_config else None
        environments = (
            build_environments(environments_config, timeouts)
            if environments_config is not None
            else None
        )
        world_model = (
            build_world_model_client(world_model_config, timeouts)
            if world_model_config is not None
            else None
        )
        return make_fake_core(
            demo_chunk_size=config.get("demo_chunk_size", 1),
            dataset=dataset,
            environments=environments,
            world_model=world_model,
            reward_model=(
                build_reward_model(reward_config, timeouts) if reward_config is not None else None
            ),
        )
    raise ValueError(
        f"Backend de Core desconocido: {tipo!r}. El gateway con componentes reales "
        "se agrega en fases posteriores."
    )


def build_core(config: dict[str, Any]) -> CoreServer:
    backend = _build_backend(
        config.get("backend", {"type": "static"}),
        config.get("dataset"),
        config.get("environments"),
        _check_timeouts(config.get("timeouts")),
        config.get("world_model"),
        config.get("reward"),
    )
    address = config.get("server", {}).get("address", "tcp://127.0.0.1:5555")
    return CoreServer(backend, address)
