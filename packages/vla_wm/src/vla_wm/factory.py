"""``build_world_model(config)``: construye el world model según ``type``.

Definido en ``docs/world-model/World Model Architecture.md``. Igual que
``build_environment`` en ``vla_env``: cada modelo se importa recién cuando la
config lo pide, así una dependencia pesada (torch, el código de Wan) no se carga
salvo que haga falta, y la instalación base de ``vla_wm`` sigue liviana.

Las claves del bloque se validan contra el constructor del modelo antes de
construirlo: una clave desconocida es ``ValueError`` con la lista válida, no un
``TypeError`` críptico.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

from vla_common.world_model import WorldModel

# ``type`` → "módulo:Clase". El import es perezoso (ver arriba).
WORLD_MODEL_TYPES = {
    "reach": "vla_wm.reach:ReachWorldModel",
}

# Grupo opcional de uv que necesita cada modelo con dependencias.
EXTRAS: dict[str, str] = {}

# Claves del bloque que no son del constructor: las usa la CLI.
_CLAVES_DE_LA_CLI = ("type", "smoke_action")


def _clase(tipo: str) -> type[WorldModel]:
    if tipo not in WORLD_MODEL_TYPES:
        raise ValueError(
            f"tipo de world model desconocido: {tipo!r}. "
            f"Disponibles: {', '.join(sorted(WORLD_MODEL_TYPES))}"
        )
    modulo, nombre = WORLD_MODEL_TYPES[tipo].split(":")
    try:
        return getattr(importlib.import_module(modulo), nombre)
    except ImportError as error:
        extra = EXTRAS.get(tipo, tipo)
        raise ImportError(
            f"el world model {tipo!r} necesita dependencias opcionales: "
            f"`uv sync --extra {extra}` ({error})"
        ) from error


def build_world_model(config: dict[str, Any]) -> WorldModel:
    if "type" not in config:
        disponibles = ", ".join(sorted(WORLD_MODEL_TYPES))
        raise ValueError(f"falta `type` en el bloque world_model. Disponibles: {disponibles}")
    tipo = config["type"]
    clase = _clase(tipo)
    opciones = {k: v for k, v in config.items() if k not in _CLAVES_DE_LA_CLI}
    validas = [p for p in inspect.signature(clase).parameters if p != "self"]
    desconocidas = sorted(set(opciones) - set(validas))
    if desconocidas:
        raise ValueError(
            f"claves desconocidas para el world model {tipo!r}: {desconocidas}. Válidas: {validas}"
        )
    return clase(**opciones)
