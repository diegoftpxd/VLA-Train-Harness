"""``build_world_model(config)``: construye el world model según ``type``.

Definido en ``docs/world-model/World Model Architecture.md``. Igual que
``build_environment`` en ``vla_env``: cada modelo se importa recién cuando la
config lo pide, así una dependencia pesada (torch, el código de Wan) no se carga
salvo que haga falta, y la instalación base de ``vla_wm`` sigue liviana.

Las claves del bloque se validan contra el constructor del modelo antes de
construirlo: una clave desconocida es ``ValueError`` con la lista válida, no un
``TypeError`` críptico.

Un modelo de video (subclase de ``VideoWorldModel``) recibe sus piezas armadas
desde sub-bloques: ``action:`` → ``ActionAdapter``, ``observation:`` →
``ObservationCodec`` y ``success:`` → ``SuccessDetector`` (``null`` o
``classifier``). ``record:`` (solo en modelos de video) le asigna un
``RolloutRecorder``. ``device``, ``dtype`` y ``gpu_memory_fraction`` son claves
del bloque de los modelos con pesos (``wan_libero``), que las aplican al cargar.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import numpy as np

from vla_common.world_model import WorldModel
from vla_wm.actions import ActionAdapter, ActionStats
from vla_wm.observations import ObservationCodec
from vla_wm.success import (
    WAN_INSTALL,
    ClassifierSuccessDetector,
    NullSuccessDetector,
    SuccessDetector,
)
from vla_wm.video import build_recorder
from vla_wm.video_model import VideoWorldModel

# ``type`` → "módulo:Clase". El import es perezoso (ver arriba).
WORLD_MODEL_TYPES = {
    "reach": "vla_wm.reach:ReachWorldModel",
    # Modelo de video falso y determinista: prueba la base, la CLI y los videos sin pesos.
    "fake_video": "vla_wm.testing.fake_video:FakeVideoWorldModel",
    # WoVR/RLinf sobre Wan2.2 (extra `wan`, venv propio). El módulo importa torch y
    # el fork de DiffSynth recién al cargar: sin el extra, el error sale de `_load`
    # con el comando de instalación (WCLI-04).
    "wan_libero": "vla_wm.wan:WanLiberoWorldModel",
}

# Cómo se instalan las dependencias opcionales de cada modelo.
INSTALL: dict[str, str] = {"wan_libero": WAN_INSTALL}

# Claves del bloque que no son del constructor: las usa la CLI.
_CLAVES_DE_LA_CLI = ("type", "smoke_action", "record")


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
        comando = INSTALL.get(tipo, f"uv sync --package vla-wm --extra {tipo}")
        raise ImportError(
            f"el world model {tipo!r} necesita dependencias opcionales: {comando} ({error})"
        ) from error


def _stats(valor: Any) -> ActionStats | None:
    if valor is None:
        return None
    if isinstance(valor, dict):
        return ActionStats(**{k: np.asarray(v, dtype=np.float32) for k, v in valor.items()})
    return ActionStats.load(valor)


def _success(config: dict[str, Any]) -> SuccessDetector:
    opciones = dict(config)
    tipo = opciones.pop("type", "null")
    if tipo == "null":
        return NullSuccessDetector(**opciones)
    if tipo == "classifier":
        return ClassifierSuccessDetector(**opciones)
    raise ValueError(f"detector de éxito desconocido: {tipo!r}. Disponibles: classifier, null")


def _piezas_de_video(opciones: dict[str, Any]) -> dict[str, Any]:
    """Reemplaza los sub-bloques ``action``/``observation``/``success`` por las piezas."""
    piezas = dict(opciones)
    if "action" in piezas:
        accion = dict(piezas.pop("action"))
        accion["stats"] = _stats(accion.get("stats"))
        piezas["action_adapter"] = ActionAdapter(**accion)
    if "observation" in piezas:
        piezas["codec"] = ObservationCodec(**piezas.pop("observation"))
    if "success" in piezas:
        piezas["success"] = _success(piezas["success"])
    return piezas


def build_world_model(config: dict[str, Any]) -> WorldModel:
    if "type" not in config:
        disponibles = ", ".join(sorted(WORLD_MODEL_TYPES))
        raise ValueError(f"falta `type` en el bloque world_model. Disponibles: {disponibles}")
    tipo = config["type"]
    clase = _clase(tipo)
    opciones = {k: v for k, v in config.items() if k not in _CLAVES_DE_LA_CLI}
    es_video = issubclass(clase, VideoWorldModel)
    if es_video:
        opciones = _piezas_de_video(opciones)
    validas = [p for p in inspect.signature(clase).parameters if p != "self"]
    desconocidas = sorted(set(opciones) - set(validas))
    if desconocidas:
        raise ValueError(
            f"claves desconocidas para el world model {tipo!r}: {desconocidas}. Válidas: {validas}"
        )
    grabar = config.get("record")
    if grabar and not es_video:
        raise ValueError(f"`record` solo se soporta en modelos de video; {tipo!r} no lo es")
    model = clase(**opciones)
    if grabar:
        assert isinstance(model, VideoWorldModel)
        model.recorder = build_recorder(grabar)
    return model
