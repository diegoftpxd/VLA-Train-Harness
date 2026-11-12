"""Contrato y protocolo del WorldModel, compartidos por Core y ``vla_wm``.

Definido en ``docs/world-model/World Model Design.md`` y ``World Model
Architecture.md``. El WorldModel predice cómo cambian las observaciones ante
secuencias de acciones: ``encode`` lleva una observación real a un estado
latente y ``rollout`` simula varias secuencias desde ahí. Core lo consume (por
un cliente ``DEALER``) y ``vla_wm`` lo implementa y sirve (con un ``ROUTER``);
los dos se encuentran solo aquí, así que ninguno depende del otro. Como el resto
de ``vla_common``, este módulo no hace I/O: nada de ``zmq`` ni ``torch``.

Convenciones que todo world model cumple (las verifica la suite WM):

- ``rollout`` devuelve un ``StepResult`` por chunk de cada secuencia, con
  ``reward=None`` (la recompensa la agrega Core). La terminación es parte de la
  dinámica que conoce el modelo: si el paso predicho termina el episodio, la
  secuencia se corta ahí, a mitad de chunk si hace falta, igual que un ambiente.
- ``info`` de cada paso trae ``success: bool``, ``wm_steps: int`` (acciones de
  bajo nivel imaginadas desde el inicio) y ``proprio_predicted: bool``.
- Las acciones llegan en unidades del ambiente y las imágenes predichas son
  ``float32``, CHW, de 3 canales, con valores en ``[0, 1]``.
- Core no mira el latente: lo recibe de ``encode`` y lo devuelve en ``rollout``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vla_common import wire
from vla_common.environment import check_action_chunk
from vla_common.types import ActionChunk, Array, Observation, StepResult


@dataclass
class WorldModelSpec:
    """Lo que un world model declara: Core lo valida antes de mandarle trabajo."""

    action_dim: int  # en unidades del ambiente, no la dimensión nativa del modelo
    cameras: list[str]  # nombres canónicos de las cámaras de cada observación predicha
    max_steps: int  # acciones de bajo nivel desde el inicio antes de truncar
    native_chunk: int  # acciones por ventana nativa del modelo (1 si no aplica)
    image_size: int  # lado de las imágenes canónicas que devuelve

    def __post_init__(self) -> None:
        for nombre in ("action_dim", "max_steps", "native_chunk", "image_size"):
            valor = getattr(self, nombre)
            if valor <= 0:
                raise ValueError(f"WorldModelSpec.{nombre} debe ser > 0; vale {valor}")
        if not self.cameras:
            raise ValueError("WorldModelSpec.cameras no puede estar vacío")
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError(f"WorldModelSpec.cameras tiene nombres repetidos: {self.cameras}")


@dataclass
class LatentState:
    """Estado latente del world model. Su contenido es propio del modelo.

    ``values`` es el latente principal; ``extras`` guarda arrays adicionales (por
    ejemplo, las imágenes y el ``proprio`` del inicio) e ``info`` metadatos que
    viajan en msgpack (``type`` del modelo que lo creó, ``step``, ``instruction``).
    """

    values: Array
    extras: dict[str, Array] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)


class WorldModel(ABC):
    @property
    @abstractmethod
    def spec(self) -> WorldModelSpec:
        """Constante durante la vida del objeto."""

    @abstractmethod
    def encode(self, observation: Observation) -> LatentState: ...

    @abstractmethod
    def rollout(
        self, latent: LatentState, action_sequences: list[list[ActionChunk]]
    ) -> list[list[StepResult]]:
        """Pasos predichos: una lista por secuencia, un ``StepResult`` por chunk,
        con ``reward=None``. Una secuencia se corta antes si el paso predicho
        termina o trunca el episodio. Valida las acciones con
        ``check_action_sequences`` antes de predecir y no modifica ``latent``."""

    def rollout_step(
        self, latents: list[LatentState], chunks: list[ActionChunk]
    ) -> list[tuple[StepResult, LatentState]]:
        """**Lazo cerrado:** avanza un chunk desde cada latente y devuelve el paso
        predicho (``reward=None``) y el latente desde donde seguir.

        A diferencia de ``rollout`` (un inicio, secuencias decididas de antemano),
        cada latente es una secuencia distinta: el Learner decide el chunk
        siguiente mirando la observación imaginada. El latente devuelto lleva el
        contexto del modelo y el contador de pasos, así que encadenar
        ``rollout_step`` equivale a ``rollout`` de la secuencia completa (WM-14). Un
        latente cuyo paso ya terminó o truncó el episodio (``info["done"]``) es un
        error (WM-16). Valida las acciones como ``rollout``.
        """
        raise NotImplementedError(f"{type(self).__name__} no implementa rollout_step")

    def close(self) -> None:  # noqa: B027  (no-op por defecto; los modelos con GPU lo redefinen)
        """Libera recursos (GPU, videos abiertos). Idempotente."""


def check_step_latents(
    latents: list[LatentState], chunks: list[ActionChunk], action_dim: int
) -> None:
    """Regla de entrada de ``rollout_step``: un chunk válido por latente y ningún
    latente de un episodio ya terminado."""
    if len(latents) != len(chunks):
        raise ValueError(f"{len(latents)} latentes y {len(chunks)} chunks")
    if not latents:
        raise ValueError("rollout_step sin latentes")
    for i, (latent, chunk) in enumerate(zip(latents, chunks, strict=True)):
        if latent.info.get("done"):
            raise ValueError(
                f"el latente {i} es de un episodio terminado; hace falta un inicio nuevo"
            )
        try:
            check_action_chunk(chunk, action_dim)
        except ValueError as error:
            raise ValueError(f"chunk {i}: {error}") from error


def check_action_sequences(action_sequences: list[list[ActionChunk]], action_dim: int) -> None:
    """Levanta ``ValueError`` si no hay secuencias, si alguna está vacía o si
    algún chunk no cumple ``check_action_chunk``. Es la única definición de esa
    regla para el WorldModel: la usan Core (antes de llamar al modelo) y los
    modelos (antes de predecir)."""
    if not action_sequences:
        raise ValueError("no hay secuencias de acciones")
    for i, secuencia in enumerate(action_sequences):
        if not secuencia:
            raise ValueError(f"la secuencia {i} está vacía")
        for j, chunk in enumerate(secuencia):
            try:
                check_action_chunk(chunk, action_dim)
            except ValueError as error:
                raise ValueError(f"secuencia {i}, chunk {j}: {error}") from error


# -- Protocolo ZeroMQ del WorldModel ----------------------------------------


def spec_to_wire(spec: WorldModelSpec) -> dict[str, Any]:
    return {
        "action_dim": spec.action_dim,
        "cameras": list(spec.cameras),
        "max_steps": spec.max_steps,
        "native_chunk": spec.native_chunk,
        "image_size": spec.image_size,
    }


def spec_from_wire(data: dict[str, Any]) -> WorldModelSpec:
    return WorldModelSpec(
        action_dim=data["action_dim"],
        cameras=list(data["cameras"]),
        max_steps=data["max_steps"],
        native_chunk=data["native_chunk"],
        image_size=data["image_size"],
    )


def latent_to_wire(latent: LatentState) -> dict[str, Any]:
    return {"values": latent.values, "extras": dict(latent.extras), "info": dict(latent.info)}


def latent_from_wire(data: dict[str, Any]) -> LatentState:
    # ``extras``/``info`` son opcionales: acepta el formato viejo (solo ``values``).
    return LatentState(
        values=np.asarray(data["values"]),
        extras={k: np.asarray(v) for k, v in data.get("extras", {}).items()},
        info=dict(data.get("info", {})),
    )


def handle_world_model(request: dict[str, Any], model: WorldModel) -> dict[str, Any]:
    """Despacha un request del protocolo de WorldModel contra ``model``.

    Es la única definición del protocolo del lado servidor: la usan el
    ``WorldModelServer`` de ``vla_wm`` y los servidores de prueba de Core.
    """
    call = request["call"]
    if call == "spec":
        return {"spec": spec_to_wire(model.spec)}
    if call == "encode":
        latent = model.encode(wire.observation_from_wire(request["observation"]))
        return {"latent": latent_to_wire(latent)}
    if call == "rollout":
        secuencias = [
            [wire.action_chunk_from_wire(c) for c in seq] for seq in request["action_sequences"]
        ]
        predichos = model.rollout(latent_from_wire(request["latent"]), secuencias)
        return {"sequences": [[wire.step_result_to_wire(r) for r in seq] for seq in predichos]}
    if call == "rollout_step":
        pasos = model.rollout_step(
            [latent_from_wire(d) for d in request["latents"]],
            [wire.action_chunk_from_wire(c) for c in request["chunks"]],
        )
        return {"results": [[wire.step_result_to_wire(r), latent_to_wire(lat)] for r, lat in pasos]}
    if call == "close":
        model.close()
        return {}
    raise ValueError(f"Llamada desconocida de WorldModel: {call!r}")
