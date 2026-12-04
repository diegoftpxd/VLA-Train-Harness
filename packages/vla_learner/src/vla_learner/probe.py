"""Sonda de embeddings: inferir y registrar las representaciones internas de un VLA.

Definida en ``docs/probe/Probe Design.md``. Tres piezas:

- :class:`EmbeddingProbe`: lo que implementa una política que expone embeddings
  (hoy ``Pi0Policy``): ``act_with_probes`` infiere igual que ``act`` y devuelve
  además los embeddings promediados por tipo de token.
- :class:`RecordingPolicy`: envuelve una política con ``EmbeddingProbe`` y, en cada
  inferencia, escribe un registro con :class:`ProbeWriter`. Es un ``VLAPolicy``, así
  que se puede usar donde se use cualquier política.
- :class:`ProbeWriter`: un ``.npz`` autocontenido por llamada (imagen, instrucción,
  embeddings, acción) y una línea en ``records.jsonl``.

No importa ningún modelo concreto: los adaptadores importan esto, no al revés.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor

from vla_learner.policy.interfaces import Capability, VLAPolicy
from vla_learner.types import ActionEvaluation, LossOutput, ModelInput, PolicyOutput


@dataclass
class ProbeOutput:
    """Resultado de una inferencia con sonda, para un batch de ``B`` filas."""

    output: PolicyOutput  # la misma acción que daría ``act``
    embeddings: dict[str, dict[str, Tensor]]  # punto -> tipo de token -> [B, D] float32 (CPU)
    n_tokens: dict[str, Tensor] = field(default_factory=dict)  # tipo -> [B] tokens promediados


@runtime_checkable
class EmbeddingProbe(Protocol):
    """Una política que, además de actuar, expone sus embeddings internos."""

    def act_with_probes(
        self, inputs: ModelInput, layers: Sequence[int] = ..., noise_seed: int | None = ...
    ) -> ProbeOutput: ...


def pool_prefix(
    hidden: Tensor,
    *,
    image_keys: list[str],
    tokens_per_slot: list[int],
    n_present: int,
    text_mask: Tensor,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Promedia los estados ocultos del prefijo por tipo de token.

    ``hidden`` es ``[B, L, D]`` sobre el prefijo: ranuras de imagen (``tokens_per_slot``,
    las ``n_present`` primeras con imagen real) y después el texto (``text_mask``
    ``[B, Lt]``, ``True`` en los tokens reales). Devuelve, en ``float32`` y en CPU:

    - ``image.<cam>``: promedio de los tokens de cada cámara presente;
    - ``text``: promedio de los tokens de texto reales (sin relleno);
    - ``all``: promedio de todos los tokens válidos (imágenes presentes + texto real);

    y la cantidad de tokens de cada promedio, por fila. Las ranuras vacías no entran.
    """
    if len(image_keys) != n_present:
        raise ValueError(f"image_keys tiene {len(image_keys)} cámaras; n_present={n_present}")
    inicio_texto = sum(tokens_per_slot)
    largo_texto = text_mask.shape[1]
    if hidden.shape[1] != inicio_texto + largo_texto:
        raise ValueError(
            f"el prefijo tiene {hidden.shape[1]} tokens; se esperaban "
            f"{inicio_texto} de imagen + {largo_texto} de texto"
        )
    oculto = hidden.float()
    filas = oculto.shape[0]
    valido = torch.zeros(filas, hidden.shape[1], dtype=torch.bool, device=hidden.device)
    promedios: dict[str, Tensor] = {}
    cuantos: dict[str, Tensor] = {}
    desde = 0
    for i, tokens in enumerate(tokens_per_slot):
        if i < n_present:
            promedios[f"image.{image_keys[i]}"] = oculto[:, desde : desde + tokens].mean(dim=1)
            cuantos[f"image.{image_keys[i]}"] = torch.full((filas,), tokens)
            valido[:, desde : desde + tokens] = True
        desde += tokens
    mascara = text_mask.to(hidden.device).bool()
    valido[:, inicio_texto:] = mascara
    for nombre, m in (("text", mascara), ("all", valido)):
        bloque = oculto[:, inicio_texto:] if nombre == "text" else oculto
        n = m.sum(dim=1)
        promedios[nombre] = (bloque * m.unsqueeze(-1)).sum(dim=1) / n.clamp(min=1).unsqueeze(-1)
        cuantos[nombre] = n
    return (
        {k: v.cpu() for k, v in promedios.items()},
        {k: v.cpu().to(torch.int32) for k, v in cuantos.items()},
    )


def _uint8_hwc(imagen: Tensor) -> np.ndarray:
    """Imagen del procesador (``[3, H, W]`` en ``[0, 1]``) → ``uint8`` HWC."""
    array = imagen.detach().float().cpu().clamp(0, 1).numpy()
    return (np.transpose(array, (1, 2, 0)) * 255.0).round().astype(np.uint8)


class ProbeWriter:
    """Escribe los registros de una corrida de la sonda.

    ``<out>/run.json`` (metadatos de la corrida), ``<out>/records/<call_id>.npz`` (uno
    por llamada, autocontenido) y ``<out>/records.jsonl`` (una línea por llamada, con
    los metadatos y la norma de cada embedding, para filtrar sin abrir los npz).
    """

    def __init__(self, out: Path, run_meta: dict[str, Any] | None = None) -> None:
        self.out = Path(out)
        (self.out / "records").mkdir(parents=True, exist_ok=True)
        self._indice = self.out / "records.jsonl"
        self._n = (
            sum(1 for _ in self._indice.open(encoding="utf-8")) if self._indice.exists() else 0
        )
        meta = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), **(run_meta or {})}
        (self.out / "run.json").write_text(
            json.dumps(meta, indent=1, default=str), encoding="utf-8"
        )

    def write(
        self,
        inputs: ModelInput,
        result: ProbeOutput,
        metas: Sequence[dict[str, Any]],
        noise_seed: int | None,
    ) -> list[str]:
        """Un registro por fila del batch. Devuelve los ``call_id`` escritos."""
        if len(metas) != inputs.batch_size:
            raise ValueError(f"{len(metas)} metadatos para un batch de {inputs.batch_size}")
        ids: list[str] = []
        with self._indice.open("a", encoding="utf-8") as indice:
            for b, meta in enumerate(metas):
                call_id = f"{self._n:06d}"
                arrays: dict[str, Any] = {}
                for clave, tensor in inputs.tensors.items():
                    if clave.startswith("image."):
                        arrays[clave] = _uint8_hwc(tensor[b])  # 1) la imagen que vio el modelo
                    elif clave in ("lang_tokens", "lang_masks", "state"):
                        arrays[clave] = tensor[b].detach().cpu().numpy()
                arrays["instruction"] = np.array(str(meta.get("instruction", "")))  # 2)
                normas: dict[str, float] = {}
                for punto, por_tipo in result.embeddings.items():  # 3) y 4)
                    for tipo, valores in por_tipo.items():
                        vector = valores[b].numpy().astype(np.float32)
                        arrays[f"emb.{punto}.{tipo}"] = vector
                        normas[f"{punto}.{tipo}"] = round(float(np.linalg.norm(vector)), 4)
                for tipo, n in result.n_tokens.items():
                    arrays[f"n_tokens.{tipo}"] = np.int32(n[b])
                acciones = result.output.actions[b].detach().float().cpu().numpy()
                arrays["action_raw"] = acciones  # 5) la acción generada
                arrays["noise_seed"] = np.int64(-1 if noise_seed is None else noise_seed)
                np.savez(self.out / "records" / f"{call_id}.npz", **arrays)
                linea = {
                    "call_id": call_id,
                    "file": f"records/{call_id}.npz",
                    **meta,
                    "noise_seed": noise_seed,
                    "norms": normas,
                }
                indice.write(json.dumps(linea, default=str) + "\n")
                ids.append(call_id)
                self._n += 1
        return ids


class RecordingPolicy(VLAPolicy):
    """Envuelve una política con :class:`EmbeddingProbe`: infiere igual y registra.

    :meth:`record` es la entrada de la sonda (con metadatos y semilla de ruido);
    :meth:`act` también registra, sin metadatos, para poder usarla donde se espere un
    ``VLAPolicy`` (por ejemplo en una evaluación por Core). El resto delega.
    """

    def __init__(
        self, policy: VLAPolicy, writer: ProbeWriter, layers: Sequence[int] = (9,)
    ) -> None:
        if not isinstance(policy, EmbeddingProbe):
            raise TypeError(
                f"{type(policy).__name__} no expone embeddings (no implementa act_with_probes)"
            )
        super().__init__()
        self.policy = policy
        self.writer = writer
        self.layers = list(layers)
        self.processor = policy.processor

    @property
    def capabilities(self) -> set[Capability]:
        return self.policy.capabilities

    @property
    def chunk_size(self) -> int:
        return self.policy.chunk_size

    @property
    def action_dim(self) -> int:
        return self.policy.action_dim

    def record(
        self,
        inputs: ModelInput,
        metas: Sequence[dict[str, Any]],
        noise_seed: int | None = None,
    ) -> ProbeOutput:
        probe: EmbeddingProbe = self.policy  # pyright: ignore[reportAssignmentType]
        resultado = probe.act_with_probes(inputs, layers=self.layers, noise_seed=noise_seed)
        self.writer.write(inputs, resultado, metas, noise_seed)
        return resultado

    def act(self, inputs: ModelInput, deterministic: bool = False) -> PolicyOutput:
        return self.record(inputs, [{} for _ in range(inputs.batch_size)]).output

    def evaluate_actions(
        self, inputs: ModelInput, actions: Tensor, extras: dict[str, Tensor] | None = None
    ) -> ActionEvaluation:
        return self.policy.evaluate_actions(inputs, actions, extras)

    def imitation_loss(self, inputs: ModelInput, actions: Tensor) -> LossOutput:
        return self.policy.imitation_loss(inputs, actions)

    def save_pretrained(self, directory: Path) -> None:
        self.policy.save_pretrained(directory)

    @classmethod
    def from_pretrained(cls, directory: Path) -> VLAPolicy:
        raise NotImplementedError(
            "RecordingPolicy envuelve una política ya construida: cargá esa política y "
            "envolvela con RecordingPolicy(policy, ProbeWriter(...))."
        )
