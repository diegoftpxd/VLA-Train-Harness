"""``ActionStats`` y ``ActionAdapter``: acciones del ambiente → entrada del modelo.

Definidos en ``docs/world-model/World Model Architecture.md``. El WorldModel
recibe las acciones en unidades del ambiente (como las devuelve la política y
como las guarda el dataset); el adaptador es lo único que sabe cómo las quiere
el modelo. Aplica, en este orden:

1. ``select``: reordena o recorta dimensiones;
2. ``gripper``: convierte la convención del gripper (última dimensión);
3. la normalización (``identity``, ``mean_std`` o ``min_max``).

``min_max`` lleva ``[low, high]`` a ``[-1, 1]``. Todo en numpy: ni Core ni el
Learner se enteran de la representación nativa.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from vla_common.types import ActionChunk, Array

NormMode = Literal["identity", "mean_std", "min_max"]
GripperMode = Literal["identity", "libero_to_01", "flip"]

_EPS = 1e-8


@dataclass
class ActionStats:
    """Estadísticas de normalización del modelo, en su espacio nativo."""

    mean: Array | None = None
    std: Array | None = None
    low: Array | None = None
    high: Array | None = None

    @classmethod
    def load(cls, path: str | Path) -> ActionStats:
        """Lee un ``.npz`` o un ``.json`` con las claves ``mean``/``std``/``low``/``high``."""
        ruta = Path(path)
        if ruta.suffix == ".npz":
            with np.load(ruta) as datos:
                valores = {k: np.asarray(datos[k], dtype=np.float32) for k in datos.files}
        elif ruta.suffix == ".json":
            crudo = json.loads(ruta.read_text(encoding="utf-8"))
            valores = {k: np.asarray(v, dtype=np.float32) for k, v in crudo.items()}
        else:
            raise ValueError(f"estadísticas de acción en formato desconocido: {ruta}")
        desconocidas = set(valores) - {"mean", "std", "low", "high"}
        if desconocidas:
            raise ValueError(f"claves desconocidas en {ruta}: {sorted(desconocidas)}")
        return cls(**valores)


class ActionAdapter:
    def __init__(
        self,
        env_action_dim: int,
        *,
        native_dim: int | None = None,
        mode: NormMode = "identity",
        stats: ActionStats | None = None,
        gripper: GripperMode = "identity",
        select: list[int] | None = None,
    ) -> None:
        if select is not None and any(not 0 <= i < env_action_dim for i in select):
            raise ValueError(f"select {select} fuera de las {env_action_dim} dimensiones")
        self.env_action_dim = env_action_dim
        self._select = list(select) if select is not None else None
        self.native_dim = native_dim or (len(select) if select is not None else env_action_dim)
        if self._select is not None and len(self._select) != self.native_dim:
            raise ValueError(
                f"select tiene {len(self._select)} dimensiones; native_dim={self.native_dim}"
            )
        if self._select is None and self.native_dim != env_action_dim:
            raise ValueError("native_dim distinto de la dimensión del ambiente necesita `select`")
        if gripper not in ("identity", "libero_to_01", "flip"):
            raise ValueError(f"gripper desconocido: {gripper!r}")
        self._gripper = gripper
        self._mode = mode
        self._stats = stats or ActionStats()
        self._check_stats()

    def _check_stats(self) -> None:
        requeridas = {"identity": (), "mean_std": ("mean", "std"), "min_max": ("low", "high")}
        if self._mode not in requeridas:
            raise ValueError(f"normalización desconocida: {self._mode!r}")
        for nombre in requeridas[self._mode]:
            valor = getattr(self._stats, nombre)
            if valor is None:
                raise ValueError(f"la normalización {self._mode!r} necesita `{nombre}`")
            if np.shape(valor) != (self.native_dim,):
                raise ValueError(
                    f"`{nombre}` tiene forma {np.shape(valor)}; se esperaba ({self.native_dim},)"
                )

    def to_native(self, chunk: ActionChunk) -> Array:
        """``[len(chunk), native_dim]`` ``float32``, listo para el modelo."""
        x = np.stack([np.asarray(a.values, dtype=np.float32) for a in chunk])
        if self._select is not None:
            x = x[:, self._select]
        else:
            x = x.copy()
        if self._gripper == "libero_to_01":
            x[:, -1] = (x[:, -1] + 1.0) / 2.0
        elif self._gripper == "flip":
            x[:, -1] = -x[:, -1]
        if self._mode == "mean_std":
            assert self._stats.mean is not None and self._stats.std is not None
            x = (x - self._stats.mean) / np.maximum(self._stats.std, _EPS)
        elif self._mode == "min_max":
            assert self._stats.low is not None and self._stats.high is not None
            rango = np.maximum(self._stats.high - self._stats.low, _EPS)
            x = 2.0 * (x - self._stats.low) / rango - 1.0
        return x.astype(np.float32)
