"""Fuentes de datos: entregan el siguiente batch al Learner.

Definidas en ``docs/learner/Learner Design.md``. ``SupervisedSource`` tira de demos;
``EnvRolloutSource`` y ``WorldModelRolloutSource`` usan el ``RolloutCollector``;
``MixedSource`` combina fuentes del mismo tipo de batch.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

import torch

from vla_common import Observation
from vla_learner.data.collector import RolloutCollector
from vla_learner.data.core_client import CoreClientProtocol
from vla_learner.policy.interfaces import VLAPolicy
from vla_learner.types import Batch, RolloutBatch, SupervisedBatch


class DataSource(ABC):
    @property
    @abstractmethod
    def batch_type(self) -> type[Batch]: ...

    @abstractmethod
    def next_batch(self, policy: VLAPolicy) -> Batch:
        """Recibe la política porque las fuentes de rollouts la usan para actuar."""


class StartSelector(ABC):
    @abstractmethod
    def select(self, n: int) -> list[Observation | tuple[str, int]]:
        """Desde dónde simular: observaciones reales o (episode_id, paso) registrados."""


class SupervisedSource(DataSource):
    def __init__(
        self, client: CoreClientProtocol, batch_size: int, filters: dict | None = None
    ) -> None:
        self.client = client
        self.batch_size = batch_size
        self.filters = filters

    @property
    def batch_type(self) -> type[Batch]:
        return SupervisedBatch

    def next_batch(self, policy: VLAPolicy) -> Batch:
        pares = self.client.sample_supervised(self.batch_size, self.filters)
        observaciones = [obs for obs, _ in pares]
        inputs = policy.processor(observaciones)
        actions = torch.stack(
            [
                torch.stack([torch.as_tensor(a.values, dtype=torch.float32) for a in chunk])
                for _, chunk in pares
            ]
        )
        return SupervisedBatch(inputs=inputs, actions=actions)


class EnvRolloutSource(DataSource):
    def __init__(
        self,
        collector: RolloutCollector,
        env_ids: list[str],
        steps_per_batch: int,
        group_size: int = 1,
    ) -> None:
        if steps_per_batch % len(env_ids) != 0:
            raise ValueError("steps_per_batch debe ser múltiplo de len(env_ids).")
        self.collector = collector
        self.env_ids = env_ids
        self.steps_per_batch = steps_per_batch
        self.group_size = group_size

    @property
    def batch_type(self) -> type[Batch]:
        return RolloutBatch

    def next_batch(self, policy: VLAPolicy) -> Batch:
        num_steps = self.steps_per_batch // len(self.env_ids)
        return self.collector.collect_env(
            policy, self.env_ids, num_steps, group_size=self.group_size
        )


class WorldModelRolloutSource(DataSource):
    def __init__(
        self,
        collector: RolloutCollector,
        start_selector: StartSelector,
        sequences_per_start: int,
        horizon: int,
        num_starts: int = 1,
    ) -> None:
        self.collector = collector
        self.start_selector = start_selector
        self.sequences_per_start = sequences_per_start
        self.horizon = horizon
        self.num_starts = num_starts

    @property
    def batch_type(self) -> type[Batch]:
        return RolloutBatch

    def next_batch(self, policy: VLAPolicy) -> Batch:
        starts = self.start_selector.select(self.num_starts)
        return self.collector.collect_world_model(
            policy, starts, self.sequences_per_start, self.horizon
        )


class StartRotation:
    """Rota los inicios ``(task, seed)`` de GRPO por episodios.

    Recorre el producto ``tasks × seeds`` en un orden barajado con ``shuffle_seed``
    y vuelve a empezar al agotarlo. En LIBERO la semilla elige
    ``init_states[seed % N]`` (``LiberoEnvironment.reset``), así que los miembros
    de un grupo arrancan exactamente del mismo estado. ``tasks=[None]`` deja la
    tarea al ambiente; ``seeds=[None]`` da inicios aleatorios (sin grupos
    comparables: solo sirve con ``group_size=1``).
    """

    def __init__(
        self,
        tasks: list[str | None] | None = None,
        seeds: list[int | None] | None = None,
        shuffle_seed: int = 0,
    ) -> None:
        tareas: list[str | None] = list(tasks) if tasks else [None]
        semillas: list[int | None] = list(seeds) if seeds else [None]
        self._pares = [(t, s) for t in tareas for s in semillas]
        self._rng = random.Random(shuffle_seed)
        self._orden: list[tuple[str | None, int | None]] = []

    def next(self, n: int) -> list[tuple[str | None, int | None]]:
        salida: list[tuple[str | None, int | None]] = []
        while len(salida) < n:
            if not self._orden:
                self._orden = list(self._pares)
                self._rng.shuffle(self._orden)
            salida.append(self._orden.pop())
        return salida


class EnvEpisodeSource(DataSource):
    """GRPO por episodios en el ambiente real (``type: env_episodes``).

    ``env_ids`` se parte en grupos de ``group_size``; cada grupo corre un episodio
    completo desde el mismo ``(task, seed)``. Ver ``collect_env_episodes``.
    """

    def __init__(
        self,
        collector: RolloutCollector,
        env_ids: list[str],
        group_size: int,
        starts: StartRotation,
        max_chunks: int,
    ) -> None:
        if group_size < 2 or len(env_ids) % group_size != 0:
            raise ValueError("env_episodes: group_size >= 2 y len(env_ids) múltiplo de group_size.")
        self.collector = collector
        self.env_ids = env_ids
        self.group_size = group_size
        self.starts = starts
        self.max_chunks = max_chunks

    @property
    def batch_type(self) -> type[Batch]:
        return RolloutBatch

    def next_batch(self, policy: VLAPolicy) -> Batch:
        inicios = self.starts.next(len(self.env_ids) // self.group_size)
        return self.collector.collect_env_episodes(
            policy, self.env_ids, inicios, self.group_size, self.max_chunks
        )


class WorldModelEpisodeSource(DataSource):
    """GRPO por episodios imaginados en lazo cerrado (``type: world_model_episodes``).

    Por batch: ``num_starts`` inicios reales (``reset`` en los ``env_ids``) y
    ``group_size`` secuencias por inicio, que la política conduce chunk a chunk
    sobre las observaciones que imagina el WorldModel. Ver
    ``collect_world_model_episodes``.
    """

    def __init__(
        self,
        collector: RolloutCollector,
        env_ids: list[str],
        group_size: int,
        num_starts: int,
        starts: StartRotation,
        max_chunks: int,
    ) -> None:
        if group_size < 2 or num_starts < 1 or not env_ids:
            raise ValueError("world_model_episodes: group_size >= 2, num_starts >= 1 y env_ids.")
        self.collector = collector
        self.env_ids = env_ids
        self.group_size = group_size
        self.num_starts = num_starts
        self.starts = starts
        self.max_chunks = max_chunks
        self._batches = 0

    @property
    def batch_type(self) -> type[Batch]:
        return RolloutBatch

    def next_batch(self, policy: VLAPolicy) -> Batch:
        self._batches += 1
        return self.collector.collect_world_model_episodes(
            policy,
            self.env_ids,
            self.starts.next(self.num_starts),
            self.group_size,
            self.max_chunks,
            batch_id=self._batches,
        )


class MixedSource(DataSource):
    def __init__(self, sources: list[DataSource], weights: list[float], seed: int = 0) -> None:
        tipos = {source.batch_type for source in sources}
        if len(tipos) != 1:
            raise ValueError("MixedSource exige que todas las fuentes tengan el mismo batch_type.")
        self.sources = sources
        self.weights = weights
        self._rng = random.Random(seed)

    @property
    def batch_type(self) -> type[Batch]:
        return self.sources[0].batch_type

    def next_batch(self, policy: VLAPolicy) -> Batch:
        (fuente,) = self._rng.choices(self.sources, weights=self.weights, k=1)
        return fuente.next_batch(policy)
