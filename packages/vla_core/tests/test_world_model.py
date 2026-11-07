"""Suite WM contra el ``FakeWorldModel`` y contra el ``WorldModelClient``."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from vla_common.testing.contracts import WorldModelContract
from vla_common.types import Action, ActionChunk, Observation
from vla_core.rpc import RouterServer
from vla_core.testing.fakes import MAX_STEPS, FakeEnvironment, FakeWorldModel, serve_world_model
from vla_core.world_model import WorldModel, WorldModelClient

pytestmark = pytest.mark.fast


def _fake(max_steps: int | None = None, always_success: bool = False) -> FakeWorldModel:
    return FakeWorldModel(max_steps=max_steps or MAX_STEPS, always_success=always_success)


class _WorldModelInputs:
    @pytest.fixture
    def sample_observation(self) -> Observation:
        return FakeEnvironment().reset(task=None, seed=0)

    @pytest.fixture
    def sample_chunk(self) -> ActionChunk:
        return [Action(values=np.zeros(2, dtype=np.float32))]


class TestFakeWorldModel(_WorldModelInputs, WorldModelContract):
    @pytest.fixture
    def make_world_model(self):  # noqa: ANN201
        return _fake


class TestWorldModelClient(_WorldModelInputs, WorldModelContract):
    @pytest.fixture
    def make_world_model(self) -> Iterator:
        abiertos: list[tuple[RouterServer, WorldModelClient]] = []

        def make(max_steps: int | None = None, always_success: bool = False) -> WorldModel:
            server = serve_world_model(_fake(max_steps, always_success))
            client = WorldModelClient(server.start(), timeout_s=5.0)
            abiertos.append((server, client))
            return client

        yield make
        for server, client in abiertos:
            client.close()
            server.stop()
