"""Suites de contrato de los componentes de Core.

Las importan tanto los tests de los *fakes* como, en el futuro, los de las
implementaciones reales (un Dataset de verdad, un WorldModel). Cada suite deja
abstracto un *fixture* con la instancia bajo prueba. Las suites ENV y WM viven en
``vla_common.testing.contracts`` (las comparten Core con ``vla_env`` y ``vla_wm``).
"""

from vla_core.testing.contracts.dataset_contract import (
    AppendableDatasetContract,
    DatasetContract,
)
from vla_core.testing.contracts.episode_store_contract import EpisodeStoreContract
from vla_core.testing.contracts.reward_model_contract import RewardModelContract

__all__ = [
    "AppendableDatasetContract",
    "DatasetContract",
    "EpisodeStoreContract",
    "RewardModelContract",
]
