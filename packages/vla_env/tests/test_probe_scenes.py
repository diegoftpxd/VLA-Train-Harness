"""Suite PRB-SC: el banco de escenas de la sonda (``scripts/probe_scenes.py``).

Contra el ManiSkill falso de ``test_env_maniskill.py``. Ver
``docs/probe/Probe Design.md`` (sección "Tests").
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml
from test_env_maniskill import FakeBackend

from vla_env import maniskill as ms

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    """ManiSkill falso (el de test_env_maniskill.py) en lugar del real."""
    falso = FakeBackend()
    monkeypatch.setattr(ms, "maniskill_backend", falso.backend)
    return falso


@pytest.fixture(scope="module")
def probe_scenes() -> ModuleType:
    ruta = REPO / "scripts" / "probe_scenes.py"
    spec = importlib.util.spec_from_file_location("probe_scenes", ruta)
    assert spec is not None and spec.loader is not None
    modulo = importlib.util.module_from_spec(spec)
    sys.modules["probe_scenes"] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def _env(tareas: list[dict]) -> ms.ManiSkillEnvironment:
    return ms.ManiSkillEnvironment(
        tasks=tareas,
        cameras={"observation.images.base_0_rgb": "base_camera"},
        proprio="libero_eef",
        image_size=None,
    )


TAREAS = [
    {"instruction": "reach the goal", "env_id": "FakePick-v1"},
    {"instruction": "push it", "env_id": "FakePush-v1"},
]


def test_prbsc01_una_escena_por_tarea_y_semilla(
    probe_scenes: ModuleType,
    fake: FakeBackend,
    tmp_path: Path,
) -> None:
    env_ids = {t["instruction"]: t["env_id"] for t in TAREAS}
    resumen = probe_scenes.build_scene_bank(_env(TAREAS), env_ids, [0, 1, 2], ["", "x"], tmp_path)
    ids = [e["scene_id"] for e in resumen["scenes"]]
    assert ids == [f"{e}_s{s}" for e in ("FakePick-v1", "FakePush-v1") for s in (0, 1, 2)]
    lineas = [json.loads(x) for x in (tmp_path / "scenes.jsonl").read_text().splitlines()]
    assert lineas == resumen["scenes"]
    with np.load(tmp_path / "FakePush-v1_s1.npz") as datos:
        imagen = datos["image.observation.images.base_0_rgb"]
        assert imagen.dtype == np.uint8 and imagen.ndim == 3 and imagen.shape[-1] == 3
        assert datos["proprio"].shape == (8,) and datos["proprio"].dtype == np.float32
        assert str(datos["instruction"]) == "push it"


def test_prbsc02_pool_de_instrucciones(
    probe_scenes: ModuleType,
    fake: FakeBackend,
    tmp_path: Path,
) -> None:
    env_ids = {t["instruction"]: t["env_id"] for t in TAREAS}
    probe_scenes.build_scene_bank(_env(TAREAS), env_ids, [0], ["", "sing a song"], tmp_path)
    pool = json.loads((tmp_path / "instructions.json").read_text())
    assert [p["instruction"] for p in pool] == ["reach the goal", "push it", "", "sing a song"]
    assert [p["kind"] for p in pool] == ["task", "task", "control", "control"]
    assert pool[1]["env_id"] == "FakePush-v1" and pool[2]["env_id"] is None


def test_prbsc03_escenas_deterministas(
    probe_scenes: ModuleType,
    fake: FakeBackend,
    tmp_path: Path,
) -> None:
    env_ids = {t["instruction"]: t["env_id"] for t in TAREAS}
    for carpeta in ("a", "b"):
        probe_scenes.build_scene_bank(_env(TAREAS), env_ids, [3], [], tmp_path / carpeta)
    for nombre in ("FakePick-v1_s3.npz", "FakePush-v1_s3.npz"):
        with np.load(tmp_path / "a" / nombre) as a, np.load(tmp_path / "b" / nombre) as b:
            assert all(np.array_equal(a[k], b[k]) for k in a.files)


def test_prbsc04_una_tarea_rota_no_frena_el_banco(
    probe_scenes: ModuleType,
    fake: FakeBackend,
    tmp_path: Path,
) -> None:
    tareas = [*TAREAS, {"instruction": "otro brazo", "env_id": "Fake8D-v1"}]
    env_ids = {t["instruction"]: t["env_id"] for t in tareas}
    resumen = probe_scenes.build_scene_bank(_env(tareas), env_ids, [0, 1], [], tmp_path)
    assert "Fake8D-v1" in resumen["failures"]  # otro espacio de acciones
    assert {e["env_id"] for e in resumen["scenes"]} == {"FakePick-v1", "FakePush-v1"}
    pool = json.loads((tmp_path / "instructions.json").read_text())
    assert "otro brazo" not in [p["instruction"] for p in pool]
    assert json.loads((tmp_path / "failures.json").read_text()) == resumen["failures"]


def test_prbsc05_config_del_banco_valida() -> None:
    config = yaml.safe_load((REPO / "configs" / "probe" / "scenes_tabletop.yaml").read_text())
    bloque = config["environment"]
    tareas = ms.parse_tasks(bloque["tasks"])
    assert len(tareas) == 13 and bloque["proprio"] in ms.PROPRIO_PRESETS
    assert list(bloque["cameras"]) == [
        "observation.images.base_0_rgb",
        "observation.images.left_wrist_0_rgb",
    ]
    assert config["probe"]["seeds"] and "" in config["probe"]["controls"]


def test_prbsc06_subconjunto_de_tareas(
    probe_scenes: ModuleType, fake: FakeBackend, tmp_path: Path
) -> None:
    resumen = probe_scenes.build_scene_bank(
        _env(TAREAS), {"push it": "corto"}, [0], [], tmp_path, tasks=["push it"]
    )
    assert [e["scene_id"] for e in resumen["scenes"]] == ["corto_s0"]
    assert [p["instruction"] for p in resumen["instructions"]] == ["push it"]
    with pytest.raises(ValueError, match="no tiene"):
        probe_scenes.build_scene_bank(_env(TAREAS), {}, [0], [], tmp_path, tasks=["otra"])


def test_prbsc07_banco_libero_del_mismo_tamano() -> None:
    tabletop, libero = (
        yaml.safe_load((REPO / "configs" / "probe" / f"scenes_{n}.yaml").read_text())
        for n in ("tabletop", "libero")
    )
    tareas = libero["probe"]["tasks"]
    assert len({t["env_id"] for t in tareas}) == len(tabletop["environment"]["tasks"]) == 13
    assert len({t["instruction"] for t in tareas}) == 13
    for clave in ("seeds", "controls"):
        assert libero["probe"][clave] == tabletop["probe"][clave]
    for clave in ("image_size",):
        assert libero["environment"][clave] == tabletop["environment"][clave]
    assert list(libero["environment"]["cameras"]) == list(tabletop["environment"]["cameras"])
