"""ManiSkill3 sin el simulador (``fast``): mapeo al tipo canónico, tareas y
variantes, escenarios propios, y el adaptador completo contra un ManiSkill falso
que imita lo que entrega el ``CPUGymWrapper`` (numpy, sin dimensión de batch).

Lo que necesita SAPIEN (ENV/SRVE contra ManiSkill real) va en
``test_env_from_config.py`` (``heavy``) y en ``slurm/maniskill_env_check.sbatch``.
Ver ``docs/environment/Test Environment.md`` (suite MS).
"""

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from vla_common.environment import Environment
from vla_common.testing.contracts import EnvironmentContract
from vla_common.types import Action
from vla_env import maniskill as ms
from vla_env.factory import build_environment

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[3]
ACTION_DIM = 7
GOAL = np.array([0.3, 0.0, 0.1], dtype=np.float32)


class FakeManiSkillEnv:
    """Imita un ambiente de ManiSkill detrás del ``CPUGymWrapper``.

    El TCP se mueve con ``action[:3] * 0.1``; éxito al llegar a ``GOAL``; ``fail``
    si baja de ``z < -0.5``. ``reset_options["start"]`` fija la posición inicial.
    """

    def __init__(self, env_id: str, action_dim: int, **kwargs: Any) -> None:
        self.env_id = env_id
        self.kwargs = kwargs
        self.action_space = SimpleNamespace(shape=(action_dim,))
        self.resets: list[tuple[int | None, dict]] = []
        self.closed = False
        self.tcp = np.zeros(3, dtype=np.float32)
        self.image = np.zeros((8, 8, 3), dtype=np.uint8)

    def _obs(self) -> dict[str, Any]:
        return {
            "agent": {"qpos": np.arange(9, dtype=np.float32), "qvel": np.zeros(9, np.float32)},
            "extra": {
                "tcp_pose": np.concatenate([self.tcp, [1, 0, 0, 0]]).astype(np.float32),
                "is_grasped": np.bool_(False),
            },
            "sensor_param": {"base_camera": {"intrinsic_cv": np.eye(3)}},
            "sensor_data": {"base_camera": {"rgb": self.image.copy()}},
        }

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        options = options or {}
        self.resets.append((seed, options))
        rng = np.random.default_rng(seed)
        self.tcp = np.asarray(
            options.get("start", rng.uniform(-0.2, 0.2, size=3)), dtype=np.float32
        )
        self.image = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
        options["mutado"] = True  # un escenario que toca las opciones no afecta al próximo reset
        return self._obs(), {"reconfigure": False}

    def step(self, action: np.ndarray) -> tuple[dict, Any, Any, Any, dict]:
        assert np.shape(action) == self.action_space.shape
        self.tcp = (self.tcp + np.asarray(action[:3]) * 0.1).astype(np.float32)
        exito = bool(np.linalg.norm(self.tcp - GOAL) < 0.05)
        fallo = bool(self.tcp[2] < -0.5)
        info = {"success": np.bool_(exito), "fail": np.bool_(fallo), "elapsed_steps": 1}
        return self._obs(), np.float32(0.5), np.bool_(exito or fallo), np.bool_(False), info

    def close(self) -> None:
        self.closed = True


class FakeBackend:
    REGISTERED = {"FakePick-v1": 50, "FakePush-v1": None, "Fake8D-v1": 30}

    def __init__(self) -> None:
        self.made: list[FakeManiSkillEnv] = []

    def make(self, env_id: str, **kwargs: Any) -> FakeManiSkillEnv:
        env = FakeManiSkillEnv(env_id, 8 if env_id == "Fake8D-v1" else ACTION_DIM, **kwargs)
        self.made.append(env)
        return env

    def backend(self) -> ms.ManiSkillBackend:
        return ms.ManiSkillBackend(make=self.make, registered=lambda: dict(self.REGISTERED))


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    falso = FakeBackend()
    monkeypatch.setattr(ms, "maniskill_backend", falso.backend)
    return falso


def _config(**cambios: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "tasks": [
            {"instruction": "reach the goal", "env_id": "FakePick-v1"},
            {
                "instruction": "reach the goal from the left",
                "env_id": "FakePick-v1",
                "reset_options": {"start": [0.0, -0.2, 0.1]},
            },
        ],
        "cameras": {"observation.images.base": "base_camera"},
    }
    config.update(cambios)
    return config


def _env(**cambios: Any) -> ms.ManiSkillEnvironment:
    return ms.ManiSkillEnvironment(**_config(**cambios))


# -- MS-01: el adaptador pasa la suite ENV -----------------------------------


class TestManiSkillEnvironmentFalso(EnvironmentContract):
    @pytest.fixture
    def environment(self, backend: FakeBackend) -> Environment:
        return _env()


# -- MS-02: tareas -----------------------------------------------------------


@pytest.mark.parametrize(
    "tareas, mensaje",
    [
        ([], "vacío"),
        ([{"instruction": "a", "env_id": "X", "seed": 3}], "claves desconocidas"),
        ([{"instruction": "a"}], "env_id"),
        ([{"env_id": "X"}], "instruction"),
        ([{"instruction": "a", "env_id": "X"}] * 2, "repetida"),
        ([{"instruction": "a", "env_id": "X", "max_steps": 0}], "max_steps"),
        (["PickCube-v1"], "mapa"),
    ],
)
def test_ms02_tareas_invalidas(tareas: list, mensaje: str) -> None:
    with pytest.raises(ValueError, match=mensaje):
        ms.parse_tasks(tareas)


def test_ms02_tareas_validas_y_clave_de_simulador() -> None:
    tareas = ms.parse_tasks(
        [
            {"instruction": "a", "env_id": "X", "kwargs": {"colors": [[1, 0, 0, 1]]}},
            {"instruction": "b", "env_id": "X", "kwargs": {"colors": [[1, 0, 0, 1]]}},
            {"instruction": "c", "env_id": "X", "reset_options": {"target": 1}, "max_steps": 9},
        ]
    )
    assert list(tareas) == ["a", "b", "c"]
    assert tareas["c"].reset_options == {"target": 1} and tareas["c"].max_steps == 9
    # Mismo env_id y kwargs → mismo simulador; las reset_options no cuentan.
    assert tareas["a"].sim_key() == tareas["b"].sim_key() != tareas["c"].sim_key()


# -- MS-03 / MS-04: mapeo de la observación -----------------------------------


def test_ms03_proprio_en_el_orden_pedido() -> None:
    raw = FakeManiSkillEnv("X", 7)._obs()
    proprio = ms.maniskill_proprio(raw, ["extra/tcp_pose", "agent/qpos", "extra/is_grasped"])
    assert proprio.dtype == np.float32 and proprio.shape == (7 + 9 + 1,)
    assert np.array_equal(proprio[7:16], np.arange(9))
    assert proprio[-1] == 0.0  # un bool pasa a float


def test_ms03_ruta_de_estado_inexistente_lista_las_disponibles() -> None:
    raw = FakeManiSkillEnv("X", 7)._obs()
    with pytest.raises(ValueError, match="agent/qvel") as error:
        ms.maniskill_proprio(raw, ["agent/joint_pos"])
    assert "sensor_data" not in str(error.value)  # las imágenes no son estado


def test_ms04_imagenes_canonicas_sin_rotar() -> None:
    imagen = np.zeros((4, 6, 3), dtype=np.uint8)
    imagen[0, 0] = [255, 0, 0]
    raw = {"sensor_data": {"base_camera": {"rgb": imagen}}}
    (base,) = ms.maniskill_images(raw, {"base": "base_camera"}).values()
    assert base.shape == (3, 4, 6) and base.dtype == np.float32
    assert base[0, 0, 0] == 1.0 and base[:, -1, -1].sum() == 0.0  # arriba a la izquierda


def test_ms04_camara_inexistente_lista_las_disponibles() -> None:
    raw = {"sensor_data": {"base_camera": {"rgb": np.zeros((4, 4, 3), np.uint8)}}}
    with pytest.raises(ValueError, match="base_camera"):
        ms.maniskill_images(raw, {"base": "hand_camera"})


# -- MS-13: preset de estado libero_eef -----------------------------------


def test_ms13_libero_eef_convierte_wxyz_y_toma_el_gripper() -> None:
    raw = FakeManiSkillEnv("X", 7)._obs()
    c = float(np.cos(np.pi / 4))
    # TCP en (0.1, 0.2, 0.3), girado 90° en z: wxyz = (cos45°, 0, 0, sin45°).
    raw["extra"]["tcp_pose"] = np.array([0.1, 0.2, 0.3, c, 0.0, 0.0, c], dtype=np.float32)
    proprio = ms.libero_eef_proprio(raw)
    assert proprio.dtype == np.float32 and proprio.shape == (8,)
    assert np.allclose(proprio[:3], [0.1, 0.2, 0.3])
    assert np.allclose(proprio[3:6], [0.0, 0.0, np.pi / 2], atol=1e-5)
    assert np.array_equal(proprio[6:], [7.0, 8.0])  # los dos últimos de agent/qpos


def test_ms13_preset_en_el_adaptador(backend: FakeBackend) -> None:
    obs = _env(proprio="libero_eef").reset("reach the goal", seed=0)
    assert obs.proprio.shape == (8,)
    with pytest.raises(ValueError, match="preset de estado desconocido"):
        _env(proprio="joint_pos")


# -- MS-05: lo que se pasa a gym.make ---------------------------------------


def test_ms05_argumentos_de_make(backend: FakeBackend) -> None:
    _env(image_size=64, make_kwargs={"sensor_configs": {"base_camera": {"fov": 1.0}}})
    (creado,) = backend.made
    assert creado.env_id == "FakePick-v1"
    assert creado.kwargs["num_envs"] == 1 and creado.kwargs["obs_mode"] == "rgb"
    assert creado.kwargs["control_mode"] == "pd_ee_delta_pose"
    assert creado.kwargs["sim_backend"] == "physx_cpu"
    assert creado.kwargs["max_episode_steps"] == ms._NO_LIMIT  # el límite es del harness
    assert creado.kwargs["sensor_configs"] == {
        "width": 64,
        "height": 64,
        "base_camera": {"fov": 1.0},
    }


def test_ms05_kwargs_de_la_tarea_pisan_los_comunes(backend: FakeBackend) -> None:
    tareas = [{"instruction": "a", "env_id": "FakePick-v1", "kwargs": {"robot_uids": "xarm"}}]
    _env(tasks=tareas, make_kwargs={"robot_uids": "panda", "sim_backend": "physx_cuda"})
    (creado,) = backend.made
    assert creado.kwargs["robot_uids"] == "xarm" and creado.kwargs["sim_backend"] == "physx_cuda"


@pytest.mark.parametrize("clave", ["num_envs", "obs_mode", "max_episode_steps", "control_mode"])
def test_ms05_claves_reservadas(backend: FakeBackend, clave: str) -> None:
    with pytest.raises(ValueError, match="los fija el adaptador"):
        _env(make_kwargs={clave: 1})
    tareas = [{"instruction": "a", "env_id": "FakePick-v1", "kwargs": {clave: 1}}]
    with pytest.raises(ValueError, match="los fija el adaptador"):
        _env(tasks=tareas)


# -- MS-06: variantes y reuso del simulador ---------------------------------


def test_ms06_variantes_comparten_simulador_con_sus_opciones(backend: FakeBackend) -> None:
    env = _env()
    obs = env.reset("reach the goal from the left", seed=1)
    assert np.allclose(obs.proprio[-7:-4], [0.0, -0.2, 0.1])  # reset_options aplicadas
    env.reset("reach the goal", seed=1)
    env.reset("reach the goal from the left", seed=1)  # el escenario mutó sus opciones antes
    (sim,) = backend.made  # un solo simulador para las dos variantes
    assert [r[1].get("start") for r in sim.resets] == [[0.0, -0.2, 0.1], None, [0.0, -0.2, 0.1]]
    assert "mutado" not in env._tasks["reach the goal from the left"].reset_options


def test_ms06_otra_escena_recrea_el_simulador(backend: FakeBackend) -> None:
    tareas = [
        {"instruction": "a", "env_id": "FakePick-v1"},
        {"instruction": "b", "env_id": "FakePick-v1", "kwargs": {"colors": [[0, 0, 1, 1]]}},
    ]
    env = _env(tasks=tareas)
    env.reset("a", seed=0)
    env.reset("b", seed=0)
    primero, segundo = backend.made
    assert primero.closed and not segundo.closed
    assert segundo.kwargs["colors"] == [[0, 0, 1, 1]]
    env.reset("b", seed=1)
    assert len(backend.made) == 2  # misma tarea: no se recrea
    env.close()
    assert segundo.closed


def test_ms06_semilla_determinista_por_variante(backend: FakeBackend) -> None:
    env = _env()
    a = env.reset("reach the goal", seed=7)
    env.reset("reach the goal from the left", seed=7)
    b = env.reset("reach the goal", seed=7)
    assert np.array_equal(a.proprio, b.proprio)
    assert np.array_equal(a.images["observation.images.base"], b.images["observation.images.base"])


# -- MS-07: límite de pasos --------------------------------------------------


@pytest.mark.parametrize(
    "tarea_max, global_max, env_id, esperado",
    [
        (5, 9, "FakePick-v1", 5),  # la tarea manda
        (None, 9, "FakePick-v1", 9),  # después el global
        (None, None, "FakePick-v1", 50),  # después el registrado en ManiSkill
        (None, None, "FakePush-v1", ms.FALLBACK_MAX_STEPS),  # registrado sin límite
    ],
)
def test_ms07_limite_de_pasos(
    backend: FakeBackend, tarea_max: int | None, global_max: int | None, env_id: str, esperado: int
) -> None:
    tareas = [{"instruction": "a", "env_id": env_id, "max_steps": tarea_max}]
    env = _env(tasks=tareas, max_steps=global_max)
    env.reset("a", seed=0)
    assert env.max_steps == esperado
    quieto = [Action(values=np.zeros(ACTION_DIM, np.float32))] * (esperado + 3)
    resultado = env.step(quieto)
    assert resultado.truncated and not resultado.terminated
    assert len(backend.made[-1].resets) == 1


# -- MS-08: validaciones al construir ---------------------------------------


def test_ms08_ambiente_no_registrado(backend: FakeBackend) -> None:
    with pytest.raises(ValueError, match="scene_modules"):
        _env(tasks=[{"instruction": "a", "env_id": "MiEscena-v1"}])


def test_ms08_tareas_con_otro_espacio_de_acciones(backend: FakeBackend) -> None:
    tareas = [
        {"instruction": "a", "env_id": "FakePick-v1"},
        {"instruction": "b", "env_id": "Fake8D-v1"},
    ]
    env = _env(tasks=tareas)
    assert env.spec.action_dim == ACTION_DIM
    with pytest.raises(ValueError, match="espacio de acciones"):
        env.reset("b", seed=0)
    assert backend.made[-1].closed


def test_ms08_sin_camaras(backend: FakeBackend) -> None:
    with pytest.raises(ValueError, match="cameras"):
        _env(cameras={})


# -- MS-09: escenarios propios -----------------------------------------------


@pytest.fixture
def sumidero(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    modulo = types.ModuleType("ms_test_sumidero")
    modulo.cargas = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ms_test_sumidero", modulo)
    return modulo


def test_ms09_escenario_por_ruta_se_importa_una_vez(
    tmp_path: Path, sumidero: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    escena = tmp_path / "mi_escena.py"
    escena.write_text("import ms_test_sumidero\nms_test_sumidero.cargas.append(__name__)\n")
    monkeypatch.chdir(tmp_path)  # las rutas relativas son desde donde se lanza vla-env
    (nombre,) = ms.load_scene_modules(["mi_escena.py"])
    assert ms.load_scene_modules([str(escena)]) == [nombre]
    assert sumidero.cargas == [nombre]  # type: ignore[attr-defined]
    monkeypatch.delitem(sys.modules, nombre)


def test_ms09_escenario_por_modulo() -> None:
    assert ms.load_scene_modules(["json"]) == ["json"]


def test_ms09_errores_del_escenario(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no existe"):
        ms.load_scene_modules([str(tmp_path / "falta.py")])
    roto = tmp_path / "roto.py"
    roto.write_text("import modulo_que_no_existe_xyz\n")
    # RuntimeError, no ImportError: la factory no debe confundirlo con un extra faltante.
    with pytest.raises(RuntimeError, match="roto.py"):
        ms.load_scene_modules([str(roto)])
    assert not any(n.startswith("vla_env_scene_roto_") for n in sys.modules)


def test_ms09_el_escenario_registra_antes_de_validar(
    tmp_path: Path,
    backend: FakeBackend,
    sumidero: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    escena = tmp_path / "registra.py"
    escena.write_text("import ms_test_sumidero\nms_test_sumidero.cargas.append('MiEscena-v1')\n")
    original = backend.backend

    def con_registro() -> ms.ManiSkillBackend:
        b = original()
        return ms.ManiSkillBackend(
            make=b.make,
            registered=lambda: {**b.registered(), **{n: 40 for n in sumidero.cargas}},  # type: ignore[attr-defined]
        )

    monkeypatch.setattr(ms, "maniskill_backend", con_registro)
    env = _env(tasks=[{"instruction": "a", "env_id": "MiEscena-v1"}], scene_modules=[str(escena)])
    assert env.max_steps == 40
    for nombre in [n for n in sys.modules if n.startswith("vla_env_scene_registra_")]:
        monkeypatch.delitem(sys.modules, nombre)


# -- MS-10: éxito y fallo ----------------------------------------------------


def test_ms10_exito_y_fallo_de_maniskill(backend: FakeBackend) -> None:
    env = _env()
    env.reset("reach the goal", seed=0)
    hacia = (GOAL - backend.made[0].tcp) / 0.1
    resultado = env.step([Action(values=np.concatenate([hacia, np.zeros(4)]).astype(np.float32))])
    assert resultado.info["success"] is True and resultado.terminated and not resultado.truncated

    env.reset("reach the goal", seed=0)
    abajo = np.array([0, 0, -20, 0, 0, 0, 0], dtype=np.float32)
    resultado = env.step([Action(values=abajo)] * 3)
    # `fail` de ManiSkill: termina, sin éxito, y corta el chunk en la primera acción.
    assert resultado.terminated and resultado.info["success"] is False
    assert len(backend.made[0].resets) == 2


# -- MS-11 / MS-12: factory y configs ----------------------------------------


def test_ms11_factory_sin_el_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    def sin_maniskill() -> ms.ManiSkillBackend:
        raise ModuleNotFoundError("No module named 'mani_skill'")

    monkeypatch.setattr(ms, "maniskill_backend", sin_maniskill)
    with pytest.raises(ImportError, match="uv sync --extra maniskill"):
        build_environment({"type": "maniskill", **_config()})


def test_ms11_factory_construye_maniskill(backend: FakeBackend) -> None:
    env = build_environment({"type": "maniskill", "smoke_action": [0] * 7, **_config()})
    assert isinstance(env, ms.ManiSkillEnvironment)


@pytest.mark.parametrize("nombre", ["maniskill.yaml", "maniskill_color_cube.yaml"])
def test_ms12_configs_de_ejemplo_validas(nombre: str) -> None:
    bloque = yaml.safe_load((REPO / "configs" / "env" / nombre).read_text())["environment"]
    assert bloque["type"] == "maniskill"
    parametros = set(inspect.signature(ms.ManiSkillEnvironment.__init__).parameters) - {"self"}
    opciones = set(bloque) - {"type", "smoke_action", "record"}
    assert opciones <= parametros, opciones - parametros
    tareas = ms.parse_tasks(bloque["tasks"])
    assert len(bloque["smoke_action"]) == ACTION_DIM
    for ruta in bloque.get("scene_modules", []):
        assert (REPO / ruta).is_file(), ruta
    if nombre == "maniskill_color_cube.yaml":
        rojo, azul, solo = tareas.values()
        assert rojo.sim_key() == azul.sim_key() != solo.sim_key()  # rojo/azul reusan escena
