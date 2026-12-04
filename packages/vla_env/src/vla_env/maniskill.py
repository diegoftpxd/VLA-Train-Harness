"""``ManiSkillEnvironment``: tareas de ManiSkill3 (``type: maniskill``).

Definido en ``docs/environment/Environment Design.md`` (sección "ManiSkill3").
Usa ``mani-skill`` (extra ``maniskill`` de ``vla_env``) con la simulación en CPU y
un solo ambiente por proceso (``num_envs=1``, decisión E4), envuelto en el
``CPUGymWrapper`` de ManiSkill, que entrega numpy sin la dimensión de batch y la
API de Gymnasium que espera ``GymEnvironment``.

Mapeo simulador → canónico:

- **Tareas:** una lista explícita en la config. Cada tarea es una
  ``instruction`` (lo que ve la política y lo que se pide en ``reset``) más el
  ambiente de ManiSkill que la implementa: ``env_id``, ``kwargs`` para
  ``gym.make`` y ``reset_options`` para ``env.reset``. Así una misma escena con
  distintas opciones da varias tareas (variantes para probar una hipótesis).
- **Escenarios propios:** ``scene_modules`` importa, antes de crear nada,
  archivos ``.py`` o módulos que registran ambientes con ``@register_env``. Ver
  ``scenarios/maniskill/`` y la sección "ManiSkill3" del diseño.
- **Cámaras:** ``cameras: {canónico: sensor de ManiSkill}``; se toma el ``rgb``
  (``uint8`` HWC) de ``sensor_data`` y pasa por ``to_canonical_image``. Sin
  rotación: ManiSkill ya entrega la imagen derecha.
- **Estado:** ``proprio`` es una lista de rutas dentro de la observación
  (``agent/qpos``, ``extra/tcp_pose``, …), concatenadas en ese orden en un
  vector ``float32``, o el nombre de un preset (``libero_eef``: el estado 8-D de
  LIBERO, posición del TCP + eje-ángulo + gripper). Debe coincidir con el estado
  del dataset de la política.
- **Acción:** la del ``control_mode`` elegido (por defecto ``pd_ee_delta_pose``,
  7-D en Panda: Δposición, Δrotación y gripper, normalizados por ManiSkill a
  ``[-1, 1]``). ``action_dim`` sale del espacio de acciones del ambiente.
- **Éxito:** ``info["success"]`` de ManiSkill (el ``evaluate()`` de la tarea).
  ManiSkill termina el episodio con éxito **o** con ``fail``; la base los
  distingue por ``success``.
- **Límite:** lo lleva el harness (``max_steps`` de la tarea, o el global, o el
  ``max_episode_steps`` con que se registró el ambiente). El ``TimeLimit`` de
  ManiSkill se desactiva para que no haya dos límites distintos.
- **Reset:** ``seed`` fija el RNG del episodio de ManiSkill (misma semilla → mismo
  estado inicial); ``seed=None`` sortea uno.

Un simulador se reusa entre tareas con el mismo ``env_id`` y ``kwargs`` (solo
cambian las ``reset_options``) y se recrea si cambian.

Las funciones de mapeo (``parse_tasks``, ``maniskill_images``,
``maniskill_proprio``, ``load_scene_modules``) no importan ManiSkill, así se
prueban en ``fast`` sin el simulador.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vla_common.environment import EnvSpec
from vla_common.types import Observation
from vla_env.gym import GymEnvironment, to_canonical_image

DEFAULT_PROPRIO = ["agent/qpos", "extra/tcp_pose"]
DEFAULT_CONTROL_MODE = "pd_ee_delta_pose"
FALLBACK_MAX_STEPS = 200
# Claves de gym.make que fija el adaptador: cambiarlas rompería el contrato.
RESERVED_MAKE_KEYS = frozenset({"num_envs", "obs_mode", "max_episode_steps", "control_mode"})
TASK_KEYS = frozenset({"instruction", "env_id", "kwargs", "reset_options", "max_steps"})
# El límite lo lleva el harness: el TimeLimit de ManiSkill queda fuera de alcance.
_NO_LIMIT = 2**31 - 1


# -- Mapeo puro (sin ManiSkill) ----------------------------------------------


@dataclass(frozen=True)
class ManiSkillTask:
    """Una tarea del harness: instrucción + ambiente de ManiSkill que la implementa."""

    instruction: str
    env_id: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    reset_options: dict[str, Any] = field(default_factory=dict)
    max_steps: int | None = None

    def sim_key(self) -> str:
        """Identifica el simulador: tareas con la misma clave lo comparten."""
        return json.dumps([self.env_id, self.kwargs], sort_keys=True, default=repr)


def parse_tasks(entries: Iterable[dict[str, Any]]) -> dict[str, ManiSkillTask]:
    """Lista de la config → ``{instruction: ManiSkillTask}``, validada."""
    tareas: dict[str, ManiSkillTask] = {}
    for i, entrada in enumerate(entries):
        if not isinstance(entrada, dict):
            raise ValueError(f"la tarea {i} debe ser un mapa, no {type(entrada).__name__}")
        desconocidas = sorted(set(entrada) - TASK_KEYS)
        if desconocidas:
            raise ValueError(
                f"la tarea {i} tiene claves desconocidas {desconocidas}. "
                f"Válidas: {sorted(TASK_KEYS)}"
            )
        for clave in ("instruction", "env_id"):
            if not isinstance(entrada.get(clave), str) or not entrada[clave]:
                raise ValueError(f"la tarea {i} necesita `{clave}` (texto no vacío)")
        instruccion = entrada["instruction"]
        if instruccion in tareas:
            raise ValueError(f"instrucción repetida en las tareas: {instruccion!r}")
        max_steps = entrada.get("max_steps")
        if max_steps is not None and (not isinstance(max_steps, int) or max_steps <= 0):
            raise ValueError(f"la tarea {i} tiene `max_steps` inválido: {max_steps!r}")
        tareas[instruccion] = ManiSkillTask(
            instruction=instruccion,
            env_id=entrada["env_id"],
            kwargs=dict(entrada.get("kwargs") or {}),
            reset_options=dict(entrada.get("reset_options") or {}),
            max_steps=max_steps,
        )
    if not tareas:
        raise ValueError("`tasks` no puede estar vacío")
    return tareas


def _leaf_paths(tree: Any, prefix: str = "") -> list[str]:
    if not isinstance(tree, dict):
        return [prefix]
    rutas: list[str] = []
    for clave, valor in tree.items():
        if clave in ("sensor_data", "sensor_param"):
            continue  # imágenes y parámetros de cámara: no son estado
        rutas += _leaf_paths(valor, f"{prefix}/{clave}" if prefix else str(clave))
    return rutas


def maniskill_proprio(raw: dict[str, Any], paths: list[str]) -> np.ndarray:
    """Concatena, en orden, los valores de ``paths`` (``"agent/qpos"``, …) en ``float32`` 1-D."""
    partes: list[np.ndarray] = []
    for ruta in paths:
        nodo: Any = raw
        for clave in ruta.split("/"):
            if not isinstance(nodo, dict) or clave not in nodo:
                raise ValueError(
                    f"la ruta de estado {ruta!r} no está en la observación. "
                    f"Disponibles: {_leaf_paths(raw)}"
                )
            nodo = nodo[clave]
        partes.append(np.asarray(nodo, dtype=np.float32).reshape(-1))
    return np.concatenate(partes).astype(np.float32)


def libero_eef_proprio(raw: dict[str, Any]) -> np.ndarray:
    """Estado 8-D con el layout de LIBERO: posición del TCP (3), su orientación en
    eje-ángulo (3) y las dos articulaciones del gripper (2).

    ManiSkill da ``extra/tcp_pose`` como ``[x, y, z, qw, qx, qy, qz]`` (cuaternión
    ``wxyz``, convención de SAPIEN); ``quat2axisangle`` espera ``xyzw``. El gripper son
    los dos últimos valores de ``agent/qpos`` (los dedos del Panda).
    """
    from vla_env.libero import quat2axisangle

    tcp = maniskill_proprio(raw, ["extra/tcp_pose"])
    qpos = maniskill_proprio(raw, ["agent/qpos"])
    if tcp.shape != (7,) or qpos.shape[0] < 2:
        raise ValueError(
            f"libero_eef necesita extra/tcp_pose 7-D y agent/qpos con el gripper al final; "
            f"recibió {tcp.shape} y {qpos.shape}"
        )
    cuaternion_xyzw = np.concatenate([tcp[4:7], tcp[3:4]])
    return np.concatenate([tcp[:3], quat2axisangle(cuaternion_xyzw), qpos[-2:]]).astype(np.float32)


# Estados con nombre: ``proprio: <preset>`` en la config.
PROPRIO_PRESETS: dict[str, Callable[[dict[str, Any]], np.ndarray]] = {
    "libero_eef": libero_eef_proprio,
}


def maniskill_images(raw: dict[str, Any], cameras: dict[str, str]) -> dict[str, np.ndarray]:
    """El ``rgb`` de cada sensor de ManiSkill, en formato canónico y con su nombre canónico."""
    sensores = raw.get("sensor_data", {})
    imagenes: dict[str, np.ndarray] = {}
    for canonico, sensor in cameras.items():
        if sensor not in sensores or "rgb" not in sensores[sensor]:
            raise ValueError(
                f"la cámara {sensor!r} no está en la observación (o no tiene `rgb`). "
                f"Disponibles: {sorted(sensores)}"
            )
        imagenes[canonico] = to_canonical_image(np.asarray(sensores[sensor]["rgb"]))
    return imagenes


def load_scene_modules(entries: Iterable[str]) -> list[str]:
    """Importa los escenarios propios (para que registren sus ambientes).

    Cada entrada es la ruta a un ``.py`` (relativa al directorio actual) o un
    módulo importable (``mi_paquete.escenas``). Un archivo se importa una sola vez
    por proceso aunque lo pidan varios ambientes. Un error dentro del escenario se
    informa como ``RuntimeError`` para no confundirlo con un extra faltante.
    Devuelve los nombres de los módulos cargados.
    """
    nombres: list[str] = []
    for entrada in entries:
        es_archivo = entrada.endswith(".py") or "/" in entrada
        try:
            if es_archivo:
                ruta = Path(entrada).expanduser().resolve()
                if not ruta.is_file():
                    raise FileNotFoundError(f"no existe el escenario {entrada!r} ({ruta})")
                huella = hashlib.sha1(str(ruta).encode()).hexdigest()[:10]
                nombre = f"vla_env_scene_{ruta.stem}_{huella}"
                if nombre not in sys.modules:
                    spec = importlib.util.spec_from_file_location(nombre, ruta)
                    if spec is None or spec.loader is None:
                        raise ImportError(f"no se puede importar {ruta}")
                    modulo = importlib.util.module_from_spec(spec)
                    sys.modules[nombre] = modulo
                    try:
                        spec.loader.exec_module(modulo)
                    except BaseException:
                        del sys.modules[nombre]
                        raise
            else:
                nombre = entrada
                importlib.import_module(nombre)
        except FileNotFoundError:
            raise
        except Exception as error:
            raise RuntimeError(f"falló al cargar el escenario {entrada!r}: {error}") from error
        nombres.append(nombre)
    return nombres


# -- Acceso a ManiSkill (import perezoso; los tests `fast` lo reemplazan) -----


@dataclass
class ManiSkillBackend:
    """Lo único que el adaptador usa de ManiSkill."""

    make: Callable[..., Any]  # (env_id, **kwargs) -> ambiente con API Gymnasium, sin batch
    registered: Callable[[], dict[str, int | None]]  # env_id -> max_episode_steps


def maniskill_backend() -> ManiSkillBackend:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  # pyright: ignore[reportMissingImports] - registra las tareas
    from mani_skill.utils.registration import (  # pyright: ignore[reportMissingImports]
        REGISTERED_ENVS,
    )
    from mani_skill.utils.wrappers.gymnasium import (  # pyright: ignore[reportMissingImports]
        CPUGymWrapper,
    )

    def make(env_id: str, **kwargs: Any) -> Any:
        return CPUGymWrapper(gym.make(env_id, **kwargs))

    def registered() -> dict[str, int | None]:
        return {uid: spec.max_episode_steps for uid, spec in REGISTERED_ENVS.items()}

    return ManiSkillBackend(make=make, registered=registered)


# -- Adaptador ---------------------------------------------------------------


class _ManiSkillSim:
    """Un ambiente de ManiSkill con la API que espera la base y las opciones de la tarea."""

    def __init__(self, env: Any) -> None:
        self._env = env
        self.reset_options: dict[str, Any] = {}

    @property
    def action_shape(self) -> tuple[int, ...]:
        return tuple(getattr(self._env.action_space, "shape", None) or ())

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        # Copia: el escenario puede modificar las opciones sin afectar al próximo reset.
        return self._env.reset(seed=seed, options=copy.deepcopy(self.reset_options))

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict]:
        raw, recompensa, terminated, truncated, info = self._env.step(action)
        return raw, float(np.asarray(recompensa)), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self._env.close()


class ManiSkillEnvironment(GymEnvironment):
    def __init__(
        self,
        tasks: list[dict[str, Any]],
        cameras: dict[str, str],
        proprio: list[str] | str | None = None,
        control_mode: str | None = DEFAULT_CONTROL_MODE,
        image_size: int | None = None,
        scene_modules: list[str] | None = None,
        make_kwargs: dict[str, Any] | None = None,
        max_steps: int | None = None,
    ) -> None:
        if not cameras:
            raise ValueError("`cameras` no puede estar vacío")
        self._tasks = parse_tasks(tasks)
        self._cameras = dict(cameras)
        if isinstance(proprio, str) and proprio not in PROPRIO_PRESETS:
            raise ValueError(
                f"preset de estado desconocido {proprio!r}. Disponibles: {sorted(PROPRIO_PRESETS)}"
            )
        self._proprio: list[str] | str = (
            proprio if isinstance(proprio, str) else list(proprio or DEFAULT_PROPRIO)
        )
        self._control_mode = control_mode
        self._image_size = image_size
        self._make_kwargs = dict(make_kwargs or {})
        self._max_steps_fijo = max_steps
        self._check_reserved(self._make_kwargs, "make_kwargs")
        for tarea in self._tasks.values():
            self._check_reserved(tarea.kwargs, f"kwargs de {tarea.instruction!r}")

        self._backend = maniskill_backend()
        load_scene_modules(scene_modules or [])
        registrados = self._backend.registered()
        faltan = sorted({t.env_id for t in self._tasks.values()} - set(registrados))
        if faltan:
            raise ValueError(
                f"ambientes de ManiSkill no registrados: {faltan}. ¿Falta el escenario en "
                "`scene_modules`? (lista completa: python -m mani_skill.utils.download_asset -l)"
            )
        self._registered_steps = registrados

        # El primer simulador se crea ahora: da el action_dim del spec y, si
        # faltan assets, la descarga ocurre al arrancar y no dentro de un reset
        # (que vencería el timeout de Core, como pasó con LIBERO).
        primera = next(iter(self._tasks.values()))
        sim = self._build_sim(primera)
        forma = sim.action_shape
        if len(forma) != 1:
            sim.close()
            raise ValueError(
                f"{primera.env_id}: se esperaba un espacio de acciones 1-D (Box), forma {forma}"
            )
        super().__init__(
            EnvSpec(action_dim=forma[0], cameras=list(cameras), tasks=list(self._tasks)),
            self._resolve_max_steps(primera),
        )
        self._sim = sim
        self._sim_key: str | None = primera.sim_key()

    @staticmethod
    def _check_reserved(kwargs: dict[str, Any], donde: str) -> None:
        reservadas = sorted(RESERVED_MAKE_KEYS & set(kwargs))
        if reservadas:
            raise ValueError(
                f"{donde}: {reservadas} los fija el adaptador (`control_mode` va en el "
                "bloque `environment`)"
            )

    def _resolve_max_steps(self, tarea: ManiSkillTask) -> int:
        return (
            tarea.max_steps
            or self._max_steps_fijo
            or self._registered_steps.get(tarea.env_id)
            or FALLBACK_MAX_STEPS
        )

    def _build_sim(self, tarea: ManiSkillTask) -> _ManiSkillSim:
        kwargs = copy.deepcopy(self._make_kwargs) | copy.deepcopy(tarea.kwargs)
        if self._image_size is not None:
            # Global para todos los sensores; lo que diga la config por cámara manda.
            tamano = {"width": self._image_size, "height": self._image_size}
            kwargs["sensor_configs"] = tamano | dict(kwargs.get("sensor_configs") or {})
        kwargs.setdefault("sim_backend", "physx_cpu")
        if self._control_mode is not None:
            kwargs["control_mode"] = self._control_mode
        env = self._backend.make(
            tarea.env_id, num_envs=1, obs_mode="rgb", max_episode_steps=_NO_LIMIT, **kwargs
        )
        return _ManiSkillSim(env)

    def _make(self, task: str) -> _ManiSkillSim:
        tarea = self._tasks[task]
        self.max_steps = self._resolve_max_steps(tarea)
        clave = tarea.sim_key()
        if self._sim is None or clave != self._sim_key:
            if self._sim is not None:
                self._sim.close()
                self._sim = None
            sim = self._build_sim(tarea)
            if sim.action_shape != (self.spec.action_dim,):
                sim.close()
                raise ValueError(
                    f"la tarea {task!r} ({tarea.env_id}) tiene acciones de forma "
                    f"{sim.action_shape}; el spec declara ({self.spec.action_dim},). "
                    "Todas las tareas de un proceso deben compartir el espacio de acciones."
                )
            self._sim_key = clave
        else:
            sim = self._sim
        sim.reset_options = tarea.reset_options
        return sim

    def _observation(self, raw: dict[str, Any], task: str) -> Observation:
        return Observation(
            images=maniskill_images(raw, self._cameras),
            proprio=(
                PROPRIO_PRESETS[self._proprio](raw)
                if isinstance(self._proprio, str)
                else maniskill_proprio(raw, self._proprio)
            ),
            instruction=task,
        )

    def _success(self, raw_info: dict[str, Any]) -> bool:
        return bool(np.asarray(raw_info.get("success", False)))

    def close(self) -> None:
        super().close()
        self._sim_key = None
