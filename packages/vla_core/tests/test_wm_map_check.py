"""Suite WMAP-T: ``scripts/check_wm_vs_env.py`` mide bien, sobre datos con resultado
conocido (``fast``).

Ver ``docs/world-model/Test World Model.md`` (WMAP) y la fase 7 del plan. Así un bug
del script no se confunde con un modelo malo. Tres niveles:

- las métricas y los criterios, sobre arrays y registros sintéticos;
- la orquestación por un ``Core`` en proceso, con un ambiente de juguete que
  imita a LIBERO (7-D, dos cámaras, éxito al llegar a la derecha) y world models
  de juguete con un defecto conocido cada uno: el perfecto pasa todo y cada
  defecto rompe justo su criterio;
- el script entero por la red, con ``configs/core/wm_libero.yaml`` y sus procesos
  reemplazados por servidores en memoria.

El chequeo real (Wan contra LIBERO) corre en el cluster:
``slurm/wm_libero_fidelity.sbatch``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from vla_common.environment import Environment, EnvSpec
from vla_common.types import ActionChunk, Observation, StepResult
from vla_common.world_model import LatentState, WorldModel, WorldModelSpec, check_action_sequences
from vla_core.builder import build_core
from vla_core.environments import EnvironmentRegistry
from vla_core.testing.fakes import make_fake_core, serve_environment
from vla_wm.server import WorldModelServer

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[3]
CAM = "observation.images.base_0_rgb"
WRIST = "observation.images.left_wrist_0_rgb"
DERECHA = "move the block to the right"
IZQUIERDA = "move the block to the left"
LADO = 16
MAX_STEPS = 40
CHUNK = 5
GANANCIA = 0.1  # posición por unidad de acción


def _script():
    ruta = REPO / "scripts" / "check_wm_vs_env.py"
    spec = importlib.util.spec_from_file_location("check_wm_vs_env", ruta)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo  # dataclasses lo busca ahí al definir las clases
    spec.loader.exec_module(modulo)
    return modulo


WMAP = _script()


# --- Mundo de juguete ------------------------------------------------------------


def _render(pos: np.ndarray) -> np.ndarray:
    """Escena asimétrica (gradiente vertical + mancha en ``pos``), CHW en [0, 1]."""
    filas = np.linspace(0.0, 0.5, LADO, dtype=np.float32)[:, None]
    imagen = np.repeat(filas, LADO, axis=1)
    yy, xx = np.mgrid[0:LADO, 0:LADO]
    cx, cy = LADO / 2 + 4 * pos[0], LADO / 2 + 4 * pos[1]
    imagen = imagen + 0.5 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 4.0)
    return np.clip(np.repeat(imagen[None], 3, axis=0), 0, 1).astype(np.float32)


def _observacion(pos: np.ndarray, tarea: str, imagen: np.ndarray | None = None) -> Observation:
    proprio = np.zeros(8, dtype=np.float32)
    proprio[:2] = pos
    return Observation(
        images={
            CAM: _render(pos) if imagen is None else imagen,
            WRIST: np.full((3, LADO, LADO), 0.5, np.float32),
        },
        proprio=proprio,
        instruction=tarea,
    )


def _avanzar(pos: np.ndarray, chunk: ActionChunk, pasos: int) -> tuple[np.ndarray, int, bool]:
    """Dinámica común: la acción mueve la posición; éxito al pasar x > 1."""
    pos = pos.copy()
    for accion in chunk:
        pos = pos + GANANCIA * np.asarray(accion.values[:2], dtype=np.float32)
        pasos += 1
        if pos[0] > 1.0:
            return pos, pasos, True
        if pasos >= MAX_STEPS:
            break
    return pos, pasos, False


class ToyLibero(Environment):
    """Imita la forma de LIBERO: acción 7-D, dos cámaras, éxito por ``info``."""

    def __init__(self) -> None:
        self._spec = EnvSpec(action_dim=7, cameras=[CAM, WRIST], tasks=[DERECHA, IZQUIERDA])
        self._pos = np.zeros(2, np.float32)
        self._pasos = 0
        self._tarea = DERECHA

    @property
    def spec(self) -> EnvSpec:
        return self._spec

    def reset(self, task: str | None, seed: int | None) -> Observation:
        rng = np.random.default_rng(seed)
        self._pos = rng.uniform(-0.2, 0.2, 2).astype(np.float32)
        self._pasos = 0
        self._tarea = task or DERECHA
        return _observacion(self._pos, self._tarea)

    def step(self, actions: ActionChunk) -> StepResult:
        self._pos, self._pasos, exito = _avanzar(self._pos, actions, self._pasos)
        return StepResult(
            observation=_observacion(self._pos, self._tarea),
            reward=None,
            terminated=exito,
            truncated=not exito and self._pasos >= MAX_STEPS,
            info={"success": exito},
        )

    def close(self) -> None:
        pass

    def emergency_stop(self) -> None:
        pass


class ToyWM(WorldModel):
    """WM de juguete con un defecto elegido (``modo``):

    - ``perfect``: la misma dinámica que el ambiente;
    - ``frozen``: no se mueve nunca (pierde contra "no moverse" y no detecta éxito);
    - ``rotated``: imagina bien pero devuelve la imagen rotada 180°;
    - ``blind``: ignora las acciones; solo cambia el ruido de cada semilla;
    - ``eager``: el detector da éxito en el primer chunk, haga lo que haga.
    """

    def __init__(self, modo: str = "perfect") -> None:
        self.modo = modo
        self._spec = WorldModelSpec(
            action_dim=7, cameras=[CAM, WRIST], max_steps=MAX_STEPS, native_chunk=1, image_size=LADO
        )
        self._llamadas = 0

    @property
    def spec(self) -> WorldModelSpec:
        return self._spec

    def encode(self, observation: Observation) -> LatentState:
        return LatentState(
            values=np.asarray(observation.proprio[:2], np.float32).copy(),
            info={"type": "toy", "instruction": observation.instruction},
        )

    def rollout(
        self, latent: LatentState, action_sequences: list[list[ActionChunk]]
    ) -> list[list[StepResult]]:
        check_action_sequences(action_sequences, 7)
        rng = np.random.default_rng(self._llamadas)  # una semilla por llamada
        self._llamadas += 1
        tarea = str(latent.info["instruction"])
        salida = []
        for secuencia in action_sequences:
            pos, pasos, pasos_seq = latent.values.copy(), 0, []
            for chunk in secuencia:
                if self.modo in ("frozen", "blind"):
                    pasos = min(pasos + len(chunk), MAX_STEPS)
                    exito = False
                else:
                    pos, pasos, exito = _avanzar(pos, chunk, pasos)
                imagen = _render(pos)
                if self.modo == "rotated":
                    imagen = np.ascontiguousarray(imagen[:, ::-1, ::-1])
                if self.modo == "blind":
                    ruido = rng.normal(0, 0.05, imagen.shape).astype(np.float32)
                    imagen = np.clip(imagen + ruido, 0, 1)
                exito = exito or self.modo == "eager"
                truncado = not exito and pasos >= MAX_STEPS
                pasos_seq.append(
                    StepResult(
                        observation=_observacion(pos, tarea, imagen),
                        reward=None,
                        terminated=exito,
                        truncated=truncado,
                        info={"success": exito, "wm_steps": pasos},
                    )
                )
                if exito or truncado:
                    break
            salida.append(pasos_seq)
        return salida


def _dataset(directorio: Path) -> Path:
    """Dataset ``local`` con 2 demos por tarea, cada una partida en 2 ventanas de 10."""
    n = 0
    for tarea, dx in ((DERECHA, 1.0), (IZQUIERDA, -1.0)):
        for demo in range(2):
            acciones = np.zeros((20, 7), np.float32)
            acciones[:, 0] = dx
            acciones[:, 1] = 0.3 * (demo - 0.5)
            acciones[:, 6] = -1.0
            for ventana in range(2):
                carpeta = directorio / f"{n:05d}"
                carpeta.mkdir(parents=True)
                (carpeta / "meta.json").write_text(
                    json.dumps({"instruction": tarea, "source_episode": f"{tarea}-{demo}"})
                )
                np.savez(carpeta / "data.npz", actions=acciones[ventana * 10 : ventana * 10 + 10])
                n += 1
    return directorio


def _check(modo: str, tmp_path: Path, checks: list[str], **opciones: Any):
    registro = EnvironmentRegistry()
    ambiente = ToyLibero()
    registro.register("toy-0", ambiente)
    wm = ToyWM(modo)
    core = make_fake_core(environments=registro, world_model=wm)
    demos = WMAP.load_demos(_dataset(tmp_path / "datos"), ambiente.spec.tasks)
    valores = {
        "chunk": CHUNK,
        "episodes": 4,
        "effect_episodes": 4,
        "effect_chunks": 2,
        "neutral_episodes": 4,
        "perf_sequences": 3,
        "perf_chunks": 2,
    }
    valores.update(opciones)
    return WMAP.check(core, "toy-0", ambiente.spec, wm.spec, demos, checks, **valores)


def _por_id(reporte) -> dict[str, Any]:
    return {r.id: r for r in reporte.results}


# --- Métricas ----------------------------------------------------------------------


def test_wmapt_psnr() -> None:
    a = np.zeros((3, 4, 4), np.float32)
    assert WMAP.psnr(a, a) == math.inf
    assert WMAP.psnr(a, a + 0.1) == pytest.approx(20.0, abs=1e-4)  # mse 0,01


def test_wmapt_correlacion_y_rotacion() -> None:
    imagen = _render(np.array([0.5, -0.3], np.float32))
    assert WMAP.correlation(imagen, imagen) == pytest.approx(1.0)
    assert np.array_equal(WMAP.rotate_180(WMAP.rotate_180(imagen)), imagen)
    rotada = WMAP.rotate_180(imagen)
    assert WMAP.correlation(rotada, imagen) < WMAP.correlation(imagen, imagen)
    assert WMAP.correlation(imagen, np.full_like(imagen, 0.3)) == 0.0  # constante: sin varianza


def test_wmapt_demos_se_rearman_por_episodio_fuente(tmp_path: Path) -> None:
    demos = WMAP.load_demos(_dataset(tmp_path))
    assert [d.instruction for d in demos] == [DERECHA, DERECHA, IZQUIERDA, IZQUIERDA]
    assert all(d.actions.shape == (20, 7) for d in demos)
    assert len(WMAP.load_demos(tmp_path, [IZQUIERDA])) == 2
    elegidas = WMAP.pick_demos(demos, 3)  # tareas repartidas: una por tarea por ronda
    assert [d.instruction for d in elegidas] == [IZQUIERDA, DERECHA, IZQUIERDA]
    chunks = WMAP.to_chunks(demos[0].actions[:12], 5)
    assert [len(c) for c in chunks] == [5, 5, 2]


# --- Criterios sobre registros sintéticos -------------------------------------------


def _registro(**campos: Any):
    base = {
        "instruction": DERECHA,
        "source": "s",
        "seed": 0,
        "env_chunks": 3,
        "wm_chunks": 3,
        "psnr_wm": [30.0, 25.0, 20.0],
        "psnr_base": [20.0, 20.0, 22.0],
        "corr_plain": 0.9,
        "corr_rotated": 0.1,
        "env_success": True,
        "wm_success": True,
    }
    return WMAP.EpisodeRecord(**{**base, **campos})


def test_wmapt_criterios() -> None:
    bien = [_registro() for _ in range(10)]
    assert WMAP.wmap02(bien).ok
    assert not WMAP.wmap02(bien[:8] + [_registro(corr_plain=0.0)] * 2).ok  # 80 % < 90 %
    # WMAP-03: 2 de 3 pasos por episodio superan a la línea base → 67 % < 80 %.
    assert not WMAP.wmap03(bien).ok
    assert WMAP.wmap03(bien, chunks=2).ok
    assert WMAP.wmap04([0.2, 0.2], [0.1, 0.1]).ok  # razón 2
    assert not WMAP.wmap04([0.1], [0.1]).ok
    assert WMAP.wmap04([0.1], [0.0]).ok  # WM determinista: las semillas no cambian nada
    assert not WMAP.wmap04([0.0], [0.0]).ok  # ni las acciones
    assert WMAP.wmap05(bien).ok
    sin_exitos = WMAP.wmap05([_registro(env_success=False)])
    assert not sin_exitos.ok and "no se puede medir" in sin_exitos.detalle
    assert WMAP.wmap06([False] * 10).ok
    assert WMAP.wmap06([True] + [False] * 9).ok  # 10 %
    assert not WMAP.wmap06([True, True] + [False] * 8).ok
    deriva = WMAP.wmap07(bien)
    assert deriva.ok and deriva.valores["horizon_chunks"] == 2  # en el chunk 2 gana la base


# --- Orquestación por Core, con WM de juguete ----------------------------------------


def test_wmapt_wm_perfecto_pasa_todo(tmp_path: Path) -> None:
    reporte = _check("perfect", tmp_path, ["replay", "effect", "neutral", "perf"])
    assert reporte.ok, reporte.text()
    ids = _por_id(reporte)
    assert set(ids) == {f"WMAP-0{i}" for i in range(1, 8)} | {"PERF-02"}
    assert ids["WMAP-05"].valores["env_successes"] == 2  # las demos "a la derecha"
    assert ids["PERF-02"].valores["imagined_actions"] > 0
    assert len(reporte.episodes) == 4


@pytest.mark.parametrize(
    ("modo", "checks", "falla"),
    [
        ("frozen", ["replay"], {"WMAP-03", "WMAP-05"}),
        ("rotated", ["replay"], {"WMAP-02", "WMAP-03"}),
        ("blind", ["effect"], {"WMAP-04"}),
        ("eager", ["neutral"], {"WMAP-06"}),
    ],
)
def test_wmapt_cada_defecto_rompe_su_criterio(
    modo: str, checks: list[str], falla: set[str], tmp_path: Path
) -> None:
    reporte = _check(modo, tmp_path, checks)
    fallidos = {r.id for r in reporte.results if not r.ok}
    assert fallidos == falla, reporte.text()


def test_wmapt_perf02_falla_si_supera_el_timeout(tmp_path: Path) -> None:
    reporte = _check("perfect", tmp_path, ["perf"], timeout_s=0.0)
    assert not _por_id(reporte)["PERF-02"].ok


def test_wmapt_wmap01_detecta_otro_tamano() -> None:
    wm = ToyWM().spec
    env = ToyLibero().spec
    assert WMAP.wmap01(wm, env, (3, LADO, LADO), CAM).ok
    assert not WMAP.wmap01(wm, env, (3, 2 * LADO, 2 * LADO), CAM).ok
    assert not WMAP.wmap01(wm, env, (3, LADO, LADO), "otra").ok


def test_wmapt_grupo_desconocido(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="grupos desconocidos"):
        _check("perfect", tmp_path, ["fidelidad"])


# --- El script entero, por la red, con la config de ejemplo -------------------------


def test_wmapt_script_por_la_red_con_wm_libero_yaml(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO / "configs/core/wm_libero.yaml").read_text(encoding="utf-8"))
    assert config["timeouts"]["retries"] == 0  # reintentar un simulate repite minutos de GPU
    with ExitStack() as pila:
        ambiente = serve_environment(ToyLibero())
        env_address = ambiente.start()
        pila.callback(ambiente.stop)
        wm = pila.enter_context(WorldModelServer(ToyWM()))
        (entrada,) = config["environments"]
        entrada["address"] = env_address
        config["world_model"]["address"] = wm.address
        config["server"] = {"address": "tcp://127.0.0.1:0"}
        core = build_core(config)
        core.start()
        pila.callback(core.shutdown)
        salida = tmp_path / "wmap.json"
        codigo = WMAP.main(
            [
                "--core-address",
                core.address,
                "--env-address",
                env_address,
                "--wm-address",
                wm.address,
                "--env-id",
                entrada["id"],
                "--dataset",
                str(_dataset(tmp_path / "datos")),
                "--checks",
                "replay,effect,neutral",
                "--episodes",
                "4",
                "--effect-episodes",
                "2",
                "--neutral-episodes",
                "2",
                "--chunk",
                str(CHUNK),
                "--timeout-s",
                "30",
                "--out",
                str(salida),
            ]
        )
    datos = json.loads(salida.read_text(encoding="utf-8"))
    assert codigo == 0, datos["results"]
    assert datos["ok"] and len(datos["episodes"]) == 4
    assert {r["id"] for r in datos["results"]} == {f"WMAP-0{i}" for i in range(1, 8)}
