"""Suite WMAP (y PERF-02): ¿lo que imagina el world model se parece a LIBERO?

    UV_PROJECT_ENVIRONMENT=.venv-core uv run --no-sync python scripts/check_wm_vs_env.py \\
        --core-address ipc://.../core.ipc --env-address ipc://.../env.ipc \\
        --wm-address ipc://.../wm.ipc --env-id libero-0 --dataset data/pi0_libero \\
        --checks replay,effect,neutral --out out/wmap.json

Definida en ``docs/world-model/Test World Model.md`` (WMAP-01…07, PERF-02); la
lanza ``slurm/wm_libero_fidelity.sbatch`` con un ``vla-env`` LIBERO de una suite,
un ``vla-wm`` Wan de la misma suite y un Core conectado a los dos. Es el análogo
de MAP: un modelo que no se parece al simulador no rompe ningún test de
contrato, pero deja al Learner entrenando sobre fantasía.

Todo pasa **por Core**, como lo usará el Learner: ``reset`` y ``step`` en el
ambiente, ``simulate`` en el world model desde la observación del ``reset``. Los
``spec`` (WMAP-01 y la lista de tareas de la suite) se piden directo a los
procesos, porque Core no los expone.

Grupos (``--checks``), para repartir el trabajo en jobs de una hora:

- ``replay``: reproduce K demos (WMAP-01, 02, 03, 05 y 07). Cada demo se rearma
  desde el dataset ``local`` (ventanas consecutivas del mismo ``source_episode``)
  y sus acciones se mandan en chunks de ``--chunk`` al ambiente y al WM.
- ``effect``: WMAP-04, acciones propias contra las de otra demo y contra otra
  semilla (dos ``simulate`` dan dos semillas: ``VideoWorldModel`` re-siembra en
  cada ``rollout``).
- ``neutral``: WMAP-06, la acción neutra durante ``max_steps``.
- ``perf``: PERF-02, un ``simulate`` de referencia cronometrado.

La semilla del ``reset`` elige un estado inicial del benchmark, no el de la demo:
el ambiente y el WM parten del mismo cuadro y reciben las mismas acciones, que
es lo que se compara, pero la demo no tiene por qué resolver la tarea. Por eso
WMAP-05 se mide solo sobre los episodios que el ambiente marca con éxito.

Las métricas y los criterios son numpy puro (los prueba WMAP-T en
``vla_core/tests/test_wm_map_check.py``). Termina con código 1 si algo falla.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vla_common import CoreInterface
from vla_common.environment import EnvSpec
from vla_common.types import Action, ActionChunk, Observation, StepResult
from vla_common.world_model import WorldModelSpec

THIRD_PERSON = "observation.images.base_0_rgb"
NOOP = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)  # no-op de LIBERO (gripper abierto)
CHUNK = 50
GRUPOS = ("replay", "effect", "neutral", "perf")

# Criterios de Test World Model.md (provisorios hasta la primera corrida de la fase 7).
WMAP02_MIN = 0.90  # episodios con mayor correlación sin rotar
WMAP03_CHUNKS = 3  # chunks iniciales comparados contra la línea base
WMAP03_MIN = 0.80  # pasos en que el WM supera a "no moverse"
WMAP04_RATIO = 2.0  # diferencia entre acciones ≥ 2 × diferencia entre semillas
WMAP05_MIN = 0.80  # acuerdo del detector en los episodios exitosos del ambiente
WMAP06_MAX = 0.10  # episodios neutros con éxito falso
PERF02_FACTOR = 2.0  # timeouts.world_model_s ≥ 2 × lo medido
CLIENT_MARGIN_S = 120.0  # el cliente espera más que Core


# --- Datos ---------------------------------------------------------------------


@dataclass
class Demo:
    instruction: str
    source: str
    actions: np.ndarray  # [T, action_dim]


def load_demos(directory: Path, tasks: Sequence[str] | None = None) -> list[Demo]:
    """Rearma las demos del dataset ``local``: une las ventanas consecutivas de un
    mismo ``source_episode`` (``prepare_lerobot_local.py`` descarta la cola de
    menos de una ventana). ``tasks`` filtra por instrucción."""
    permitidas = None if tasks is None else set(tasks)
    demos: list[Demo] = []
    for episodio in sorted(p for p in directory.iterdir() if (p / "data.npz").exists()):
        meta = json.loads((episodio / "meta.json").read_text(encoding="utf-8"))
        instruccion = str(meta["instruction"])
        if permitidas is not None and instruccion not in permitidas:
            continue
        fuente = str(meta.get("source_episode", episodio.name))
        with np.load(episodio / "data.npz") as datos:
            acciones = np.asarray(datos["actions"], dtype=np.float32)
        anterior = demos[-1] if demos else None
        if anterior is not None and anterior.source == fuente:
            anterior.actions = np.concatenate([anterior.actions, acciones])
        else:
            demos.append(Demo(instruccion, fuente, acciones))
    return demos


def pick_demos(demos: Sequence[Demo], k: int) -> list[Demo]:
    """Hasta ``k`` demos con las tareas repartidas: una de cada tarea por ronda."""
    por_tarea: dict[str, list[Demo]] = {}
    for demo in demos:
        por_tarea.setdefault(demo.instruction, []).append(demo)
    elegidas: list[Demo] = []
    ronda = 0
    while len(elegidas) < k and any(ronda < len(v) for v in por_tarea.values()):
        for tarea in sorted(por_tarea):
            if ronda < len(por_tarea[tarea]) and len(elegidas) < k:
                elegidas.append(por_tarea[tarea][ronda])
        ronda += 1
    return elegidas


def to_chunks(actions: np.ndarray, chunk: int) -> list[ActionChunk]:
    """Acciones ``[T, D]`` → chunks de ``chunk`` (el último puede ser más corto)."""
    acciones = np.asarray(actions, dtype=np.float32)
    return [
        [Action(values=fila.copy()) for fila in acciones[i : i + chunk]]
        for i in range(0, len(acciones), chunk)
    ]


# --- Métricas (numpy puro) -----------------------------------------------------


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR en dB entre imágenes en ``[0, 1]``; ``inf`` si son idénticas."""
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return math.inf if mse == 0 else 10.0 * math.log10(1.0 / mse)


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / den if den > 0 else 0.0


def rotate_180(image: np.ndarray) -> np.ndarray:
    """Imagen canónica CHW rotada 180° (se invierten H y W)."""
    return np.asarray(image)[:, ::-1, ::-1]


def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def _imagen(paso: StepResult | Observation, camara: str) -> np.ndarray:
    obs = paso.observation if isinstance(paso, StepResult) else paso
    return np.asarray(obs.images[camara], dtype=np.float32)


def _exito(pasos: Sequence[StepResult]) -> bool:
    return any(bool(p.info.get("success", False)) for p in pasos)


# --- Registros por episodio ----------------------------------------------------


@dataclass
class EpisodeRecord:
    """Lo que deja una demo reproducida en el ambiente y en el WM."""

    instruction: str
    source: str
    seed: int
    env_chunks: int
    wm_chunks: int
    psnr_wm: list[float]  # por chunk comparado: WM contra ambiente
    psnr_base: list[float]  # línea base: el cuadro inicial contra el ambiente
    corr_plain: float  # WMAP-02: primer cuadro predicho contra el del ambiente
    corr_rotated: float  # ídem, con el predicho rotado 180°
    env_success: bool
    wm_success: bool


def compare_episode(
    start: Observation,
    env_steps: Sequence[StepResult],
    wm_steps: Sequence[StepResult],
    camera: str = THIRD_PERSON,
    *,
    instruction: str = "",
    source: str = "",
    seed: int = 0,
) -> EpisodeRecord:
    """Compara chunk a chunk mientras los dos sigan (cada uno corta al terminar)."""
    inicial = _imagen(start, camera)
    n = min(len(env_steps), len(wm_steps))
    psnr_wm, psnr_base = [], []
    for k in range(n):
        real = _imagen(env_steps[k], camera)
        psnr_wm.append(psnr(_imagen(wm_steps[k], camera), real))
        psnr_base.append(psnr(inicial, real))
    plain = rotated = math.nan
    if n:
        real, imaginado = _imagen(env_steps[0], camera), _imagen(wm_steps[0], camera)
        plain = correlation(imaginado, real)
        rotated = correlation(rotate_180(imaginado), real)
    return EpisodeRecord(
        instruction=instruction,
        source=source,
        seed=seed,
        env_chunks=len(env_steps),
        wm_chunks=len(wm_steps),
        psnr_wm=psnr_wm,
        psnr_base=psnr_base,
        corr_plain=plain,
        corr_rotated=rotated,
        env_success=_exito(env_steps),
        wm_success=_exito(wm_steps),
    )


def effect_diffs(
    own: Sequence[StepResult],
    other: Sequence[StepResult],
    own_reseeded: Sequence[StepResult],
    camera: str = THIRD_PERSON,
) -> tuple[list[float], list[float]]:
    """WMAP-04 por chunk: (acciones propias vs ajenas, semilla A vs semilla B)."""
    n = min(len(own), len(other), len(own_reseeded))
    acciones = [mean_abs_diff(_imagen(own[k], camera), _imagen(other[k], camera)) for k in range(n)]
    semillas = [
        mean_abs_diff(_imagen(own[k], camera), _imagen(own_reseeded[k], camera)) for k in range(n)
    ]
    return acciones, semillas


# --- Criterios -----------------------------------------------------------------


@dataclass
class Resultado:
    id: str
    ok: bool
    detalle: str
    valores: dict[str, Any] = field(default_factory=dict)


def wmap01(
    wm_spec: WorldModelSpec, env_spec: EnvSpec, env_image_shape: tuple[int, ...], camera: str
) -> Resultado:
    problemas = []
    if wm_spec.action_dim != env_spec.action_dim:
        problemas.append(f"action_dim WM {wm_spec.action_dim} ≠ ambiente {env_spec.action_dim}")
    if camera not in wm_spec.cameras:
        problemas.append(f"el WM no devuelve {camera!r} ({wm_spec.cameras})")
    if camera not in env_spec.cameras:
        problemas.append(f"el ambiente no tiene {camera!r} ({env_spec.cameras})")
    lado = tuple(env_image_shape[-2:])
    if lado != (wm_spec.image_size, wm_spec.image_size):
        problemas.append(f"image_size WM {wm_spec.image_size} ≠ imagen del ambiente {lado}")
    return Resultado(
        "WMAP-01",
        not problemas,
        "; ".join(problemas) or f"action_dim {wm_spec.action_dim}, {camera}, lado {lado[0]}",
    )


def _fraccion(aciertos: int, total: int) -> float:
    return aciertos / total if total else math.nan


def wmap02(records: Sequence[EpisodeRecord]) -> Resultado:
    validos = [r for r in records if not math.isnan(r.corr_plain)]
    derechos = sum(r.corr_plain > r.corr_rotated for r in validos)
    fraccion = _fraccion(derechos, len(validos))
    return Resultado(
        "WMAP-02",
        bool(validos) and fraccion >= WMAP02_MIN,
        f"sin rotar gana en {derechos}/{len(validos)} episodios (mín. {WMAP02_MIN:.0%})",
        {"fraction": fraccion},
    )


def wmap03(records: Sequence[EpisodeRecord], chunks: int = WMAP03_CHUNKS) -> Resultado:
    pares = [
        (wm, base)
        for r in records
        for wm, base in zip(r.psnr_wm[:chunks], r.psnr_base[:chunks], strict=True)
    ]
    mejores = sum(wm > base for wm, base in pares)
    fraccion = _fraccion(mejores, len(pares))
    return Resultado(
        "WMAP-03",
        bool(pares) and fraccion >= WMAP03_MIN,
        f"el WM supera a 'no moverse' en {mejores}/{len(pares)} pasos de los {chunks} primeros "
        f"chunks (mín. {WMAP03_MIN:.0%})",
        {"fraction": fraccion},
    )


def wmap04(action_diffs: Sequence[float], seed_diffs: Sequence[float]) -> Resultado:
    if not action_diffs:
        return Resultado("WMAP-04", False, "sin chunks comparados")
    acciones, semillas = float(np.mean(action_diffs)), float(np.mean(seed_diffs))
    razon = math.inf if semillas == 0 else acciones / semillas
    return Resultado(
        "WMAP-04",
        acciones > 0 and razon >= WMAP04_RATIO,
        f"entre acciones {acciones:.4f}, entre semillas {semillas:.4f}: razón {razon:.2f} "
        f"(mín. {WMAP04_RATIO:g})",
        {"action_diff": acciones, "seed_diff": semillas, "ratio": razon},
    )


def wmap05(records: Sequence[EpisodeRecord]) -> Resultado:
    exitosos = [r for r in records if r.env_success]
    acuerdo = sum(r.wm_success for r in exitosos)
    falsos = sum(r.wm_success and not r.env_success for r in records)
    fraccion = _fraccion(acuerdo, len(exitosos))
    if not exitosos:
        return Resultado(
            "WMAP-05",
            False,
            f"ningún episodio reproducido tuvo éxito en el ambiente: no se puede medir "
            f"({falsos}/{len(records)} con éxito solo en el WM)",
            {"env_successes": 0},
        )
    return Resultado(
        "WMAP-05",
        fraccion >= WMAP05_MIN,
        f"el detector acompaña al ambiente en {acuerdo}/{len(exitosos)} episodios exitosos "
        f"(mín. {WMAP05_MIN:.0%}); éxito solo en el WM: {falsos}/{len(records)}",
        {"fraction": fraccion, "env_successes": len(exitosos), "wm_only": falsos},
    )


def wmap06(neutral_successes: Sequence[bool]) -> Resultado:
    if not neutral_successes:
        return Resultado("WMAP-06", False, "sin episodios neutros")
    falsos = sum(neutral_successes)
    fraccion = falsos / len(neutral_successes)
    return Resultado(
        "WMAP-06",
        fraccion <= WMAP06_MAX,
        f"éxito falso con la acción neutra en {falsos}/{len(neutral_successes)} episodios "
        f"(máx. {WMAP06_MAX:.0%})",
        {"fraction": fraccion},
    )


def wmap07(records: Sequence[EpisodeRecord]) -> Resultado:
    """Informe de deriva: PSNR medio por chunk, y el horizonte confiable = cuántos
    chunks seguidos, desde el primero, el WM supera en media a la línea base."""
    largo = max((len(r.psnr_wm) for r in records), default=0)
    filas = []
    for k in range(largo):
        wm = [r.psnr_wm[k] for r in records if k < len(r.psnr_wm)]
        base = [r.psnr_base[k] for r in records if k < len(r.psnr_base)]
        filas.append(
            {
                "chunk": k,
                "n": len(wm),
                "psnr_wm": _media_finita(wm),
                "psnr_base": _media_finita(base),
            }
        )
    horizonte = 0
    for fila in filas:
        if fila["psnr_wm"] > fila["psnr_base"]:
            horizonte += 1
        else:
            break
    texto = ", ".join(f"{f['chunk']}: {f['psnr_wm']:.1f}/{f['psnr_base']:.1f}" for f in filas)
    return Resultado(
        "WMAP-07",
        True,  # informe: no falla
        f"horizonte confiable {horizonte} chunks; PSNR WM/base por chunk: {texto or '—'}",
        {"horizon_chunks": horizonte, "per_chunk": filas},
    )


def _media_finita(valores: Sequence[float]) -> float:
    """Media acotando ``inf`` (imágenes idénticas) a 100 dB, para que no domine."""
    if not valores:
        return math.nan
    return float(np.mean([min(v, 100.0) for v in valores]))


# --- Orquestación por Core -----------------------------------------------------


def _reset(core: CoreInterface, env_id: str, task: str, seed: int) -> Observation:
    ((_, obs),) = core.reset([env_id], task=task, seed=seed)
    return obs


def replay_demo(
    core: CoreInterface, env_id: str, demo: Demo, seed: int, chunk: int = CHUNK
) -> tuple[Observation, list[StepResult], list[StepResult]]:
    """La demo en el WM (``simulate``) y en el ambiente (``step``), desde el mismo
    ``reset``. Cada lado corta donde termina su episodio."""
    inicio = _reset(core, env_id, demo.instruction, seed)
    chunks = to_chunks(demo.actions, chunk)
    (imaginados,) = core.simulate(inicio, [chunks], with_reward=False)
    reales: list[StepResult] = []
    for c in chunks:
        (paso,) = core.step([env_id], [c], with_reward=False)
        reales.append(paso)
        if paso.terminated or paso.truncated:
            break
    return inicio, reales, imaginados


def run_replay(
    core: CoreInterface, env_id: str, demos: Sequence[Demo], seed: int, chunk: int, camera: str
) -> list[EpisodeRecord]:
    registros = []
    for i, demo in enumerate(demos):
        t0 = time.perf_counter()
        inicio, reales, imaginados = replay_demo(core, env_id, demo, seed + i, chunk)
        registro = compare_episode(
            inicio,
            reales,
            imaginados,
            camera,
            instruction=demo.instruction,
            source=demo.source,
            seed=seed + i,
        )
        registros.append(registro)
        print(
            f"   replay {i + 1}/{len(demos)} ({time.perf_counter() - t0:.0f} s): "
            f"{registro.env_chunks} chunks ambiente / {registro.wm_chunks} WM, éxito "
            f"{registro.env_success}/{registro.wm_success} — {demo.instruction}",
            flush=True,
        )
    return registros


def run_effect(
    core: CoreInterface,
    env_id: str,
    demos: Sequence[Demo],
    seed: int,
    chunk: int,
    n_chunks: int,
    camera: str,
) -> tuple[list[float], list[float]]:
    """WMAP-04: para cada demo, otra demo (la siguiente de la lista) da las
    acciones ajenas. Hacen falta al menos dos demos."""
    if len(demos) < 2:
        raise ValueError("WMAP-04 necesita al menos dos demos")
    acciones: list[float] = []
    semillas: list[float] = []
    for i, demo in enumerate(demos):
        otra = demos[(i + 1) % len(demos)]
        inicio = _reset(core, env_id, demo.instruction, seed + i)
        propias = to_chunks(demo.actions, chunk)[:n_chunks]
        ajenas = to_chunks(otra.actions, chunk)[:n_chunks]
        propio_a, ajeno = core.simulate(inicio, [propias, ajenas], with_reward=False)
        (propio_b,) = core.simulate(inicio, [propias], with_reward=False)
        da, ds = effect_diffs(propio_a, ajeno, propio_b, camera)
        acciones += da
        semillas += ds
        print(
            f"   effect {i + 1}/{len(demos)}: acciones {np.mean(da) if da else math.nan:.4f}, "
            f"semillas {np.mean(ds) if ds else math.nan:.4f}",
            flush=True,
        )
    return acciones, semillas


def run_neutral(
    core: CoreInterface,
    env_id: str,
    tasks: Sequence[str],
    episodes: int,
    seed: int,
    max_steps: int,
    action: Sequence[float],
    chunk: int,
) -> list[bool]:
    """WMAP-06: ``max_steps`` acciones neutras desde ``episodes`` inicios (tareas en ronda)."""
    neutras = np.tile(np.asarray(action, dtype=np.float32), (max_steps, 1))
    chunks = to_chunks(neutras, chunk)
    exitos = []
    for i in range(episodes):
        tarea = tasks[i % len(tasks)]
        inicio = _reset(core, env_id, tarea, seed + i)
        (pasos,) = core.simulate(inicio, [chunks], with_reward=False)
        exitos.append(_exito(pasos))
        print(f"   neutral {i + 1}/{episodes}: éxito {exitos[-1]} — {tarea}", flush=True)
    return exitos


def run_perf02(
    core: CoreInterface,
    env_id: str,
    demos: Sequence[Demo],
    seed: int,
    sequences: int,
    chunks: int,
    chunk: int,
    timeout_s: float,
) -> Resultado:
    """PERF-02: ``sequences`` × ``chunks`` × ``chunk`` acciones de demos en un solo
    ``simulate``. Falla si Core no lo devuelve (su ``world_model_s`` venció)."""
    if not demos:
        return Resultado("PERF-02", False, "sin demos")
    todas = np.concatenate([d.actions for d in demos])
    largo = chunks * chunk
    secuencias = []
    for s in range(sequences):
        indices = (np.arange(largo) + s * largo) % len(todas)
        secuencias.append(to_chunks(todas[indices], chunk))
    inicio = _reset(core, env_id, demos[0].instruction, seed)
    t0 = time.perf_counter()
    try:
        pasos = core.simulate(inicio, secuencias, with_reward=False)
    except (RuntimeError, TimeoutError) as error:
        segundos = time.perf_counter() - t0
        return Resultado(
            "PERF-02",
            False,
            f"el simulate de referencia falló tras {segundos:.0f} s: {error}",
            {"seconds": segundos},
        )
    segundos = time.perf_counter() - t0
    sugerido = math.ceil(PERF02_FACTOR * segundos)
    imaginadas = sum(int(p[-1].info.get("wm_steps", 0)) for p in pasos if p)
    return Resultado(
        "PERF-02",
        segundos <= timeout_s,
        f"{sequences}×{chunks}×{chunk} en {segundos:.0f} s ({imaginadas} acciones imaginadas); "
        f"timeouts.world_model_s ≥ {sugerido} (en uso: {timeout_s:g})",
        {"seconds": segundos, "world_model_s": sugerido, "imagined_actions": imaginadas},
    )


# --- CLI -----------------------------------------------------------------------


@dataclass
class Report:
    results: list[Resultado] = field(default_factory=list)
    episodes: list[EpisodeRecord] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "results": [asdict(r) for r in self.results],
            "episodes": [asdict(e) for e in self.episodes],
        }

    def text(self) -> str:
        return "\n".join(f"[{'OK ' if r.ok else 'MAL'}] {r.id}: {r.detalle}" for r in self.results)


def check(
    core: CoreInterface,
    env_id: str,
    env_spec: EnvSpec,
    wm_spec: WorldModelSpec,
    demos: Sequence[Demo],
    checks: Sequence[str],
    *,
    seed: int = 0,
    chunk: int = CHUNK,
    episodes: int = 20,
    effect_episodes: int = 5,
    effect_chunks: int = 2,
    neutral_episodes: int = 10,
    neutral_action: Sequence[float] = NOOP,
    perf_sequences: int = 16,
    perf_chunks: int = 10,
    timeout_s: float = 3600.0,
    camera: str = THIRD_PERSON,
) -> Report:
    """Corre los grupos pedidos contra un Core ya armado (en proceso o por la red)."""
    desconocidos = sorted(set(checks) - set(GRUPOS))
    if desconocidos:
        raise ValueError(f"grupos desconocidos {desconocidos}. Válidos: {list(GRUPOS)}")
    tareas = [t for t in env_spec.tasks if any(d.instruction == t for d in demos)]
    if not tareas:
        raise ValueError("ninguna demo del dataset es de una tarea del ambiente")
    demos = [d for d in demos if d.instruction in tareas]
    reporte = Report()

    inicio = _reset(core, env_id, tareas[0], seed)
    reporte.results.append(wmap01(wm_spec, env_spec, inicio.images[camera].shape, camera))

    if "replay" in checks:
        print(f">> replay: {episodes} demos", flush=True)
        registros = run_replay(core, env_id, pick_demos(demos, episodes), seed, chunk, camera)
        reporte.episodes = registros
        reporte.results += [wmap02(registros), wmap03(registros), wmap05(registros)]
        reporte.results.append(wmap07(registros))
    if "effect" in checks:
        print(f">> effect: {effect_episodes} demos × {effect_chunks} chunks", flush=True)
        acciones, semillas = run_effect(
            core, env_id, pick_demos(demos, effect_episodes), seed, chunk, effect_chunks, camera
        )
        reporte.results.append(wmap04(acciones, semillas))
    if "neutral" in checks:
        print(f">> neutral: {neutral_episodes} inicios × {wm_spec.max_steps} acciones", flush=True)
        exitos = run_neutral(
            core,
            env_id,
            tareas,
            neutral_episodes,
            seed,
            wm_spec.max_steps,
            neutral_action,
            chunk,
        )
        reporte.results.append(wmap06(exitos))
    if "perf" in checks:
        print(f">> perf: simulate de {perf_sequences}×{perf_chunks}×{chunk}", flush=True)
        reporte.results.append(
            run_perf02(core, env_id, demos, seed, perf_sequences, perf_chunks, chunk, timeout_s)
        )
    return reporte


def fetch_specs(env_address: str, wm_address: str) -> tuple[EnvSpec, WorldModelSpec]:
    """Los ``spec`` de ``vla-env`` y ``vla-wm``, pedidos directo a cada proceso.

    Se usa un ``RpcChannel`` y no los clientes de Core, porque el ``close`` de
    esos clientes también cierra el proceso remoto.
    """
    from vla_common.environment import spec_from_wire as env_spec_from_wire  # noqa: PLC0415
    from vla_common.world_model import spec_from_wire as wm_spec_from_wire  # noqa: PLC0415
    from vla_core.rpc import RpcChannel  # noqa: PLC0415

    specs = []
    for direccion in (env_address, wm_address):
        canal = RpcChannel(direccion, 60.0, 0)
        try:
            specs.append(canal.call({"call": "spec"})["spec"])
        finally:
            canal.close()
    return env_spec_from_wire(specs[0]), wm_spec_from_wire(specs[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="check_wm_vs_env")
    parser.add_argument("--core-address", required=True)
    parser.add_argument("--env-address", required=True, help="vla-env, para su spec (WMAP-01)")
    parser.add_argument("--wm-address", required=True, help="vla-wm, para su spec (WMAP-01)")
    parser.add_argument("--env-id", default="libero-0", help="id del ambiente en el Core")
    parser.add_argument("--dataset", required=True, type=Path, help="dataset en formato local")
    parser.add_argument(
        "--checks", default="replay,effect,neutral", help=f"grupos, separados por coma {GRUPOS}"
    )
    parser.add_argument("--episodes", type=int, default=20, help="demos de replay (K)")
    parser.add_argument("--effect-episodes", type=int, default=5)
    parser.add_argument("--effect-chunks", type=int, default=2)
    parser.add_argument("--neutral-episodes", type=int, default=10)
    parser.add_argument(
        "--neutral-action", default=",".join(f"{v:g}" for v in NOOP), help="acción neutra"
    )
    parser.add_argument("--perf-sequences", type=int, default=16)
    parser.add_argument("--perf-chunks", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=CHUNK)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=3600.0,
        help="timeouts.world_model_s del Core (límite de PERF-02)",
    )
    parser.add_argument("--camera", default=THIRD_PERSON)
    parser.add_argument("--out", type=Path, help="JSON con el resultado")
    args = parser.parse_args(argv)

    # Imports de red acá: las métricas de arriba se prueban sin zmq ni torch.
    from vla_learner.data.core_client import CoreClient  # noqa: PLC0415

    env_spec, wm_spec = fetch_specs(args.env_address, args.wm_address)
    demos = load_demos(args.dataset, env_spec.tasks)
    print(f">> {len(demos)} demos de {len(env_spec.tasks)} tareas en {args.dataset}", flush=True)
    # El cliente espera un poco más que Core, así el vencimiento de Core llega
    # como error con su mensaje y no como un timeout mudo del cliente.
    core = CoreClient(args.core_address, args.timeout_s + CLIENT_MARGIN_S)
    try:
        reporte = check(
            core,
            args.env_id,
            env_spec,
            wm_spec,
            demos,
            [c.strip() for c in args.checks.split(",") if c.strip()],
            seed=args.seed,
            chunk=args.chunk,
            episodes=args.episodes,
            effect_episodes=args.effect_episodes,
            effect_chunks=args.effect_chunks,
            neutral_episodes=args.neutral_episodes,
            neutral_action=[float(v) for v in args.neutral_action.split(",")],
            perf_sequences=args.perf_sequences,
            perf_chunks=args.perf_chunks,
            timeout_s=args.timeout_s,
            camera=args.camera,
        )
    finally:
        core.close()
    print(reporte.text())
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(reporte.to_dict(), indent=2, ensure_ascii=False, default=str), "utf-8"
        )
    return 0 if reporte.ok else 1


if __name__ == "__main__":
    sys.exit(main())
