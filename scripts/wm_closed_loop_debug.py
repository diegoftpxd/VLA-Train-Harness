"""Depuración del lazo cerrado LIBERO → VLA → WorldModel, secuencia por secuencia.

    uv run python scripts/wm_closed_loop_debug.py \\
        --learner-config configs/last_r1_grpo_wm.yaml --core-address ipc:///tmp/core.ipc \\
        --env-id libero-0 --tasks "put the bowl on the plate" --seeds 0 1 \\
        --sequences 2 --max-chunks 35 --out out/wm_debug

Hace lo mismo que ``RolloutCollector.collect_world_model_episodes`` (un ``reset``
real por inicio, la política actúa, Core avanza un chunk en el WorldModel con
``simulate_step``), pero en vez de armar un batch de entrenamiento **guarda todo
lo que hace falta para mirar qué pasó**: por secuencia, un ``.npz`` con los
cuadros (el inicial real y los imaginados, ``uint8`` HWC), las acciones de cada
chunk, recompensas, ``terminated``/``truncated``/``success`` y los tiempos de
``act`` y de ``simulate_step``; y un ``summary.json`` con el resumen. Los extras
de la política que sean tensores de una fila por muestra (p. ej. ``latent_group``
de LaST-R1) se guardan también. Los videos se arman aparte (``--mp4`` en un venv
con ``imageio``).

No entrena ni toca el Learner: la política se arma como en
``scripts/eval_success.py`` (config del Learner + checkpoint opcional).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vla_common import Action, ActionChunk, CoreInterface, Observation
from vla_common.world_model import LatentState

# eval_success.py vive al lado; se carga por ruta (scripts/ no es un paquete).
_EVAL_PATH = Path(__file__).resolve().parent / "eval_success.py"


def _eval_module() -> Any:
    spec = importlib.util.spec_from_file_location("eval_success", _EVAL_PATH)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, modulo)
    spec.loader.exec_module(modulo)
    return modulo


@dataclass
class SequenceRecord:
    """Lo que pasó en una secuencia imaginada."""

    task: str | None
    seed: int | None
    index: int
    frames: list[np.ndarray] = field(default_factory=list)  # uint8 HWC
    actions: list[np.ndarray] = field(default_factory=list)  # [H, A] por chunk
    rewards: list[float] = field(default_factory=list)
    extras: dict[str, list[np.ndarray]] = field(default_factory=dict)
    terminated: bool = False
    truncated: bool = False
    success: bool = False
    chunks: int = 0

    @property
    def outcome(self) -> str:
        if self.success:
            return "success"
        if self.terminated:
            return "terminated"
        return "truncated" if self.truncated else "unfinished"

    def summary(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "seed": self.seed,
            "index": self.index,
            "chunks": self.chunks,
            "return": float(sum(self.rewards)),
            "outcome": self.outcome,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "success": self.success,
        }


def _to_uint8(imagen: np.ndarray) -> np.ndarray:
    """CHW float en [0, 1] (la convención del harness) → HWC uint8."""
    arr = np.asarray(imagen)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return arr


def _frame(obs: Observation, camera: str | None) -> np.ndarray:
    nombre = camera or sorted(obs.images)[0]
    return _to_uint8(obs.images[nombre])


def _chunk(fila: Any) -> ActionChunk:
    valores = fila.detach().cpu().numpy().astype(np.float32)
    return [Action(values=valores[h].copy()) for h in range(valores.shape[0])]


def _extras_por_fila(extras: dict[str, Any], n: int) -> dict[str, np.ndarray]:
    """Los extras tensoriales con una fila por muestra, en numpy (chicos: los
    latentes de LaST-R1 son ``[B, 8, 2560]``; se guardan en float16)."""
    salida: dict[str, np.ndarray] = {}
    for clave, valor in extras.items():
        if hasattr(valor, "detach") and valor.ndim >= 1 and valor.shape[0] == n:
            arr = valor.detach().float().cpu().numpy()
            salida[clave] = arr.astype(np.float16) if arr.dtype == np.float32 else arr
    return salida


def run_closed_loop(
    policy: Any,
    client: CoreInterface,
    env_id: str,
    task: str | None,
    seed: int | None,
    sequences: int,
    max_chunks: int,
    camera: str | None = None,
    deterministic: bool = False,
    timings: list[dict[str, float]] | None = None,
) -> list[SequenceRecord]:
    """Un inicio real y ``sequences`` secuencias imaginadas desde él, como en el
    entrenamiento (estocástico salvo ``deterministic``). ``timings`` recibe una
    entrada por paso del lazo con los segundos de ``act`` y ``simulate_step``."""
    ((_, inicial),) = client.reset([env_id], task=task, seed=seed)
    registros = [SequenceRecord(task, seed, i) for i in range(sequences)]
    for r in registros:
        r.frames.append(_frame(inicial, camera))
    observaciones: list[Observation] = [inicial] * sequences
    latentes: list[LatentState | None] = [None] * sequences
    vivos = list(range(sequences))
    previo = policy.training
    policy.eval()
    try:
        for _ in range(max_chunks):
            if not vivos:
                break
            t0 = time.perf_counter()
            salida = policy.act(
                policy.processor([observaciones[i] for i in vivos]), deterministic=deterministic
            )
            t1 = time.perf_counter()
            chunks = [_chunk(salida.actions[j]) for j in range(len(vivos))]
            resultados = client.simulate_step(
                [observaciones[i] for i in vivos], [latentes[i] for i in vivos], chunks, True
            )
            t2 = time.perf_counter()
            if timings is not None:
                timings.append({"sequences": len(vivos), "act_s": t1 - t0, "simulate_s": t2 - t1})
            extras = _extras_por_fila(salida.extras or {}, len(vivos))
            siguen = []
            for j, i in enumerate(vivos):
                resultado, latente = resultados[j]
                r = registros[i]
                r.chunks += 1
                r.actions.append(salida.actions[j].detach().float().cpu().numpy())
                r.rewards.append(float(resultado.reward or 0.0))
                r.frames.append(_frame(resultado.observation, camera))
                for clave, valor in extras.items():
                    r.extras.setdefault(clave, []).append(valor[j])
                observaciones[i] = resultado.observation
                latentes[i] = latente
                if resultado.terminated or resultado.truncated:
                    r.terminated = bool(resultado.terminated)
                    r.truncated = bool(resultado.truncated)
                    r.success = bool(resultado.info.get("success", False))
                else:
                    siguen.append(i)
            vivos = siguen
    finally:
        if previo:
            policy.train()
    return registros


def save_records(registros: list[SequenceRecord], out: Path, start: int) -> list[Path]:
    """Un ``.npz`` por secuencia: ``start<k>_seq<i>_<outcome>.npz``."""
    out.mkdir(parents=True, exist_ok=True)
    rutas = []
    for r in registros:
        ruta = out / f"start{start:02d}_seq{r.index:02d}_{r.outcome}.npz"
        datos: dict[str, Any] = {
            "frames": np.stack(r.frames),
            "actions": np.stack(r.actions) if r.actions else np.zeros((0,)),
            "rewards": np.asarray(r.rewards, np.float32),
            "meta": np.asarray(json.dumps(r.summary())),
        }
        for clave, valores in r.extras.items():
            datos[f"extra_{clave}"] = np.stack(valores)
        np.savez_compressed(ruta, **datos)
        rutas.append(ruta)
    return rutas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wm_closed_loop_debug")
    parser.add_argument("--learner-config", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="step_* (por defecto, pesos iniciales).")
    parser.add_argument("--core-address", help="Pisa core.address de la config del Learner.")
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--tasks", nargs="+", default=[None])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--sequences", type=int, default=2, help="Secuencias por inicio.")
    parser.add_argument("--max-chunks", type=int, default=35)
    parser.add_argument("--camera", help="Cámara a guardar (por defecto, la primera).")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    import yaml  # noqa: PLC0415

    from vla_learner.data.core_client import CoreClient  # noqa: PLC0415

    ev = _eval_module()
    original = yaml.safe_load(args.learner_config.read_text(encoding="utf-8"))
    config = ev.eval_config(original, args.checkpoint, args.core_address)
    policy = ev.load_policy(config, args.checkpoint)
    core = config["core"]
    client = CoreClient(core["address"], core.get("timeout_s", 60.0))
    resumen: dict[str, Any] = {"sequences": [], "timings": []}
    k = 0
    try:
        for task in args.tasks:
            for seed in args.seeds:
                inicio = time.perf_counter()
                registros = run_closed_loop(
                    policy,
                    client,
                    args.env_id,
                    task,
                    seed,
                    args.sequences,
                    args.max_chunks,
                    args.camera,
                    args.deterministic,
                    resumen["timings"],
                )
                save_records(registros, args.out, k)
                for r in registros:
                    fila = {**r.summary(), "start": k}
                    resumen["sequences"].append(fila)
                    print(json.dumps(fila, ensure_ascii=False))
                print(f"   inicio {k} en {time.perf_counter() - inicio:.1f} s", flush=True)
                k += 1
    finally:
        client.close()
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(
            json.dumps(resumen, indent=2, ensure_ascii=False), "utf-8"
        )
    exitos = sum(s["success"] for s in resumen["sequences"])
    print(f"éxitos imaginados: {exitos}/{len(resumen['sequences'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
