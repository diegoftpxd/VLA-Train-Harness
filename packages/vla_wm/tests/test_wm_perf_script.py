"""Suite PERF-T: ``scripts/perf_wm.py`` mide y elige bien, con el modelo de video
falso en CPU (``fast``).

La medición real (Wan en una TITAN RTX) la corre ``slurm/wm_libero_fidelity.sbatch``
con ``CHECKS`` que incluya ``perf``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from vla_common.world_model import WorldModel
from vla_wm.cli import load_config
from vla_wm.factory import build_world_model
from vla_wm.testing import FakeVideoWorldModel

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "wm" / "fake_video.yaml"
GIB = 1024**3


def _script():
    ruta = REPO / "scripts" / "perf_wm.py"
    spec = importlib.util.spec_from_file_location("perf_wm", ruta)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo  # dataclasses lo busca ahí al definir las clases
    spec.loader.exec_module(modulo)
    return modulo


PERF = _script()


class SondaFalsa:
    """Pico de memoria proporcional al lote: 3 GiB por secuencia, GPU de 20 GiB."""

    def __init__(self) -> None:
        self.lote = 0
        self.reinicios = 0

    def reset(self) -> None:
        self.reinicios += 1

    def peak_bytes(self) -> int:
        return 3 * GIB * self.lote

    def total_bytes(self) -> int:
        return 20 * GIB


def _bloque() -> dict:
    return {k: v for k, v in load_config(CONFIG)["world_model"].items() if k != "record"}


def test_perft_mide_cada_lote_y_elige_el_que_entra() -> None:
    sonda = SondaFalsa()

    def build(max_batch: int) -> WorldModel:
        if max_batch == 16:
            raise MemoryError("CUDA out of memory")  # como un OOM real: se informa y sigue
        sonda.lote = max_batch
        return build_world_model({**_bloque(), "max_batch": max_batch})

    modelo = build_world_model(_bloque())
    assert isinstance(modelo, FakeVideoWorldModel)
    inicio = modelo.smoke_start()
    reporte = PERF.measure(build, inicio, [1, 2, 4, 8, 16], windows=2, action=[1, 0], probe=sonda)

    filas = {b.max_batch: b for b in reporte.batches}
    assert set(filas) == {1, 2, 4, 8, 16}
    assert "out of memory" in (filas[16].error or "")
    for b in (1, 2, 4, 8):
        assert filas[b].error is None and filas[b].seconds > 0
        assert filas[b].seconds_per_frame == pytest.approx(filas[b].seconds / (2 * 4 * b))
        assert filas[b].peak_bytes == 3 * GIB * b
    # 8 secuencias son 24 GiB > 90 % de 20 GiB: no entra aunque sea el más rápido por cuadro.
    assert {b.max_batch for b in reporte.fits} == {1, 2, 4}
    assert reporte.best_batch in {1, 2, 4}
    assert reporte.peak_bytes == 24 * GIB
    assert sonda.reinicios == 4  # una vez por lote medido, después del calentamiento
    assert 0 < reporte.latent_bytes < PERF.D5_LIMIT_BYTES and not reporte.reopen_d5
    assert "PERF-04" in reporte.text()


def test_perft_script_entero_sin_gpu(tmp_path: Path) -> None:
    salida = tmp_path / "perf.json"
    codigo = PERF.main(
        ["--config", str(CONFIG), "--batches", "1", "2", "--windows", "2", "--out", str(salida)]
    )
    datos = json.loads(salida.read_text(encoding="utf-8"))
    assert codigo == 0
    assert [b["max_batch"] for b in datos["batches"]] == [1, 2]
    assert datos["best_batch"] in (1, 2)
    assert datos["peak_bytes"] is None  # sin CUDA no hay sonda de memoria
    assert datos["latent_bytes"] > 0 and datos["reopen_d5"] is False
