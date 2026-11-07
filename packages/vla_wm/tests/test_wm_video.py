"""Suite WVID: videos de las secuencias imaginadas (``docs/world-model/Test World Model.md``).

Con un escritor falso que guarda los cuadros en memoria y crea el archivo, para
que el renombrado sea real. El MP4 de verdad se ve en el cluster con Wan.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vla_common.types import Action, ActionChunk, Observation
from vla_wm.cli import load_config, world_model_config
from vla_wm.factory import build_world_model
from vla_wm.testing import FakeVideoWorldModel, ScriptedSuccessDetector
from vla_wm.video import RolloutRecorder

pytestmark = pytest.mark.fast

FAKE_VIDEO = Path(__file__).resolve().parents[3] / "configs" / "wm" / "fake_video.yaml"


class _Escritor:
    def __init__(self, ruta: Path) -> None:
        ruta.touch()
        self.cuadros: list[np.ndarray] = []
        self.cerrado = False

    def append_data(self, frame: np.ndarray) -> None:
        self.cuadros.append(frame)

    def close(self) -> None:
        self.cerrado = True


class _Fabrica:
    def __init__(self) -> None:
        self.escritores: dict[str, _Escritor] = {}

    def __call__(self, ruta: Path, fps: int) -> _Escritor:
        escritor = _Escritor(ruta)
        self.escritores[ruta.name.replace(".partial.mp4", "")] = escritor
        return escritor


def _chunk(valor: float, n: int = 4) -> ActionChunk:
    return [Action(values=np.array([valor, 0.0], dtype=np.float32)) for _ in range(n)]


def _inicio() -> Observation:
    return Observation(
        images={"front": np.zeros((3, 8, 8), np.float32)},
        proprio=np.zeros(2, np.float32),
        instruction="abrir el cajón",
    )


def _grabado(tmp_path: Path, **kwargs) -> tuple[FakeVideoWorldModel, _Fabrica]:  # noqa: ANN003
    fabrica = _Fabrica()
    model = FakeVideoWorldModel(
        recorder=RolloutRecorder(tmp_path, writer_factory=fabrica), **kwargs
    )
    return model, fabrica


def test_wvid01_un_video_por_secuencia(tmp_path: Path) -> None:
    model, fabrica = _grabado(tmp_path)
    model.rollout(model.encode(_inicio()), [[_chunk(1.0)] * 2, [_chunk(0.0)] * 2])
    assert len(fabrica.escritores) == 2
    for escritor in fabrica.escritores.values():
        assert len(escritor.cuadros) == 1 + 8  # el inicio y una por acción
        assert escritor.cuadros[0].shape == (8, 8, 3) and escritor.cerrado
    rojos = [int(c[0, 0, 0]) for c in fabrica.escritores["0000_00_abrir_el_caj_n"].cuadros]
    assert rojos == list(range(9))


def test_wvid02_nombre_con_el_resultado(tmp_path: Path) -> None:
    model, _ = _grabado(tmp_path, max_steps=6, success=ScriptedSuccessDetector(red=3))
    model.rollout(
        model.encode(_inicio()),
        [[_chunk(1.0)] * 2, [_chunk(0.0)] * 2, [_chunk(0.0)]],
    )
    nombres = sorted(p.name for p in tmp_path.iterdir())
    assert nombres == [
        "0000_00_abrir_el_caj_n_success.mp4",
        "0000_01_abrir_el_caj_n_truncated.mp4",
        "0000_02_abrir_el_caj_n_open.mp4",
    ]


def test_wvid03_close_a_mitad_queda_incompleto(tmp_path: Path) -> None:
    fabrica = _Fabrica()
    grabador = RolloutRecorder(tmp_path, writer_factory=fabrica)
    grabador.start(0, 0, "tarea")
    grabador.add(0, np.zeros((1, 8, 8, 3), np.uint8))
    grabador.close()
    assert [p.name for p in tmp_path.iterdir()] == ["0000_00_tarea_incomplete.mp4"]
    assert all(e.cerrado for e in fabrica.escritores.values())


def test_wvid04_grabar_no_cambia_el_resultado(tmp_path: Path) -> None:
    secuencias = [[_chunk(1.0)] * 3, [_chunk(2.0)] * 2]
    con, _ = _grabado(tmp_path, noise=50, success=ScriptedSuccessDetector(red=10))
    sin = FakeVideoWorldModel(noise=50, success=ScriptedSuccessDetector(red=10))
    a = con.rollout(con.encode(_inicio()), secuencias)
    b = sin.rollout(sin.encode(_inicio()), secuencias)
    for seq_a, seq_b in zip(a, b, strict=True):
        assert len(seq_a) == len(seq_b)
        for x, y in zip(seq_a, seq_b, strict=True):
            assert (
                x.observation.images["front"].tobytes() == y.observation.images["front"].tobytes()
            )
            assert (x.terminated, x.truncated, x.info) == (y.terminated, y.truncated, y.info)


def test_wvid05_record_desde_la_config(tmp_path: Path) -> None:
    config = load_config(FAKE_VIDEO)
    model = build_world_model({**config["world_model"], "record": {"dir": str(tmp_path / "a")}})
    assert isinstance(model, FakeVideoWorldModel) and model.recorder is not None
    assert model.recorder.directory == tmp_path / "a"

    pisado = world_model_config({"world_model": {"record": {"dir": "x", "fps": 5}}}, tmp_path)
    assert pisado["record"] == {"dir": str(tmp_path), "fps": 5}

    with pytest.raises(ValueError, match="solo se soporta en modelos de video"):
        build_world_model({"type": "reach", "record": {"dir": str(tmp_path)}})
    with pytest.raises(ValueError, match="opciones desconocidas"):
        build_world_model({**config["world_model"], "record": {"dir": "x", "codec": "h265"}})
