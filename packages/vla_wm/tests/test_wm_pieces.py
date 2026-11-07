"""Suites ACT, OBS y SUC: las piezas de la base de video, en numpy.

Ver ``docs/world-model/Test World Model.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vla_common.types import Action, ActionChunk, Observation
from vla_wm.actions import ActionAdapter, ActionStats
from vla_wm.observations import ObservationCodec
from vla_wm.success import NullSuccessDetector
from vla_wm.testing import ScriptedSuccessDetector

pytestmark = pytest.mark.fast


def _chunk(*filas: list[float]) -> ActionChunk:
    return [Action(values=np.asarray(f, dtype=np.float32)) for f in filas]


# -- ACT -----------------------------------------------------------------------


def test_act01_identity() -> None:
    salida = ActionAdapter(3).to_native(_chunk([1, 2, 3], [4, 5, 6]))
    assert salida.dtype == np.float32 and salida.shape == (2, 3)
    np.testing.assert_array_equal(salida, [[1, 2, 3], [4, 5, 6]])


def test_act02_mean_std_y_min_max() -> None:
    accion = _chunk([2.0, 4.0])
    mean_std = ActionAdapter(
        2, mode="mean_std", stats=ActionStats(mean=np.array([1.0, 2.0]), std=np.array([2.0, 4.0]))
    )
    np.testing.assert_allclose(mean_std.to_native(accion), [[0.5, 0.5]])
    min_max = ActionAdapter(
        2, mode="min_max", stats=ActionStats(low=np.array([0.0, 0.0]), high=np.array([4.0, 4.0]))
    )
    np.testing.assert_allclose(min_max.to_native(accion), [[0.0, 1.0]])  # [0, 4] → [-1, 1]


def test_act03_gripper() -> None:
    accion = _chunk([0.5, -1.0], [0.5, 1.0])
    np.testing.assert_allclose(
        ActionAdapter(2, gripper="libero_to_01").to_native(accion), [[0.5, 0.0], [0.5, 1.0]]
    )
    np.testing.assert_allclose(
        ActionAdapter(2, gripper="flip").to_native(accion), [[0.5, 1.0], [0.5, -1.0]]
    )


def test_act04_select_antes_que_normalizar() -> None:
    adaptador = ActionAdapter(
        3,
        select=[2, 0],
        mode="mean_std",
        stats=ActionStats(mean=np.array([30.0, 10.0]), std=np.array([1.0, 1.0])),
    )
    # Si se normalizara antes de seleccionar, las medias no corresponderían.
    np.testing.assert_allclose(adaptador.to_native(_chunk([10, 20, 30])), [[0.0, 0.0]])


def test_act05_estadisticas_mal_formadas(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="forma"):
        ActionAdapter(2, mode="mean_std", stats=ActionStats(mean=np.zeros(3), std=np.ones(3)))
    with pytest.raises(ValueError, match="std"):
        ActionAdapter(2, mode="mean_std", stats=ActionStats(mean=np.zeros(2)))
    ruta = tmp_path / "stats.json"
    ruta.write_text(json.dumps({"low": [0, 0], "high": [1, 1]}), encoding="utf-8")
    assert ActionAdapter(2, mode="min_max", stats=ActionStats.load(ruta)).native_dim == 2


# -- OBS -----------------------------------------------------------------------


def _obs(**imagenes: np.ndarray) -> Observation:
    return Observation(images=imagenes, proprio=np.zeros(1, np.float32), instruction="x")


def test_obs01_canonica_a_nativa() -> None:
    codec = ObservationCodec({"front": "main"}, native_size=4, canonical_size=8)
    nativa = codec.to_native(_obs(front=np.full((3, 8, 8), 0.5, np.float32)))
    assert nativa.shape == (1, 4, 4, 3) and nativa.dtype == np.uint8
    assert int(nativa[0, 0, 0, 0]) == 128


def test_obs02_rotacion_ida_y_vuelta() -> None:
    codec = ObservationCodec({"front": "main"}, native_size=8, canonical_size=8, rotate_180=True)
    imagen = (np.arange(3 * 8 * 8).reshape(3, 8, 8) % 256).astype(np.float32) / 255.0
    nativa = codec.to_native(_obs(front=imagen))
    # Rotada en lo nativo...
    assert int(nativa[0, 0, 0, 0]) == round(float(imagen[0, -1, -1]) * 255)
    # ...y de vuelta, la misma imagen.
    np.testing.assert_allclose(codec.to_canonical(nativa[0]), imagen, atol=1e-6)


def test_obs03_camara_faltante() -> None:
    codec = ObservationCodec({"front": "main"}, native_size=8, canonical_size=8)
    with pytest.raises(ValueError, match="front"):
        codec.to_native(_obs(wrist=np.zeros((3, 8, 8), np.float32)))


def test_obs04_imagenes_de_salida() -> None:
    codec = ObservationCodec(
        {"front": "main"}, native_size=8, canonical_size=8, all_cameras=["front", "wrist"]
    )
    cuadro = np.full((1, 8, 8, 3), 255, np.uint8)
    inicio = {"wrist": np.full((3, 8, 8), 0.25, np.float32)}
    imagenes = codec.to_images(cuadro, inicio, "hold")
    assert list(imagenes) == ["front", "wrist"]
    assert imagenes["front"].shape == (3, 8, 8) and float(imagenes["front"].max()) == 1.0
    assert imagenes["wrist"] is inicio["wrist"]
    assert list(codec.to_images(cuadro, inicio, "drop")) == ["front"]


# -- SUC -----------------------------------------------------------------------


def test_suc01_detector_nulo() -> None:
    cuadros = np.zeros((3, 1, 8, 8, 3), np.uint8)
    assert not NullSuccessDetector().is_success(cuadros, ["x"] * 3).any()
    assert NullSuccessDetector(threshold=0.0).is_success(cuadros, ["x"] * 3).all()


def test_suc03_umbral_inclusivo() -> None:
    cuadros = np.zeros((1, 1, 8, 8, 3), np.uint8)
    cuadros[..., 0] = 5
    detector = ScriptedSuccessDetector(red=5, threshold=1.0)
    assert float(detector.probability(cuadros, ["x"])[0]) == 1.0
    assert detector.is_success(cuadros, ["x"]).all()
