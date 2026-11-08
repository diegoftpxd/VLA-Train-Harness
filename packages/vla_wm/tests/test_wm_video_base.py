"""Suites WM y VWM sobre ``FakeVideoWorldModel`` (``docs/world-model/Test World Model.md``).

El modelo falso pinta cada cuadro con un rojo igual a la suma acumulada de la
primera dimensión de las acciones, así cada test predice qué cuadro sale de cada
acción y verifica los cortes, el relleno y el batch de la base.
"""

from __future__ import annotations

import numpy as np
import pytest

from vla_common.testing.contracts import WorldModelContract
from vla_common.types import Action, ActionChunk, Observation, StepResult
from vla_wm.observations import ObservationCodec
from vla_wm.success import NullSuccessDetector
from vla_wm.testing import FakeVideoWorldModel, ScriptedSuccessDetector

pytestmark = pytest.mark.fast


def _chunk(*valores: float) -> ActionChunk:
    return [Action(values=np.array([v, 0.0], dtype=np.float32)) for v in valores]


def _inicio(wrist: np.ndarray | None = None) -> Observation:
    imagenes = {"front": np.zeros((3, 8, 8), dtype=np.float32)}
    if wrist is not None:
        imagenes["wrist"] = wrist
    return Observation(
        images=imagenes, proprio=np.array([0.3, -0.2], np.float32), instruction="tarea"
    )


def _rojo(paso: StepResult) -> int:
    return round(float(paso.observation.images["front"][0, 0, 0]) * 255)


def _make(max_steps: int | None = None, always_success: bool = False) -> FakeVideoWorldModel:
    return FakeVideoWorldModel(
        max_steps=max_steps or 20,
        success=NullSuccessDetector(threshold=0.0 if always_success else 0.5),
    )


class TestFakeVideoWorldModel(WorldModelContract):
    @pytest.fixture
    def make_world_model(self):  # noqa: ANN201
        return _make

    @pytest.fixture
    def sample_observation(self) -> Observation:
        return _inicio()

    @pytest.fixture
    def sample_chunk(self) -> ActionChunk:
        return _chunk(0.0)


def _rollout(model: FakeVideoWorldModel, *secuencias: list[ActionChunk], inicio=None):  # noqa: ANN001, ANN202
    return model.rollout(model.encode(inicio or _inicio()), list(secuencias))


def test_vwm01_ventanas_y_cuadros_de_relleno() -> None:
    model = FakeVideoWorldModel(native_chunk=4)
    (pasos,) = _rollout(model, [_chunk(*[1.0] * 10)])
    assert model.batch_sizes == [1, 1, 1]  # 4 + 4 + 2 rellenadas a 4
    assert [w.shape for w in model.windows] == [(1, 4, 2)] * 3
    assert _rojo(pasos[0]) == 10  # el cuadro de la acción 10, no el del relleno
    assert pasos[0].info["wm_steps"] == 10


def test_vwm02_el_relleno_repite_la_ultima_accion() -> None:
    model = FakeVideoWorldModel(native_chunk=4)
    _rollout(model, [_chunk(*[float(k) for k in range(1, 11)])])
    np.testing.assert_array_equal(model.windows[2][0, :, 0], [9.0, 10.0, 10.0, 10.0])


def test_vwm03_el_contexto_se_encadena_entre_chunks() -> None:
    model = FakeVideoWorldModel(native_chunk=2)
    (pasos,) = _rollout(model, [_chunk(1.0, 1.0, 1.0), _chunk(1.0, 1.0, 1.0)])
    assert [_rojo(p) for p in pasos] == [3, 6]


def test_vwm03_el_contexto_recibe_las_acciones_validas() -> None:
    # Wan condiciona con las acciones previas: el contexto avanza con las acciones
    # de los cuadros válidos, sin las de relleno.
    model = FakeVideoWorldModel(native_chunk=4)
    _rollout(model, [_chunk(*[float(k) for k in range(1, 11)])])
    assert [a[:, 0].tolist() for a in model.advanced] == [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0],
    ]


def test_vwm04_corte_a_mitad_de_chunk() -> None:
    model = FakeVideoWorldModel(native_chunk=4, success=ScriptedSuccessDetector(red=6))
    (pasos,) = _rollout(model, [_chunk(*[1.0] * 10), _chunk(*[1.0] * 10)])
    assert len(pasos) == 1
    assert pasos[0].terminated and not pasos[0].truncated and pasos[0].info["success"]
    assert _rojo(pasos[0]) == 6 and pasos[0].info["wm_steps"] == 6


def test_vwm05_corte_a_mitad_de_ventana() -> None:
    model = FakeVideoWorldModel(native_chunk=4, success=ScriptedSuccessDetector(red=6))
    _rollout(model, [_chunk(*[1.0] * 10)])
    assert len(model.windows) == 2  # la tercera ventana no se predice


def test_vwm06_max_steps_a_mitad_de_chunk() -> None:
    model = FakeVideoWorldModel(native_chunk=4, max_steps=7)
    (pasos,) = _rollout(model, [_chunk(*[1.0] * 5)] * 3)
    assert len(pasos) == 2
    assert not pasos[0].truncated
    assert pasos[1].truncated and not pasos[1].terminated
    assert pasos[1].info["wm_steps"] == 7 and _rojo(pasos[1]) == 7


def test_vwm07_batch_y_secuencias_terminadas_salen() -> None:
    model = FakeVideoWorldModel(native_chunk=4, max_batch=2, success=ScriptedSuccessDetector(red=4))
    exitosas = [_chunk(4.0, 0, 0, 0)] * 2  # éxito en la primera acción
    quietas = [_chunk(0.0, 0, 0, 0)] * 2
    predichos = _rollout(model, exitosas, exitosas, quietas, quietas, quietas)
    assert model.batch_sizes == [2, 2, 1, 2, 1]
    assert [len(p) for p in predichos] == [1, 1, 2, 2, 2]


def test_vwm08_secuencias_de_largo_distinto() -> None:
    model = FakeVideoWorldModel()
    predichos = _rollout(model, [_chunk(0.0)], [_chunk(0.0)] * 2, [_chunk(0.0)] * 3)
    assert [len(p) for p in predichos] == [1, 2, 3]


def _con_muneca(missing: str) -> FakeVideoWorldModel:
    codec = ObservationCodec(
        {"front": "main"}, native_size=8, canonical_size=8, all_cameras=["front", "wrist"]
    )
    return FakeVideoWorldModel(codec=codec, missing_cameras=missing)  # type: ignore[arg-type]


def test_vwm09_hold_repite_la_camara_que_no_predice() -> None:
    model = _con_muneca("hold")
    wrist = np.random.default_rng(0).random((3, 8, 8)).astype(np.float32)
    assert model.spec.cameras == ["front", "wrist"]
    (pasos,) = _rollout(model, [_chunk(1.0)] * 3, inicio=_inicio(wrist))
    for paso in pasos:
        assert paso.observation.images["wrist"].tobytes() == wrist.tobytes()
        assert paso.info["predicted_cameras"] == ["front"]
    with pytest.raises(ValueError, match="wrist"):
        model.encode(_inicio())  # sin la cámara que `hold` repite


def test_vwm10_drop_omite_la_camara() -> None:
    model = _con_muneca("drop")
    assert model.spec.cameras == ["front"]
    (pasos,) = _rollout(model, [_chunk(1.0)])
    assert set(pasos[0].observation.images) == {"front"}


@pytest.mark.parametrize("modo", ["hold", "zeros"])
def test_vwm11_proprio(modo: str) -> None:
    model = FakeVideoWorldModel(proprio=modo)  # type: ignore[arg-type]
    (pasos,) = _rollout(model, [_chunk(1.0)] * 2)
    esperado = _inicio().proprio if modo == "hold" else np.zeros(2, np.float32)
    for paso in pasos:
        np.testing.assert_array_equal(paso.observation.proprio, esperado)
        assert paso.info["proprio_predicted"] is False
    with pytest.raises(ValueError, match="proprio"):
        FakeVideoWorldModel(proprio="predicted")  # type: ignore[arg-type]


def test_vwm12_carga_al_construir() -> None:
    model = FakeVideoWorldModel()
    assert model.loads == 1
    _rollout(model, [_chunk(1.0)])
    assert model.loads == 1


def test_vwm13_semilla_por_llamada() -> None:
    def verdes(model: FakeVideoWorldModel) -> list[int]:
        (pasos,) = _rollout(model, [_chunk(*[1.0] * 4)] * 3)
        return [round(float(p.observation.images["front"][1, 0, 0]) * 255) for p in pasos]

    a = FakeVideoWorldModel(noise=200, seed=3)
    serie_a = [verdes(a), verdes(a)]
    assert serie_a[0] != serie_a[1]  # cada llamada se re-siembra distinto
    b = FakeVideoWorldModel(noise=200, seed=3)
    assert [verdes(b), verdes(b)] == serie_a  # la misma serie con la misma semilla
