"""Suite WM: contrato de ``WorldModel``.

Definida en ``docs/world-model/Test World Model.md``. Vive en ``vla_common``
porque la heredan tanto Core (su fake y su cliente) como ``vla_wm`` (cada
modelo), que no dependen entre sí.

La implementación entrega tres fixtures:

- ``make_world_model``: una fábrica ``make_world_model(max_steps=None,
  always_success=False) -> WorldModel``. ``always_success=True`` construye el
  modelo con el umbral del detector de éxito en 0, así la terminación se prueba
  en cualquier modelo sin saltar tests (WM-06). ``max_steps=None`` usa el del
  modelo.
- ``sample_observation``: una observación válida para el modelo.
- ``sample_chunk``: un chunk válido que **no** termina el episodio desde
  ``sample_observation`` en tres chunks (WM-07 necesita que trunque, no que
  termine).

``reproducibility_mean_atol`` es la diferencia media por píxel admitida en WM-11:
0 en CPU; un modelo en GPU la redefine (1/255).
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from vla_common import serialization
from vla_common.types import Action, ActionChunk, Observation, StepResult
from vla_common.world_model import (
    LatentState,
    WorldModel,
    WorldModelSpec,
    latent_from_wire,
    latent_to_wire,
)

MakeWorldModel = Callable[..., WorldModel]


def _misma_observacion(a: Observation, b: Observation, mean_atol: float) -> None:
    assert a.images.keys() == b.images.keys()
    for camara in a.images:
        diferencia = np.abs(a.images[camara].astype(np.float64) - b.images[camara])
        assert float(diferencia.mean()) <= mean_atol, camara
    np.testing.assert_array_equal(a.proprio, b.proprio)
    assert a.instruction == b.instruction


def _mismos_pasos(
    a: list[list[StepResult]], b: list[list[StepResult]], mean_atol: float = 0.0
) -> None:
    assert [len(s) for s in a] == [len(s) for s in b]
    for seq_a, seq_b in zip(a, b, strict=True):
        for paso_a, paso_b in zip(seq_a, seq_b, strict=True):
            assert paso_a.terminated == paso_b.terminated
            assert paso_a.truncated == paso_b.truncated
            assert paso_a.info.get("success") == paso_b.info.get("success")
            _misma_observacion(paso_a.observation, paso_b.observation, mean_atol)


def _copia_latente(latent: LatentState) -> LatentState:
    return LatentState(
        values=np.array(latent.values, copy=True),
        extras={k: np.array(v, copy=True) for k, v in latent.extras.items()},
        info=copy.deepcopy(latent.info),
    )


def _por_el_wire(latent: LatentState) -> LatentState:
    """Ida y vuelta por el wire real (msgpack + buffers), no solo por los dicts."""
    return latent_from_wire(serialization.decode(serialization.encode(latent_to_wire(latent))))


class WorldModelContract:
    reproducibility_mean_atol: float = 0.0

    @pytest.fixture
    def make_world_model(self) -> MakeWorldModel:
        raise NotImplementedError

    @pytest.fixture
    def sample_observation(self) -> Observation:
        raise NotImplementedError

    @pytest.fixture
    def sample_chunk(self) -> ActionChunk:
        raise NotImplementedError

    def test_wm01_encode_devuelve_latente(
        self, make_world_model: MakeWorldModel, sample_observation: Observation
    ) -> None:
        latent = make_world_model().encode(sample_observation)
        assert isinstance(latent, LatentState)
        assert latent.values.ndim >= 1
        assert isinstance(latent.info.get("type"), str) and latent.info["type"]

    def test_wm02_rollout_una_lista_por_secuencia(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model()
        latent = model.encode(sample_observation)
        secuencias = [[sample_chunk, sample_chunk], [sample_chunk]]
        predichos = model.rollout(latent, secuencias)
        # Una lista por secuencia; cada paso es un StepResult sin recompensa
        # (la agrega Core). Una secuencia puede cortarse antes si termina.
        assert len(predichos) == 2
        for secuencia, pasos in zip(secuencias, predichos, strict=True):
            assert 1 <= len(pasos) <= len(secuencia)
            for paso in pasos:
                assert isinstance(paso, StepResult)
                assert paso.reward is None

    def test_wm03_spec_valido(self, make_world_model: MakeWorldModel) -> None:
        spec = make_world_model().spec
        assert isinstance(spec, WorldModelSpec)
        assert spec.action_dim > 0 and spec.max_steps > 0
        assert spec.native_chunk > 0 and spec.image_size > 0
        assert spec.cameras and len(set(spec.cameras)) == len(spec.cameras)

    def test_wm04_observaciones_canonicas(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model()
        spec = model.spec
        pasos = model.rollout(model.encode(sample_observation), [[sample_chunk, sample_chunk]])[0]
        for paso in pasos:
            obs = paso.observation
            assert set(obs.images) == set(spec.cameras)
            for camara, imagen in obs.images.items():
                assert imagen.dtype == np.float32, camara
                assert imagen.shape == (3, spec.image_size, spec.image_size), camara
                assert float(imagen.min()) >= 0.0 and float(imagen.max()) <= 1.0, camara
            assert obs.proprio.dtype == np.float32 and obs.proprio.ndim == 1
            assert obs.instruction == sample_observation.instruction

    def test_wm05_acciones_invalidas(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model()
        latent = model.encode(sample_observation)
        otra_dim = [Action(values=np.zeros(model.spec.action_dim + 1, dtype=np.float32))]
        # ``Exception`` y no ``ValueError``: por la red el error llega como
        # ``RuntimeError`` con el mensaje original (igual que en la suite ENV). El
        # mensaje es el de ``check_action_sequences``, común a todos los modelos.
        with pytest.raises(Exception, match="secuencia 1, chunk 0"):
            model.rollout(latent, [[sample_chunk], [otra_dim]])
        with pytest.raises(Exception, match="no hay secuencias"):
            model.rollout(latent, [])
        with pytest.raises(Exception, match="secuencia 1 está vacía"):
            model.rollout(latent, [[sample_chunk], []])

    def test_wm06_termina_y_corta(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model(always_success=True)
        latent = model.encode(sample_observation)
        predichos = model.rollout(latent, [[sample_chunk] * 3, [sample_chunk] * 3])
        for pasos in predichos:
            assert len(pasos) == 1
            assert pasos[0].terminated is True
            assert pasos[0].truncated is False
            assert pasos[0].info["success"] is True

    def test_wm07_trunca_en_max_steps(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        max_steps = 2 * len(sample_chunk)
        model = make_world_model(max_steps=max_steps)
        pasos = model.rollout(model.encode(sample_observation), [[sample_chunk] * 3])[0]
        assert len(pasos) == 2
        assert pasos[-1].truncated is True
        assert pasos[-1].terminated is False
        assert pasos[-1].info["wm_steps"] == max_steps

    def test_wm08_info_de_cada_paso(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model()
        pasos = model.rollout(model.encode(sample_observation), [[sample_chunk] * 3])[0]
        anterior = 0
        for paso in pasos:
            assert isinstance(paso.info["success"], bool)
            assert isinstance(paso.info["proprio_predicted"], bool)
            assert isinstance(paso.info["wm_steps"], int)
            assert paso.info["wm_steps"] > anterior
            anterior = paso.info["wm_steps"]

    def test_wm09_rollout_no_modifica_el_latente(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model()
        latent = model.encode(sample_observation)
        antes = _copia_latente(latent)
        model.rollout(latent, [[sample_chunk, sample_chunk]])
        np.testing.assert_array_equal(latent.values, antes.values)
        assert latent.extras.keys() == antes.extras.keys()
        for clave in antes.extras:
            np.testing.assert_array_equal(latent.extras[clave], antes.extras[clave])
        assert latent.info == antes.info

    def test_wm10_el_latente_sobrevive_al_wire(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        a = make_world_model()
        b = make_world_model()
        secuencias = [[sample_chunk, sample_chunk], [sample_chunk]]
        directo = a.rollout(a.encode(sample_observation), secuencias)
        por_wire = b.rollout(_por_el_wire(b.encode(sample_observation)), secuencias)
        _mismos_pasos(directo, por_wire, self.reproducibility_mean_atol)

    def test_wm11_reproducible_con_la_misma_semilla(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        # Dos modelos nuevos con la misma configuración (y semilla) y la misma
        # serie de llamadas dan los mismos pasos.
        resultados: list[list[list[StepResult]]] = []
        for _ in range(2):
            model = make_world_model()
            latent = model.encode(sample_observation)
            model.rollout(latent, [[sample_chunk]])
            resultados.append(model.rollout(latent, [[sample_chunk] * 2, [sample_chunk]]))
        _mismos_pasos(resultados[0], resultados[1], self.reproducibility_mean_atol)

    def test_wm12_latente_de_otro_modelo(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model()
        latent = model.encode(sample_observation)
        info: dict[str, Any] = {**latent.info, "type": "otro-modelo-inexistente"}
        ajeno = LatentState(values=latent.values, extras=latent.extras, info=info)
        with pytest.raises(Exception, match="latente de otro modelo"):
            model.rollout(ajeno, [[sample_chunk]])

    def test_wm13_close_idempotente(self, make_world_model: MakeWorldModel) -> None:
        model = make_world_model()
        model.close()
        model.close()

    # --- Lazo cerrado: ``rollout_step`` (WM-14…18) --------------------------------

    # Diferencia media por píxel admitida entre encadenar ``rollout_step`` y un
    # ``rollout`` de la misma secuencia (WM-14). 0 en modelos deterministas; un
    # modelo con ruido por llamada la redefine (la dinámica de pasos no cambia).
    step_chain_mean_atol: float = 0.0

    def test_wm14_encadenar_pasos_equivale_a_rollout(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model()
        latent = model.encode(sample_observation)
        completo = model.rollout(latent, [[sample_chunk] * 3])[0]
        otro = make_world_model()
        actual = otro.encode(sample_observation)
        encadenado: list[StepResult] = []
        for _ in completo:
            ((paso, actual),) = otro.rollout_step([actual], [sample_chunk])
            encadenado.append(paso)
        _mismos_pasos([completo], [encadenado], self.step_chain_mean_atol)
        assert [p.info["wm_steps"] for p in completo] == [p.info["wm_steps"] for p in encadenado]

    def test_wm15_un_paso_y_un_latente_por_entrada(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model()
        latent = model.encode(sample_observation)
        antes = _copia_latente(latent)
        salida = model.rollout_step([latent, latent, latent], [sample_chunk] * 3)
        assert len(salida) == 3
        for paso, siguiente in salida:
            assert isinstance(paso, StepResult) and paso.reward is None
            assert isinstance(siguiente, LatentState)
            assert siguiente.info["type"] == latent.info["type"]
            assert siguiente.info["step"] == paso.info["wm_steps"]
            assert siguiente.info["done"] == (paso.terminated or paso.truncated)
        # No modifica los latentes de entrada y el siguiente sobrevive al wire.
        np.testing.assert_array_equal(latent.values, antes.values)
        assert latent.info == antes.info
        ((_, siguiente),) = model.rollout_step([latent], [sample_chunk])
        model.rollout_step([_por_el_wire(siguiente)], [sample_chunk])

    def test_wm16_entradas_invalidas(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model(always_success=True)
        latent = model.encode(sample_observation)
        with pytest.raises(Exception, match="latentes y"):
            model.rollout_step([latent, latent], [sample_chunk])
        ((paso, terminado),) = model.rollout_step([latent], [sample_chunk])
        assert paso.terminated and terminado.info["done"]
        with pytest.raises(Exception, match="terminado"):
            model.rollout_step([terminado], [sample_chunk])
        dim = len(sample_chunk[0].values)
        otra = [Action(values=np.zeros(dim + 1, dtype=np.float32))]
        with pytest.raises(Exception, match="chunk 0"):
            model.rollout_step([latent], [otra])

    def test_wm17_trunca_encadenando(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        max_steps = 2 * len(sample_chunk)
        model = make_world_model(max_steps=max_steps)
        actual = model.encode(sample_observation)
        ((primero, actual),) = model.rollout_step([actual], [sample_chunk])
        assert not (primero.terminated or primero.truncated)
        ((segundo, actual),) = model.rollout_step([actual], [sample_chunk])
        assert segundo.truncated and not segundo.terminated
        assert segundo.info["wm_steps"] == max_steps and actual.info["done"]

    def test_wm18_latente_de_otro_modelo_en_paso(
        self,
        make_world_model: MakeWorldModel,
        sample_observation: Observation,
        sample_chunk: ActionChunk,
    ) -> None:
        model = make_world_model()
        latent = model.encode(sample_observation)
        info: dict[str, Any] = {**latent.info, "type": "otro-modelo-inexistente"}
        ajeno = LatentState(values=latent.values, extras=latent.extras, info=info)
        with pytest.raises(Exception, match="latente de otro modelo"):
            model.rollout_step([ajeno], [sample_chunk])
