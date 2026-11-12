"""Suite LIBWM: el adaptador Wan para LIBERO (``docs/world-model/Test World Model.md``).

Las pruebas ``fast`` no cargan pesos ni necesitan el extra ``wan``:

- LIBWM-01…03: los mapeos de ``configs/wm/wan_libero_*.yaml`` en numpy y la
  config validada sin cargar (``_load`` reemplazado);
- LIBWM-07: el contexto (cuadros y acciones previas) avanza como en
  ``WanBackend`` de RLinf;
- LIBWM-08: ``_predict_window`` llama al pipeline con los argumentos de RLinf
  (con un pipeline falso) y el adaptador pasa el contrato WM completo.

LIBWM-04…06 cargan los pesos reales: son ``heavy`` y corren en el cluster
(``slurm/wm_libero_check.sbatch``) con ``VLA_WM_CONFIG`` apuntando a la config.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vla_common.testing.contracts import WorldModelContract
from vla_common.types import Action, ActionChunk, Observation
from vla_wm.cli import load_config
from vla_wm.factory import build_world_model
from vla_wm.success import ClassifierSuccessDetector, NullSuccessDetector, SuccessDetector
from vla_wm.video_model import VideoContext
from vla_wm.wan import (
    CONTEXT_FRAMES,
    WanLiberoWorldModel,
    advance_context,
    initial_context,
    window_actions,
)

RAIZ = Path(__file__).resolve().parents[3]
CONFIGS = {
    "libero_spatial": RAIZ / "configs" / "wm" / "wan_libero_spatial.yaml",
    "libero_object": RAIZ / "configs" / "wm" / "wan_libero_object.yaml",
    "libero_goal": RAIZ / "configs" / "wm" / "wan_libero_goal.yaml",
}
# El mismo límite de pasos que vla-env (vla_env/libero.py, MAX_STEPS).
MAX_STEPS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300}
ACCIONES = Path(__file__).parent / "data" / "libero_spatial_actions.json"
BASE = "observation.images.base_0_rgb"
WRIST = "observation.images.left_wrist_0_rgb"


def _bloque(suite: str) -> dict[str, Any]:
    return load_config(CONFIGS[suite])["world_model"]


def _sin_cargar(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_load`` no hace nada: la config se valida sin pesos (LIBWM-03)."""
    monkeypatch.setattr(WanLiberoWorldModel, "_load", lambda self: None)


def _construir(bloque: dict[str, Any]) -> WanLiberoWorldModel:
    model = build_world_model(bloque)
    assert isinstance(model, WanLiberoWorldModel)
    return model


# -- LIBWM-01…03 ------------------------------------------------------------------


@pytest.mark.fast
@pytest.mark.parametrize("suite", sorted(CONFIGS))
def test_libwm01_acciones_reales_de_libero(suite: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _sin_cargar(monkeypatch)
    model = _construir(_bloque(suite))
    datos = json.loads(ACCIONES.read_text(encoding="utf-8"))
    crudas = np.asarray(datos["actions"], dtype=np.float32)
    nativas = model.action_adapter.to_native([Action(values=a) for a in crudas])
    # 6a: 7 dimensiones sin normalizar, gripper de LIBERO (−1 abierto, 1 cerrado).
    assert nativas.shape == (len(crudas), 7) and nativas.dtype == np.float32
    np.testing.assert_array_equal(nativas, crudas)
    assert set(np.unique(nativas[:, -1])) == {-1.0, 1.0}
    assert float(np.abs(nativas).max()) <= 1.0


@pytest.mark.fast
@pytest.mark.parametrize("suite", sorted(CONFIGS))
def test_libwm02_camara_de_terceros_a_256_sin_rotar(
    suite: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sin_cargar(monkeypatch)
    codec = _construir(_bloque(suite)).codec
    assert codec.cameras == {BASE: "agentview"} and codec.missing == [WRIST]
    imagen = np.zeros((3, 256, 256), np.float32)
    imagen[0, :8, :8] = 1.0  # esquina superior izquierda roja
    observacion = Observation(
        images={BASE: imagen, WRIST: np.zeros_like(imagen)},
        proprio=np.zeros(8, np.float32),
        instruction="tarea",
    )
    nativa = codec.to_native(observacion)
    assert nativa.shape == (1, 256, 256, 3) and nativa.dtype == np.uint8
    # Los traj*.npy del checkpoint se ven derechos, como las canónicas: sin rotar.
    assert nativa[0, 0, 0, 0] == 255 and nativa[0, -1, -1, 0] == 0
    np.testing.assert_allclose(codec.to_canonical(nativa[0]), imagen, atol=1 / 255)


@pytest.mark.fast
@pytest.mark.parametrize("suite", sorted(CONFIGS))
def test_libwm03_config_valida_sin_cargar_pesos(
    suite: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sin_cargar(monkeypatch)
    bloque = _bloque(suite)
    model = build_world_model(bloque)
    assert isinstance(model, WanLiberoWorldModel)
    spec = model.spec
    assert spec.action_dim == 7 and spec.native_chunk == 8 and spec.image_size == 256
    assert spec.cameras == [BASE, WRIST]
    assert spec.max_steps == MAX_STEPS[suite]
    assert model.checkpoint == f"RLinf/RLinf-Wan-LIBERO-{suite.split('_')[1].capitalize()}"
    assert isinstance(model.success, ClassifierSuccessDetector)
    assert model.success.weights == "resnet_rm.pth" and not model.success.loaded
    with pytest.raises(ValueError, match=r"claves desconocidas.*\['pasos'\]"):
        build_world_model({**bloque, "pasos": 3})
    with pytest.raises(ValueError, match="múltiplo de 4"):
        build_world_model({**bloque, "native_chunk": 6})
    with pytest.raises(ValueError, match="una sola vista"):
        observacion = dict(bloque["observation"])
        observacion["cameras"] = {BASE: "agentview", WRIST: "wrist"}
        build_world_model({**bloque, "observation": observacion})


# -- LIBWM-07: contexto como WanBackend --------------------------------------------


def _cuadros(*valores: int) -> np.ndarray:
    """``[T, V=1, 4, 4, 3]`` con un valor uniforme por cuadro."""
    return np.stack([np.full((1, 4, 4, 3), v, np.uint8) for v in valores])


def _valores(contexto: VideoContext) -> list[int]:
    return [int(f[0, 0, 0]) for f in contexto.arrays["frames"]]


@pytest.mark.fast
def test_libwm07_contexto_inicial_repite_el_cuadro() -> None:
    contexto = initial_context(_cuadros(7), native_dim=7, gripper=-1.0)
    assert _valores(contexto) == [7] * CONTEXT_FRAMES
    acciones = contexto.arrays["actions"]
    assert acciones.shape == (CONTEXT_FRAMES, 7)
    np.testing.assert_array_equal(acciones[:, :6], 0.0)
    np.testing.assert_array_equal(acciones[:, -1], -1.0)
    # Con más de 5 cuadros: el primero es el anclaje y siguen los 4 últimos.
    assert _valores(initial_context(_cuadros(*range(1, 9)), 7, -1.0)) == [1, 5, 6, 7, 8]
    with pytest.raises(ValueError, match="una sola vista"):
        initial_context(np.zeros((1, 2, 4, 4, 3), np.uint8), 7, -1.0)


@pytest.mark.fast
def test_libwm07_avance_mantiene_el_anclaje_y_desplaza() -> None:
    contexto = initial_context(_cuadros(1), native_dim=2, gripper=-1.0)
    acciones = np.array([[k, 0.5] for k in range(10, 18)], np.float32)
    contexto = advance_context(contexto, _cuadros(*range(10, 18)), acciones)
    # Ventana completa (8 cuadros): anclaje + los 4 últimos, como generate() de RLinf.
    assert _valores(contexto) == [1, 14, 15, 16, 17]
    np.testing.assert_array_equal(contexto.arrays["actions"][:, 0], [0, 14, 15, 16, 17])
    np.testing.assert_array_equal(contexto.arrays["actions"][0], [0, -1])
    # Ventana cortada (2 cuadros válidos): entran 2 nuevos y quedan 2 de los previos.
    contexto = advance_context(contexto, _cuadros(20, 21), np.array([[20, 0], [21, 0]], np.float32))
    assert _valores(contexto) == [1, 16, 17, 20, 21]
    np.testing.assert_array_equal(contexto.arrays["actions"][:, 0], [0, 16, 17, 20, 21])


@pytest.mark.fast
def test_libwm07_acciones_de_la_ventana_anteponen_las_previas() -> None:
    contextos = [initial_context(_cuadros(1), 7, -1.0) for _ in range(2)]
    nuevas = np.ones((2, 8, 7), np.float32)
    entrada = window_actions(contextos, nuevas)
    assert entrada.shape == (2, CONTEXT_FRAMES + 8, 7) and entrada.dtype == np.float32
    np.testing.assert_array_equal(entrada[:, :CONTEXT_FRAMES, -1], -1.0)
    np.testing.assert_array_equal(entrada[:, CONTEXT_FRAMES:], 1.0)


# -- LIBWM-08: el adaptador con un pipeline falso -----------------------------------


class FakeWanPipeline:
    """Imita la firma de ``WanVideoPipeline.__call__`` del fork de RLinf.

    Devuelve, por fila del batch, ``num_frames`` imágenes PIL: las de condición
    repiten la última de ``input_image4`` y cada cuadro nuevo tiene rojo igual a
    128 + 10 × la suma acumulada de la primera dimensión de las acciones nuevas, y
    verde aleatorio según ``seed`` (una semilla por batch, como el real).
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> list[list[Any]]:
        from PIL import Image

        self.calls.append(kwargs)
        acciones = kwargs["action"].cpu().numpy()
        n = kwargs["num_frames"]
        lado = kwargs["height"]
        verde = np.random.default_rng(kwargs["seed"]).integers(0, 256, size=n)
        salida = []
        for b in range(kwargs["batch_size"]):
            ultimo = np.asarray(kwargs["input_image4"][b][-1])
            nuevos = 128 + 10 * np.cumsum(acciones[b, CONTEXT_FRAMES:, 0])
            cuadros = [ultimo] * CONTEXT_FRAMES
            for k, rojo in enumerate(nuevos):
                cuadro = np.zeros((lado, lado, 3), np.uint8)
                cuadro[..., 0] = np.clip(rojo, 0, 255).astype(np.uint8)
                cuadro[..., 1] = verde[CONTEXT_FRAMES + k]
                cuadros.append(cuadro)
            salida.append([Image.fromarray(c) for c in cuadros])
        return salida


def _wan_falso(
    max_steps: int = 16,
    native_chunk: int = 8,
    success: SuccessDetector | None = None,
    max_batch: int = 2,
) -> WanLiberoWorldModel:
    from vla_wm.actions import ActionAdapter
    from vla_wm.observations import ObservationCodec

    class _SinPesos(WanLiberoWorldModel):
        def _load(self) -> None:
            self._pipe = FakeWanPipeline()

    return _SinPesos(
        "sin-pesos",
        action_adapter=ActionAdapter(7),
        codec=ObservationCodec(
            {BASE: "agentview"}, native_size=256, canonical_size=256, all_cameras=[BASE, WRIST]
        ),
        success=success or NullSuccessDetector(),
        max_steps=max_steps,
        native_chunk=native_chunk,
        max_batch=max_batch,
        device="cpu",
        dtype="float32",
    )


def _inicio() -> Observation:
    return Observation(
        images={
            BASE: np.full((3, 256, 256), 0.25, np.float32),
            WRIST: np.full((3, 256, 256), 0.75, np.float32),
        },
        proprio=np.zeros(8, np.float32),
        instruction="pick up the black bowl",
    )


def _chunk(n: int, x: float = 1.0) -> ActionChunk:
    return [Action(values=np.array([x, 0, 0, 0, 0, 0, -1], np.float32)) for _ in range(n)]


@pytest.mark.fast
def test_libwm08_argumentos_del_pipeline_como_rlinf() -> None:
    model = _wan_falso()
    model.rollout(model.encode(_inicio()), [[_chunk(10)], [_chunk(10, 0.5)]])
    pipe = model._pipe
    assert isinstance(pipe, FakeWanPipeline)
    assert len(pipe.calls) == 2  # 8 + 2 rellenadas a 8, las dos secuencias en un batch
    primera = pipe.calls[0]
    assert primera["batch_size"] == 2 and primera["num_frames"] == CONTEXT_FRAMES + 8
    assert primera["height"] == primera["width"] == 256
    assert primera["cfg_scale"] == 1.0 and primera["tiled"] is False
    assert primera["num_inference_steps"] == 5
    assert len(primera["input_image"]) == 2
    assert all(len(cuatro) == CONTEXT_FRAMES - 1 for cuatro in primera["input_image4"])
    # Inicio: los 5 cuadros de condición son el de la observación (0,25 → 64).
    assert np.asarray(primera["input_image"][0])[0, 0, 0] == 64
    acciones = primera["action"].numpy()
    assert acciones.shape == (2, CONTEXT_FRAMES + 8, 7)
    np.testing.assert_array_equal(acciones[:, :CONTEXT_FRAMES, :6], 0.0)
    np.testing.assert_array_equal(acciones[:, :CONTEXT_FRAMES, -1], -1.0)
    np.testing.assert_array_equal(acciones[0, CONTEXT_FRAMES:, 0], 1.0)
    np.testing.assert_array_equal(acciones[1, CONTEXT_FRAMES:, 0], 0.5)
    # Segunda ventana: el anclaje sigue siendo el inicio; las acciones previas son
    # la del anclaje y las 4 últimas de la primera ventana.
    segunda = pipe.calls[1]
    assert np.asarray(segunda["input_image"][0])[0, 0, 0] == 64
    assert np.asarray(segunda["input_image4"][0][-1])[0, 0, 0] == 128 + 80
    np.testing.assert_array_equal(segunda["action"].numpy()[0, :CONTEXT_FRAMES, 0], [0, 1, 1, 1, 1])
    assert primera["seed"] != segunda["seed"]


@pytest.mark.fast
def test_libwm08_cuadros_validos_y_observacion_canonica() -> None:
    model = _wan_falso()
    ((paso,),) = model.rollout(model.encode(_inicio()), [[_chunk(10)]])
    # El cuadro de la acción 10 es el segundo de la segunda ventana (128 + 10 × 2 en
    # el pipeline falso), no el último del relleno (128 + 10 × 8).
    assert paso.observation.images[BASE][0, 0, 0] == pytest.approx(148 / 255)
    # La cámara de muñeca se repite (hold) y el proprio también.
    np.testing.assert_array_equal(paso.observation.images[WRIST], _inicio().images[WRIST])
    assert paso.info["wm_steps"] == 10 and paso.info["predicted_cameras"] == [BASE]


@pytest.mark.fast
class TestWanConPipelineFalso(WorldModelContract):
    """WM-01…18 sobre el adaptador real, con el pipeline reemplazado (LIBWM-08)."""

    # WM-14: el pipeline falso pinta el canal verde con ruido de la semilla de cada
    # llamada (como el real), así que encadenar ``rollout_step`` cambia ese canal
    # (|Δ| medio ≈ 85/255 en un canal de tres ≈ 0,11). Rojo y azul, la terminación
    # y ``wm_steps`` coinciden; 0,2 deja pasar solo ese ruido.
    step_chain_mean_atol = 0.2

    @pytest.fixture
    def make_world_model(self):  # noqa: ANN201
        def fabrica(max_steps: int | None = None, always_success: bool = False):  # noqa: ANN202
            return _wan_falso(
                max_steps=max_steps or 16,
                success=NullSuccessDetector(threshold=0.0 if always_success else 0.5),
            )

        return fabrica

    @pytest.fixture
    def sample_observation(self) -> Observation:
        return _inicio()

    @pytest.fixture
    def sample_chunk(self) -> ActionChunk:
        return _chunk(4, 0.0)


# -- LIBWM-04…06: pesos reales (heavy, cluster) --------------------------------------


def _config_heavy() -> dict[str, Any]:
    ruta = os.environ.get("VLA_WM_CONFIG")
    if not ruta:
        pytest.fail("LIBWM-04…06 necesitan VLA_WM_CONFIG (ver slurm/wm_libero_check.sbatch)")
    return load_config(Path(ruta))["world_model"]


@pytest.fixture(scope="module")
def modelo_real():  # noqa: ANN201
    model = build_world_model(_config_heavy())
    assert isinstance(model, WanLiberoWorldModel)
    yield model
    model.close()


@pytest.mark.heavy
def test_libwm04_carga_y_una_ventana_real(modelo_real: WanLiberoWorldModel) -> None:
    spec = modelo_real.spec
    assert spec.action_dim == 7 and spec.native_chunk == 8 and spec.image_size == 256
    latent = modelo_real.encode(modelo_real.smoke_start())
    contexto = initial_context(latent.extras["start_frames"][None], 7, -1.0)
    acciones = np.zeros((1, 8, 7), np.float32)
    acciones[..., -1] = -1.0
    cuadros = modelo_real._predict_window([contexto], acciones)
    assert cuadros.shape == (1, 8, 1, 256, 256, 3) and cuadros.dtype == np.uint8
    assert float(cuadros.std()) > 1.0  # no es una imagen constante


@pytest.mark.heavy
def test_libwm06_pico_de_memoria(modelo_real: WanLiberoWorldModel) -> None:
    import torch

    torch.cuda.reset_peak_memory_stats()
    secuencia = [_chunk(8, 0.0) for _ in range(2)]
    latent = modelo_real.encode(modelo_real.smoke_start())
    modelo_real.rollout(latent, [secuencia] * modelo_real.max_batch)
    pico = torch.cuda.max_memory_allocated()
    total = torch.cuda.get_device_properties(0).total_memory
    fraccion = modelo_real.gpu_memory_fraction or 1.0
    print(
        f"LIBWM-06: pico {pico / 2**30:.2f} GiB con max_batch={modelo_real.max_batch} "
        f"({pico / total:.0%} de {total / 2**30:.1f} GiB)"
    )
    assert pico <= fraccion * total
