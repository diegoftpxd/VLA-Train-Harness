"""``WanLiberoWorldModel``: el world model de WoVR/RLinf (Wan2.2) para LIBERO.

Definido en ``docs/world-model/World Model Architecture.md`` (decisión D7 del
diseño). Hereda de ``VideoWorldModel`` e implementa solo los ganchos; es el
**único** módulo que conoce el código de Wan. Reproduce ``WanBackend`` de RLinf
(``rlinf/envs/sim/world_model/backend/wan.py``, commit ``1bf7898``), con los
valores del reconocimiento (fase 6a, "Respuestas del reconocimiento" en
``World Model Design.md``):

- **Contexto:** un cuadro de anclaje (el del inicio, fijo) más los 4 últimos
  cuadros, y las 5 acciones previas (la primera, la del anclaje, también fija).
  En el inicio, los 5 cuadros son el de la observación y las acciones van en
  cero con el gripper en ``initial_gripper`` (−1, abierto en LIBERO).
- **Ventana:** cada llamada al pipeline genera ``5 + native_chunk`` cuadros
  (``num_frames``) condicionados por las 5 acciones previas seguidas de las
  ``native_chunk`` nuevas; los 5 primeros son los de condición y se descartan.
  Con ``native_chunk=8`` (el de RLinf), ``num_frames=13``.
- **Acciones:** 7 dimensiones sin normalizar (``ActionAdapter`` identidad).
- **Una semilla por batch:** el pipeline saca un solo tensor de ruido por
  llamada. La semilla sale de ``self._rng``, así que la serie es reproducible
  (D9).
- **La instrucción no condiciona al modelo;** solo la usa el clasificador por
  tarea, si se configura.

``torch`` y el fork de DiffSynth se importan recién en ``_load`` (ARCH-WM-03):
el módulo se importa sin el extra ``wan`` y la config se valida sin pesos
(LIBWM-03). Sin el extra, ``_load`` dice cómo instalarlo (WCLI-04).

Los pipelines cargados quedan en una caché por ``(checkpoint, device, dtype)``,
para que la fábrica de la suite WM (que arma un modelo por test) no relea 10 GB
cada vez. ``release_pipelines()`` la vacía.
"""

from __future__ import annotations

import contextlib
import glob
import os
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from vla_common.types import Array, Observation
from vla_wm.actions import ActionAdapter
from vla_wm.observations import MissingCameras, ObservationCodec
from vla_wm.success import WAN_INSTALL, ClassifierSuccessDetector, SuccessDetector
from vla_wm.video import RolloutRecorder
from vla_wm.video_model import ProprioMode, VideoContext, VideoWorldModel

# Cuadros de condición del pipeline: el de anclaje más 4. El VAE de Wan2.2 los
# codifica en 2 latentes (1 + 4/4), así que no es un parámetro libre.
CONTEXT_FRAMES = 5
NATIVE_SIZE = 256
DTYPES = ("bfloat16", "float16", "float32")

# (checkpoint, device, dtype) -> pipeline cargado. Ver el docstring del módulo.
_PIPELINES: dict[tuple[str, str, str], Any] = {}


def release_pipelines() -> None:
    """Suelta los pipelines cargados (y su memoria de GPU)."""
    _PIPELINES.clear()


def require_wan() -> None:
    """``ImportError`` con el comando de instalación si falta el extra ``wan``."""
    try:
        import diffsynth  # noqa: F401, PLC0415  # pyright: ignore[reportMissingImports]
        import torch  # noqa: F401, PLC0415
    except ImportError as error:
        raise ImportError(
            f"el world model 'wan_libero' necesita el extra `wan`: {WAN_INSTALL} ({error})"
        ) from error


def resolve_checkpoint(checkpoint: str) -> Path:
    """Un directorio local tal cual; si no, un id de Hugging Face que se baja (o se
    toma del caché, ``HF_HOME``)."""
    ruta = Path(checkpoint).expanduser()
    if ruta.is_dir():
        return ruta
    if ruta.is_absolute() or checkpoint.startswith("."):
        raise FileNotFoundError(f"no existe el directorio del checkpoint: {ruta}")
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(snapshot_download(repo_id=checkpoint))


def initial_actions(native_dim: int, gripper: float) -> Array:
    """Las acciones previas del inicio: cero, con el gripper en ``gripper``."""
    acciones = np.zeros((CONTEXT_FRAMES, native_dim), dtype=np.float32)
    acciones[:, -1] = gripper
    return acciones


def initial_context(frames: Array, native_dim: int, gripper: float) -> VideoContext:
    """Contexto del inicio desde ``frames`` ``[T, V, H, W, 3]`` (una sola vista).

    Como en el ``reset`` de RLinf: el primer cuadro es el anclaje y, si hay menos
    de 5, se completa repitiéndolo por delante.
    """
    cuadros = np.asarray(frames)
    if cuadros.ndim != 5 or cuadros.shape[1] != 1:
        raise ValueError(f"Wan predice una sola vista; llegaron cuadros {cuadros.shape}")
    vistas = cuadros[:, 0]
    faltan = CONTEXT_FRAMES - len(vistas)
    if faltan > 0:
        vistas = np.concatenate([np.repeat(vistas[:1], faltan, axis=0), vistas])
    vistas = np.concatenate([vistas[:1], vistas[-(CONTEXT_FRAMES - 1) :]])
    return VideoContext(
        arrays={
            "frames": np.ascontiguousarray(vistas, dtype=np.uint8),
            "actions": initial_actions(native_dim, gripper),
        }
    )


def advance_context(context: VideoContext, frames: Array, actions: Array) -> VideoContext:
    """Mantiene el anclaje (cuadro y acción 0) y desplaza los 4 últimos cuadros y
    acciones, como ``WanBackend.generate`` y ``_window_actions`` de RLinf."""
    previos = context.arrays["frames"]
    acciones_previas = context.arrays["actions"]
    nuevos = np.asarray(frames)[:, 0]
    cola = np.concatenate([previos[1:], nuevos])[-(CONTEXT_FRAMES - 1) :]
    cola_acciones = np.concatenate([acciones_previas[1:], np.asarray(actions, np.float32)])[
        -(CONTEXT_FRAMES - 1) :
    ]
    return VideoContext(
        arrays={
            "frames": np.concatenate([previos[:1], cola]),
            "actions": np.concatenate([acciones_previas[:1], cola_acciones]).astype(np.float32),
        },
        meta=dict(context.meta),
    )


def window_actions(contexts: list[VideoContext], actions: Array) -> Array:
    """``[B, 5 + native_chunk, native_dim]``: las previas de cada contexto seguidas
    de las de la ventana (``retain_action`` de RLinf)."""
    previas = np.stack([c.arrays["actions"] for c in contexts])
    return np.concatenate([previas, np.asarray(actions, np.float32)], axis=1)


def trajectory_start(dataset_dir: Path) -> tuple[Array, str]:
    """Primer cuadro (``[H, W, 3]`` ``uint8``) y tarea del primer ``traj*.npy`` sin
    KIR del checkpoint.

    Los ``traj*.npy`` son arrays de objetos (un dict por cuadro) y se leen con
    ``allow_pickle=True``, igual que en RLinf: vienen del repo de RLinf en Hugging
    Face, el mismo origen que los pesos.
    """
    archivos = sorted(f for f in glob.glob(str(dataset_dir / "*.npy")) if "_kir" not in f)
    if not archivos:
        raise FileNotFoundError(f"no hay traj*.npy (sin _kir) en {dataset_dir}")
    cuadro = np.load(archivos[0], allow_pickle=True)[0]
    imagen = np.asarray(cuadro["image"])
    if imagen.shape[0] == 3:
        imagen = np.transpose(imagen, (1, 2, 0))
    if imagen.dtype != np.uint8:
        escala = 255.0 if float(imagen.max()) <= 1.0 else 1.0
        imagen = np.clip(imagen * escala, 0, 255).astype(np.uint8)
    tarea = str(cuadro.get("task", cuadro.get("instruction", "")))
    return imagen, tarea


class WanLiberoWorldModel(VideoWorldModel):
    TYPE: ClassVar[str] = "wan_libero"

    def __init__(
        self,
        checkpoint: str,
        *,
        action_adapter: ActionAdapter,
        codec: ObservationCodec,
        success: SuccessDetector,
        max_steps: int,
        native_chunk: int = 8,
        num_inference_steps: int = 5,
        max_batch: int = 2,
        device: str = "cuda",
        dtype: str = "bfloat16",
        gpu_memory_fraction: float | None = None,
        initial_gripper: float = -1.0,
        missing_cameras: MissingCameras = "hold",
        proprio: ProprioMode = "hold",
        proprio_dim: int = 8,
        recorder: RolloutRecorder | None = None,
        seed: int = 0,
    ) -> None:
        if len(codec.views) != 1:
            raise ValueError(f"Wan predice una sola vista; la config pide {codec.views}")
        if codec.native_size != NATIVE_SIZE:
            raise ValueError(
                f"Wan genera cuadros de {NATIVE_SIZE}x{NATIVE_SIZE}; "
                f"native_size={codec.native_size}"
            )
        if native_chunk <= 0 or native_chunk % 4:
            # num_frames = 5 + native_chunk tiene que ser 1 + múltiplo de 4 (VAE de Wan2.2).
            raise ValueError(f"native_chunk debe ser múltiplo de 4; vale {native_chunk}")
        if dtype not in DTYPES:
            raise ValueError(f"dtype desconocido: {dtype!r} ({', '.join(DTYPES)})")
        if gpu_memory_fraction is not None and not 0.0 < gpu_memory_fraction <= 1.0:
            raise ValueError(
                f"gpu_memory_fraction debe estar en (0, 1]; vale {gpu_memory_fraction}"
            )
        self.checkpoint = checkpoint
        self.num_inference_steps = num_inference_steps
        self.device = device
        self.dtype = dtype
        self.gpu_memory_fraction = gpu_memory_fraction
        self.initial_gripper = float(initial_gripper)
        self.proprio_dim = proprio_dim
        self.checkpoint_dir: Path | None = None
        self._pipe: Any = None
        super().__init__(
            action_adapter=action_adapter,
            codec=codec,
            success=success,
            max_steps=max_steps,
            native_chunk=native_chunk,
            max_batch=max_batch,
            missing_cameras=missing_cameras,
            proprio=proprio,
            recorder=recorder,
            seed=seed,
        )

    # --- Ganchos -------------------------------------------------------------

    def _load(self) -> None:
        require_wan()
        import torch  # noqa: PLC0415

        self.checkpoint_dir = resolve_checkpoint(self.checkpoint)
        if self.device.startswith("cuda") and self.gpu_memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(
                self.gpu_memory_fraction, torch.device(self.device)
            )
        clave = (str(self.checkpoint_dir), self.device, self.dtype)
        if clave not in _PIPELINES:
            _PIPELINES[clave] = self._build_pipeline(self.checkpoint_dir)
        self._pipe = _PIPELINES[clave]
        if isinstance(self.success, ClassifierSuccessDetector):
            self.success.load(base_dir=self.checkpoint_dir, device=self.device)

    def _build_pipeline(self, carpeta: Path) -> Any:
        import torch  # noqa: PLC0415
        from diffsynth.pipelines.wan_video_new import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            ModelConfig,
            WanVideoPipeline,
        )

        modelo = carpeta / "model-00001.safetensors"
        vae = carpeta / "Wan2.2_VAE.pth"
        faltan = [str(r) for r in (modelo, vae) if not r.exists()]
        if faltan:
            raise FileNotFoundError(f"faltan archivos del checkpoint: {faltan}")
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=getattr(torch, self.dtype),
            device=self.device,
            model_configs=[
                ModelConfig(path=str(modelo), offload_device="cpu"),
                ModelConfig(path=str(vae), offload_device="cpu"),
            ],
        )
        pipe.dit.to(self.device)
        pipe.vae.to(self.device)
        return pipe

    def _unload(self) -> None:
        self._pipe = None
        if isinstance(self.success, ClassifierSuccessDetector):
            self.success.close()

    def _encode_context(self, frames: Array, observation: Observation) -> VideoContext:
        return initial_context(frames, self.action_adapter.native_dim, self.initial_gripper)

    def _predict_window(self, contexts: list[VideoContext], actions: Array) -> Array:
        import torch  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        if self._pipe is None:
            raise RuntimeError("el modelo está cerrado")
        semilla = int(self._rng.integers(0, 2**31 - 1))
        acciones = torch.from_numpy(window_actions(contexts, actions)).to(self.device)
        ventanas = [[Image.fromarray(f) for f in c.arrays["frames"]] for c in contexts]
        # Como RLinf: el pipeline corre bajo autocast (bf16). En float32 no hace falta.
        autocast = (
            contextlib.nullcontext()
            if self.dtype == "float32"
            else torch.autocast(
                device_type="cuda" if self.device.startswith("cuda") else "cpu",
                dtype=getattr(torch, self.dtype),
            )
        )
        with autocast:
            salida = self._pipe(
                seed=semilla,
                tiled=False,
                input_image=[v[0] for v in ventanas],
                input_image4=[v[1:] for v in ventanas],
                action=acciones,
                height=NATIVE_SIZE,
                width=NATIVE_SIZE,
                num_frames=CONTEXT_FRAMES + self.spec.native_chunk,
                num_inference_steps=self.num_inference_steps,
                cfg_scale=1.0,
                progress_bar_cmd=lambda x: x,
                batch_size=len(contexts),
            )
        # El pipeline regenera los cuadros de condición; solo salen los nuevos.
        cuadros = np.stack(
            [
                np.stack([np.asarray(img, dtype=np.uint8) for img in salida[b][CONTEXT_FRAMES:]])
                for b in range(len(contexts))
            ]
        )
        return cuadros[:, :, None]  # [B, native_chunk, V=1, H, W, 3]

    def _advance_context(
        self, context: VideoContext, frames: Array, actions: Array
    ) -> VideoContext:
        return advance_context(context, frames, actions)

    # --- Smoke -----------------------------------------------------------------

    def smoke_start(self) -> Observation:
        """El primer cuadro del primer ``traj*.npy`` del checkpoint (los inicios de
        WoVR), para ``--smoke`` sin ambiente. Las cámaras que el modelo no predice
        van en gris y el ``proprio`` en cero."""
        assert self.checkpoint_dir is not None
        imagen, tarea = trajectory_start(self.checkpoint_dir / "dataset")
        lado = self.codec.native_size
        if imagen.shape[:2] != (lado, lado):
            from PIL import Image  # noqa: PLC0415

            imagen = np.asarray(
                Image.fromarray(imagen).resize((lado, lado), Image.Resampling.BILINEAR)
            )
        (camara,) = self.codec.cameras
        canonico = self.codec.canonical_size
        imagenes = {
            c: np.full((3, canonico, canonico), 0.5, np.float32) for c in self.codec.all_cameras
        }
        imagenes[camara] = self.codec.to_canonical(imagen)
        return Observation(
            images=imagenes,
            proprio=np.zeros(self.proprio_dim, dtype=np.float32),
            instruction=tarea or os.path.basename(str(self.checkpoint)),
        )
