"""``VideoWorldModel``: base de los world models de video.

Definida en ``docs/world-model/World Model Architecture.md`` (decisión D6 del
diseño). Es el equivalente de ``GymEnvironment``: aplica **una sola vez** lo que
todo modelo de video necesita, para que ningún adaptador lo repita:

- las acciones llegan en unidades del ambiente y las traduce el
  ``ActionAdapter``;
- cada chunk se parte en ventanas de ``native_chunk`` acciones (la última se
  rellena repitiendo la última acción, y sus cuadros de relleno se descartan),
  encadenando el contexto entre ventanas;
- después de cada cuadro decide el ``SuccessDetector``: con éxito, la secuencia
  se corta ahí (``terminated``), a mitad de chunk o de ventana; al llegar a
  ``max_steps`` acciones se corta igual (``truncated``);
- las secuencias avanzan en lotes de ``max_batch``, y las que terminan salen;
- el ``ObservationCodec`` arma la observación canónica del último cuadro, con
  las cámaras que el modelo no predice (``missing_cameras``) y el ``proprio``
  (``hold`` o ``zeros``: un modelo de video no lo predice);
- el generador aleatorio se re-siembra en cada ``rollout`` con ``seed`` más el
  número de llamada, así una corrida completa es reproducible;
- con un ``recorder``, cada secuencia queda en un video.

Un adaptador implementa ``_load``, ``_encode_context``, ``_predict_window`` y
``_advance_context`` (y ``_unload`` si tiene algo que liberar), y fija ``TYPE``.
Formas: ``V`` es el número de vistas del modelo (las de ``codec.cameras``, en ese
orden) y los cuadros nativos son ``uint8`` HWC.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import numpy as np

from vla_common.types import ActionChunk, Array, Observation, StepResult
from vla_common.world_model import (
    LatentState,
    WorldModel,
    WorldModelSpec,
    check_action_sequences,
    check_step_latents,
)
from vla_wm.actions import ActionAdapter
from vla_wm.observations import MissingCameras, ObservationCodec
from vla_wm.success import SuccessDetector
from vla_wm.video import RolloutRecorder

ProprioMode = Literal["hold", "zeros"]

_CTX = "ctx."
_START_IMAGES = "start_images."
_START_FRAMES = "start_frames"
_START_PROPRIO = "start_proprio"


@dataclass
class VideoContext:
    """Lo que el modelo necesita para seguir prediciendo. Su contenido es propio
    del adaptador; viaja en el latente con el prefijo ``ctx.``."""

    arrays: dict[str, Array] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SequenceState:
    """Estado de una secuencia durante un ``rollout``. No sale del proceso."""

    context: VideoContext
    step: int  # acciones de bajo nivel imaginadas desde el inicio del episodio
    done: bool = False
    last_frame: Array | None = None  # [V, H, W, 3] del último cuadro válido


class VideoWorldModel(WorldModel):
    TYPE: ClassVar[str] = "video"

    def __init__(
        self,
        *,
        action_adapter: ActionAdapter,
        codec: ObservationCodec,
        success: SuccessDetector,
        max_steps: int,
        native_chunk: int,
        max_batch: int = 8,
        missing_cameras: MissingCameras = "hold",
        proprio: ProprioMode = "hold",
        recorder: RolloutRecorder | None = None,
        seed: int = 0,
    ) -> None:
        if max_batch <= 0:
            raise ValueError(f"max_batch debe ser > 0; vale {max_batch}")
        if proprio not in ("hold", "zeros"):
            raise ValueError(f"proprio desconocido: {proprio!r} (hold o zeros)")
        self.action_adapter = action_adapter
        self.codec = codec
        self.success = success
        self.max_batch = max_batch
        self.missing_cameras: MissingCameras = missing_cameras
        self.proprio: ProprioMode = proprio
        self.recorder = recorder
        self._seed = seed
        self._llamadas = 0
        self._rng = np.random.default_rng(seed)
        self._spec = WorldModelSpec(
            action_dim=action_adapter.env_action_dim,
            cameras=codec.output_cameras(missing_cameras),
            max_steps=max_steps,
            native_chunk=native_chunk,
            image_size=codec.canonical_size,
        )
        # Los pesos se cargan al construir, no en el primer pedido: un trabajo
        # lento dentro de un pedido vence el timeout de Core (job 35608 en LIBERO).
        self._load()

    # --- Lo que implementa cada adaptador ----------------------------------

    @abstractmethod
    def _load(self) -> None:
        """Carga pesos y piezas. Se llama una vez, al final del constructor."""

    @abstractmethod
    def _encode_context(self, frames: Array, observation: Observation) -> VideoContext:
        """``frames``: ``[T, V, H, W, 3]`` ``uint8`` del inicio → contexto del modelo."""

    @abstractmethod
    def _predict_window(self, contexts: list[VideoContext], actions: Array) -> Array:
        """``actions``: ``[B, native_chunk, native_dim]`` adaptadas →
        ``[B, native_chunk, V, H, W, 3]`` ``uint8``. Lo aleatorio sale de ``self._rng``."""

    @abstractmethod
    def _advance_context(
        self, context: VideoContext, frames: Array, actions: Array
    ) -> VideoContext:
        """Incorpora al contexto los cuadros válidos (``[n, V, H, W, 3]``) y las
        acciones nativas que los produjeron (``[n, native_dim]``): un modelo como
        Wan condiciona también con las acciones previas."""

    def _unload(self) -> None:
        """Libera lo que cargó ``_load`` (la GPU). Por defecto, nada."""

    # --- Lo que resuelve la base -------------------------------------------

    @property
    def spec(self) -> WorldModelSpec:
        return self._spec

    def smoke_start(self) -> Observation:
        """Inicio para ``vla-wm --smoke``: imágenes grises y ``proprio`` en cero.
        Un adaptador con cuadros de inicio propios lo redefine."""
        lado = self.codec.canonical_size
        return Observation(
            images={c: np.full((3, lado, lado), 0.5, np.float32) for c in self.codec.all_cameras},
            proprio=np.zeros(1, dtype=np.float32),
            instruction="smoke",
        )

    def encode(self, observation: Observation) -> LatentState:
        frames = self.codec.to_native(observation)  # valida las cámaras del modelo
        contexto = self._encode_context(frames[None], observation)
        extras: dict[str, Array] = {f"{_CTX}{k}": v for k, v in contexto.arrays.items()}
        extras[_START_FRAMES] = frames
        extras[_START_PROPRIO] = np.asarray(observation.proprio, dtype=np.float32).copy()
        if self.missing_cameras == "hold":
            for camara in self.codec.missing:
                if camara not in observation.images:
                    raise ValueError(f"falta la cámara {camara!r}, que `hold` repite")
                imagen = np.asarray(observation.images[camara], dtype=np.float32).copy()
                extras[f"{_START_IMAGES}{camara}"] = imagen
        info: dict[str, Any] = {
            "type": self.TYPE,
            "step": 0,
            "instruction": observation.instruction,
            **{f"{_CTX}{k}": v for k, v in contexto.meta.items()},
        }
        return LatentState(values=np.zeros(1, dtype=np.float32), extras=extras, info=info)

    def rollout(
        self, latent: LatentState, action_sequences: list[list[ActionChunk]]
    ) -> list[list[StepResult]]:
        check_action_sequences(action_sequences, self._spec.action_dim)
        if latent.info.get("type") != self.TYPE:
            raise ValueError(f"latente de otro modelo: {latent.info.get('type')!r}")
        llamada = self._llamadas
        self._llamadas += 1
        self._rng = np.random.default_rng(self._seed + llamada)

        instruction = str(latent.info.get("instruction", ""))
        inicio = int(latent.info.get("step", 0))
        estados = [
            SequenceState(context=self._contexto(latent), step=inicio) for _ in action_sequences
        ]
        salida: list[list[StepResult]] = [[] for _ in action_sequences]
        if self.recorder is not None:
            for i in range(len(action_sequences)):
                self.recorder.start(llamada, i, instruction)
                self.recorder.add(i, latent.extras[_START_FRAMES])

        for k in range(max(len(s) for s in action_sequences)):
            vivos = [
                i
                for i, secuencia in enumerate(action_sequences)
                if not estados[i].done and k < len(secuencia)
            ]
            for a in range(0, len(vivos), self.max_batch):
                lote = vivos[a : a + self.max_batch]
                exitos = self._imaginar_chunk(
                    [action_sequences[i][k] for i in lote],
                    [estados[i] for i in lote],
                    lote,
                    instruction,
                )
                for i, exito in zip(lote, exitos, strict=True):
                    paso = self._paso(estados[i], exito, latent)
                    salida[i].append(paso)
                    if paso.terminated or paso.truncated:
                        estados[i].done = True
                        if self.recorder is not None:
                            self.recorder.finish(i, "success" if exito else "truncated")
        if self.recorder is not None:
            for i, estado in enumerate(estados):
                if not estado.done:
                    self.recorder.finish(i, "open")
        return salida

    def rollout_step(
        self, latents: list[LatentState], chunks: list[ActionChunk]
    ) -> list[tuple[StepResult, LatentState]]:
        """Un chunk desde cada latente, en lotes de ``max_batch`` (por instrucción,
        porque el ``SuccessDetector`` la recibe por lote). El latente devuelto
        guarda el contexto avanzado, el contador de pasos y lo del inicio
        (cámaras ``hold`` y ``proprio``), así que encadenar pasos equivale a
        ``rollout`` salvo por el ruido del modelo. No graba video (``recorder``):
        el lazo cerrado no tiene una secuencia por llamada."""
        check_step_latents(latents, chunks, self._spec.action_dim)
        for latent in latents:
            if latent.info.get("type") != self.TYPE:
                raise ValueError(f"latente de otro modelo: {latent.info.get('type')!r}")
        llamada = self._llamadas
        self._llamadas += 1
        self._rng = np.random.default_rng(self._seed + llamada)

        estados = [
            SequenceState(context=self._contexto(lat), step=int(lat.info.get("step", 0)))
            for lat in latents
        ]
        exitos = [False] * len(latents)
        por_instruccion: dict[str, list[int]] = {}
        for i, latent in enumerate(latents):
            por_instruccion.setdefault(str(latent.info.get("instruction", "")), []).append(i)
        for instruccion, indices in por_instruccion.items():
            for a in range(0, len(indices), self.max_batch):
                lote = indices[a : a + self.max_batch]
                resultado = self._imaginar_chunk(
                    [chunks[i] for i in lote],
                    [estados[i] for i in lote],
                    lote,
                    instruccion,
                    record=False,
                )
                for i, exito in zip(lote, resultado, strict=True):
                    exitos[i] = exito
        salida: list[tuple[StepResult, LatentState]] = []
        for latent, estado, exito in zip(latents, estados, exitos, strict=True):
            paso = self._paso(estado, exito, latent)
            salida.append((paso, self._latente_siguiente(latent, estado, paso)))
        return salida

    def close(self) -> None:
        if self.recorder is not None:
            self.recorder.close()
        self._unload()

    def _latente_siguiente(
        self, latent: LatentState, estado: SequenceState, paso: StepResult
    ) -> LatentState:
        extras: dict[str, Array] = {
            k: v for k, v in latent.extras.items() if not k.startswith(_CTX)
        }
        extras.update({f"{_CTX}{k}": v for k, v in estado.context.arrays.items()})
        info: dict[str, Any] = {k: v for k, v in latent.info.items() if not k.startswith(_CTX)}
        info.update({f"{_CTX}{k}": v for k, v in estado.context.meta.items()})
        info["step"] = estado.step
        info["done"] = bool(paso.terminated or paso.truncated)
        return LatentState(values=latent.values.copy(), extras=extras, info=info)

    # --- Interno -------------------------------------------------------------

    def _contexto(self, latent: LatentState) -> VideoContext:
        return VideoContext(
            arrays={
                k[len(_CTX) :]: np.array(v, copy=True)
                for k, v in latent.extras.items()
                if k.startswith(_CTX)
            },
            meta={k[len(_CTX) :]: v for k, v in latent.info.items() if k.startswith(_CTX)},
        )

    def _imaginar_chunk(
        self,
        chunks: list[ActionChunk],
        estados: list[SequenceState],
        indices: list[int],
        instruction: str,
        record: bool = True,
    ) -> list[bool]:
        """Avanza un chunk de cada secuencia del lote; devuelve si cada una tuvo éxito."""
        ancho = self._spec.native_chunk
        acciones = [self.action_adapter.to_native(c) for c in chunks]
        acolchadas = []
        for a in acciones:
            sobran = (-len(a)) % ancho
            acolchadas.append(np.concatenate([a, np.repeat(a[-1:], sobran, axis=0)]))
        exito = [False] * len(chunks)
        cortado = [False] * len(chunks)
        ventana = 0
        while True:
            activos = [
                j
                for j in range(len(chunks))
                if not cortado[j] and ventana * ancho < len(acciones[j])
            ]
            if not activos:
                return exito
            entrada = np.stack(
                [acolchadas[j][ventana * ancho : (ventana + 1) * ancho] for j in activos]
            )
            cuadros = np.asarray(
                self._predict_window([estados[j].context for j in activos], entrada)
            )
            if cuadros.shape[:2] != (len(activos), ancho) or cuadros.dtype != np.uint8:
                raise ValueError(
                    f"_predict_window devolvió {cuadros.shape} {cuadros.dtype}; se esperaba "
                    f"({len(activos)}, {ancho}, V, H, W, 3) uint8"
                )
            planos = cuadros.reshape(len(activos) * ancho, *cuadros.shape[2:])
            probabilidades = self.success.probability(planos, [instruction] * len(planos))
            exitosos = (probabilidades >= self.success.threshold).reshape(len(activos), ancho)
            for b, j in enumerate(activos):
                estado = estados[j]
                validos = min(ancho, len(acciones[j]) - ventana * ancho)
                usados = 0
                for f in range(validos):
                    estado.step += 1
                    usados += 1
                    if record and self.recorder is not None:
                        self.recorder.add(indices[j], cuadros[b, f])
                    if exitosos[b, f]:
                        exito[j] = cortado[j] = True
                        break
                    if estado.step >= self._spec.max_steps:
                        cortado[j] = True
                        break
                inicio_ventana = ventana * ancho
                estado.context = self._advance_context(
                    estado.context,
                    cuadros[b, :usados],
                    acolchadas[j][inicio_ventana : inicio_ventana + usados],
                )
                estado.last_frame = cuadros[b, usados - 1]
            ventana += 1

    def _paso(self, estado: SequenceState, exito: bool, latent: LatentState) -> StepResult:
        assert estado.last_frame is not None
        inicio_imagenes = {
            k[len(_START_IMAGES) :]: v
            for k, v in latent.extras.items()
            if k.startswith(_START_IMAGES)
        }
        proprio_inicial = np.asarray(latent.extras[_START_PROPRIO], dtype=np.float32)
        proprio = (
            proprio_inicial.copy() if self.proprio == "hold" else np.zeros_like(proprio_inicial)
        )
        truncated = not exito and estado.step >= self._spec.max_steps
        return StepResult(
            observation=Observation(
                images=self.codec.to_images(
                    estado.last_frame, inicio_imagenes, self.missing_cameras
                ),
                proprio=proprio,
                instruction=str(latent.info.get("instruction", "")),
            ),
            reward=None,  # la agrega Core
            terminated=exito,
            truncated=truncated,
            info={
                "success": exito,
                "wm_steps": estado.step,
                "proprio_predicted": False,
                "predicted_cameras": list(self.codec.cameras),
            },
        )
