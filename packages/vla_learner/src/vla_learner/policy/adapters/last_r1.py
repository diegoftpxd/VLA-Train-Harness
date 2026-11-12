"""``LastR1Policy``: adaptador de **LaST-R1** a ``VLAPolicy``.

LaST-R1 (arXiv 2604.28192) es una VLA sobre Qwen3-VL-4B que **razona en un espacio
latente** antes de actuar: genera de forma autorregresiva hasta 8 vectores
latentes (el estado oculto de un paso entra como embedding del siguiente, al
estilo Coconut), elige dónde cortar ese razonamiento (2, 4, 6 u 8 latentes) y
decodifica en paralelo un chunk de 8 acciones de 7 dimensiones como 56 tokens de
256 bins. Diseño completo en ``docs/learner/LaST-R1 Implementation Plan.md``.

**Capacidades: ``LOG_PROB``, ``ENTROPY`` y ``VALUE``.** Es el primer adaptador real
que sirve para GRPO y PPO. La log-prob de un chunk combina las tres partes
estocásticas de LAPO (el algoritmo del paper)::

    log π = Σ_j log p(token_j)                 # 56 tokens de acción, con temperatura
          + log p(grupo de corte)              # softmax entre los 4 grupos
          − Σ_activos ‖z_old − z_θ‖² / 2σ²     # latentes (gaussiana isotrópica)

En el rollout el término latente vale 0 (``z_old = z_θ``), así que
``exp(logπ_θ − logπ_old)`` reproduce exactamente ``r^a · r^end · r^z`` de LAPO.

**``extras`` es obligatorio para evaluar.** Las acciones reales no determinan la
muestra: el gripper se binariza, los bins 0 y 1 colapsan y el grupo de corte no
deja rastro en la acción. Por eso ``act`` guarda los tokens, los latentes y el
grupo en ``extras``, y ``evaluate_actions`` los exige (``LOG_PROB_NEEDS_EXTRAS``;
ver POL-09 en ``Test Learners.md``).

**Contrato del modelo envuelto** (``LastR1Model``): lo cumplen el Qwen real
(``vla_learner.policy.adapters.last_r1_qwen``, extra ``last_r1``) y el doble
diminuto de los tests (``vla_learner.testing.fake_last_r1``). Todo lo específico
de ``transformers`` queda allá; este módulo solo usa ``torch``.
"""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vla_common import Observation
from vla_learner.policy.interfaces import Capability, ObservationProcessor, VLAPolicy
from vla_learner.types import ActionEvaluation, LossOutput, ModelInput, PolicyOutput

ADAPTER_FILE = "last_r1_adapter.json"
STATS_FILE = "last_r1_stats.json"
MODEL_STATE_FILE = "last_r1_model.pt"

# Cámara canónica que LaST-R1 ve: la ``agentview`` de LIBERO (configs/env/libero.yaml).
DEFAULT_CAMERA = "observation.images.base_0_rgb"


# --- Contrato del modelo envuelto ---------------------------------------------


@dataclass
class LatentRollout:
    """Lo que devuelve ``LastR1Model.latent_rollout`` (sin gradiente).

    - ``latents``: ``[B, G·K, D]``, el embedding que entró en cada ranura latente.
    - ``end_logits``: ``[B, G]``, logit de ``<latent_end>`` al final de cada grupo.
    - ``end_vocab_logprob``: ``[B, G]``, log-prob de ``<latent_end>`` sobre todo el
      vocabulario (la usa la regla determinista ``first`` del original).
    - ``end_hidden``: ``[B, G, D]``, estado oculto en cada ``<latent_end>`` (valor).
    - ``state``: lo que el modelo necesite para decodificar acciones (caché KV).
    """

    latents: Tensor
    end_logits: Tensor
    end_vocab_logprob: Tensor
    end_hidden: Tensor
    state: Any = None


@dataclass
class TeacherForced:
    """Salida de ``LastR1Model.teacher_forced`` (con gradiente).

    - ``latent_pred``: ``[B, G·K, D]``, la predicción z_θ de cada ranura latente
      (el estado oculto de la posición anterior, con los ``z_old`` como entrada).
    - ``end_logits``: ``[B, G]``; ``action_logits``: ``[B, H·A, bins]``;
      ``end_hidden``: ``[B, G, D]``.
    """

    latent_pred: Tensor
    end_logits: Tensor
    action_logits: Tensor
    end_hidden: Tensor


class LastR1Model(Protocol):
    """Lo que ``LastR1Policy`` le pide a ``self.model``.

    Formas: ``G`` grupos de corte (4), ``K`` latentes por grupo (2), ``H`` acciones
    por chunk (8), ``A`` dimensiones por acción (7), ``bins`` (256), ``D`` el
    ``hidden_size``. Los tensores de ``cond`` los arma ``LastR1Processor`` y ya
    están en el device del modelo.
    """

    hidden_size: int
    num_groups: int
    latents_per_group: int
    chunk_size: int
    action_dim: int
    bins: int

    def parameters(self, recurse: bool = True) -> Any: ...

    def latent_rollout(self, cond: dict[str, Tensor]) -> LatentRollout: ...

    def action_logits(
        self, cond: dict[str, Tensor], rollout: LatentRollout, group: Tensor
    ) -> Tensor:
        """Pasada final con los grupos posteriores a ``group`` enmascarados →
        ``[B, H·A, bins]``."""
        ...

    def teacher_forced(
        self, cond: dict[str, Tensor], latents: Tensor, group: Tensor
    ) -> TeacherForced: ...

    def value(self, end_hidden: Tensor) -> Tensor:
        """``[B, D]`` → ``[B]``."""
        ...

    def config_dict(self) -> dict[str, Any]:
        """Lo necesario para reconstruirlo en ``from_pretrained``."""
        ...


# --- Tokenizador de acciones (port del ``ActionTokenizer`` del original) -----


class LastR1ActionTokenizer:
    """Acciones normalizadas en ``[-1, 1]`` ↔ índices de bin ``k ∈ [0, bins)``.

    Reproduce ``verl/workers/actor/action_tokenizer.py`` de LaST-R1 expresado en
    índices relativos a ``<action_0>`` (el token real es ``action_0_id + k``):

    - decodificar: ``k → bin_centers[clip(bins − 1 − k, 0, bins − 2)]``. Los bins 0
      y 1 dan el mismo valor (recorte documentado del original).
    - codificar: ``k = bins − digitize(clip(x, −1, 1), linspace(−1, 1, bins))``.
    """

    def __init__(self, bins: int = 256) -> None:
        self.bins = bins
        self.edges = np.linspace(-1.0, 1.0, bins)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2.0

    def decode(self, tokens: Tensor) -> Tensor:
        indice = (self.bins - 1 - tokens).clamp(0, self.bins - 2)
        centros = torch.as_tensor(self.centers, dtype=torch.float32, device=tokens.device)
        return centros[indice]

    def encode(self, values: Tensor) -> Tensor:
        x = values.detach().clamp(-1.0, 1.0).cpu().numpy()
        discretos = np.digitize(x, self.edges)
        return torch.as_tensor(self.bins - discretos, dtype=torch.long, device=values.device)


# --- Estadísticas de acción -----------------------------------------------------


@dataclass
class LastR1Stats:
    """Estadísticas ``q01``/``q99`` y máscara de ``statistics.json`` del checkpoint.

    Las dimensiones con ``mask=False`` (el gripper) no se desnormalizan: quedan en
    0/1 y se pasan a la convención de ``vla-env`` con ``gripper_to_env``.
    """

    q01: np.ndarray
    q99: np.ndarray
    mask: np.ndarray

    @classmethod
    def from_statistics_json(cls, path: Path, key: str = "libero") -> LastR1Stats:
        datos = json.loads(Path(path).read_text())
        if key not in datos:
            raise ValueError(
                f"{path} no tiene la clave {key!r} (disponibles: {sorted(datos)}). "
                "Elegila con `policy.unnorm_key`."
            )
        accion = datos[key]["action"]
        return cls(
            q01=np.asarray(accion["q01"], dtype=np.float32),
            q99=np.asarray(accion["q99"], dtype=np.float32),
            mask=np.asarray(accion["mask"], dtype=bool),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"q01": self.q01.tolist(), "q99": self.q99.tolist(), "mask": self.mask.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LastR1Stats:
        return cls(
            q01=np.asarray(data["q01"], dtype=np.float32),
            q99=np.asarray(data["q99"], dtype=np.float32),
            mask=np.asarray(data["mask"], dtype=bool),
        )


# --- Procesador -----------------------------------------------------------------

# Codificador de prompt: (imágenes uint8 HWC, instrucciones) → tensores con
# dimensión de batch primero. El real usa el ``AutoProcessor`` de Qwen
# (``last_r1_qwen.QwenPromptEncoder``); el de los tests hashea la instrucción.
PromptEncoder = Callable[[list[np.ndarray], list[str]], dict[str, Tensor]]


def hashed_prompt_encoder(
    vocab: int = 64, max_len: int = 12
) -> Callable[[list[np.ndarray], list[str]], dict[str, Tensor]]:
    """Codificador mínimo para los tests: píxeles ``float`` y la instrucción como
    ids por palabra (hash estable), rellenados a la izquierda como en el original."""

    def codificar(images: list[np.ndarray], instructions: list[str]) -> dict[str, Tensor]:
        ids = torch.zeros(len(instructions), max_len, dtype=torch.long)
        mascara = torch.zeros(len(instructions), max_len, dtype=torch.long)
        for i, texto in enumerate(instructions):
            palabras = texto.split()[-max_len:]
            valores = [1 + sum(map(ord, p)) % (vocab - 1) for p in palabras]
            if valores:
                ids[i, max_len - len(valores) :] = torch.tensor(valores)
                mascara[i, max_len - len(valores) :] = 1
        pixels = torch.stack(
            [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1) for im in images]
        ).float()
        return {"input_ids": ids, "attention_mask": mascara, "pixels": pixels / 255.0}

    return codificar


class LastR1Processor(ObservationProcessor):
    """Observaciones → ``ModelInput`` para LaST-R1.

    Replica el preprocesado de ``rob_rollout.process_input``: solo la cámara
    ``agentview`` (canónica ``observation.images.base_0_rgb``), **sin rotar** (``vla-env``
    ya la entrega rotada 180°, igual que ``get_libero_image``), recorte central del
    ``crop_scale`` (0,9) y resize de vuelta a ``image_size`` (256). Sin
    propiocepción (``use_proprio=False`` en el original). El prompt lo arma el
    ``encoder`` inyectado.
    """

    def __init__(
        self,
        camera: str = DEFAULT_CAMERA,
        *,
        image_size: int = 256,
        crop_scale: float = 0.9,
        encoder: PromptEncoder | None = None,
    ) -> None:
        self._camera = camera
        self._image_size = image_size
        self._crop_scale = crop_scale
        self._encoder = encoder or hashed_prompt_encoder()

    @property
    def required_cameras(self) -> list[str]:
        return [self._camera]

    @property
    def camera(self) -> str:
        return self._camera

    @property
    def image_size(self) -> int:
        return self._image_size

    @property
    def crop_scale(self) -> float:
        return self._crop_scale

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Imagen canónica ``float32`` CHW en ``[0, 1]`` → ``uint8`` HWC recortada."""
        tensor = torch.as_tensor(np.asarray(image, dtype=np.float32))
        if tensor.ndim != 3 or tensor.shape[0] != 3:
            raise ValueError(f"se esperaba una imagen CHW de 3 canales; vino {tuple(tensor.shape)}")
        _, alto, ancho = tensor.shape
        h = int(round(alto * self._crop_scale))
        w = int(round(ancho * self._crop_scale))
        arriba = (alto - h) // 2
        izquierda = (ancho - w) // 2
        recorte = tensor[:, arriba : arriba + h, izquierda : izquierda + w]
        redimensionada = F.interpolate(
            recorte.unsqueeze(0),
            size=(self._image_size, self._image_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        uint8 = (redimensionada.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        return uint8.permute(1, 2, 0).numpy()

    def __call__(self, observations: list[Observation]) -> ModelInput:
        imagenes: list[np.ndarray] = []
        for obs in observations:
            if self._camera not in obs.images:
                raise ValueError(
                    f"Falta la cámara requerida {self._camera!r} en la observación "
                    f"(disponibles: {sorted(obs.images)})."
                )
            imagenes.append(self.preprocess_image(obs.images[self._camera]))
        tensors = self._encoder(imagenes, [obs.instruction for obs in observations])
        return ModelInput(tensors=tensors, batch_size=len(observations))


# --- Política ---------------------------------------------------------------------


class LastR1Policy(VLAPolicy):
    """Adaptador de LaST-R1 a ``VLAPolicy`` (ver el módulo para el contexto)."""

    # La log-prob depende de ``extras`` (tokens, latentes y grupo): sin ellos no se
    # puede reconstruir la muestra desde la acción ejecutada (POL-09).
    LOG_PROB_NEEDS_EXTRAS = True

    model: Any
    # Buffers (se registran en ``__init__``; viajan en el ``state_dict``).
    q01: Tensor
    q99: Tensor
    norm_mask: Tensor

    def __init__(
        self,
        model: nn.Module,
        processor: LastR1Processor,
        stats: LastR1Stats,
        *,
        temperature: float = 1.6,
        sigma_latent: float = 10.0,
        end_threshold: float = 0.99,
        gripper_threshold: float = 0.5,
        source: str | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.processor = processor
        if temperature <= 0:
            raise ValueError(f"temperature debe ser > 0; vale {temperature}")
        if sigma_latent <= 0:
            raise ValueError(f"sigma_latent debe ser > 0; vale {sigma_latent}")
        self.temperature = float(temperature)
        self.sigma_latent = float(sigma_latent)
        self.end_threshold = float(end_threshold)
        self.gripper_threshold = float(gripper_threshold)
        self.source = source
        self.stats = stats
        if len(stats.q01) != self.action_dim:
            raise ValueError(
                f"las estadísticas tienen {len(stats.q01)} dims; el modelo, {self.action_dim}"
            )
        self.register_buffer("q01", torch.as_tensor(stats.q01, dtype=torch.float32))
        self.register_buffer("q99", torch.as_tensor(stats.q99, dtype=torch.float32))
        self.register_buffer("norm_mask", torch.as_tensor(stats.mask, dtype=torch.bool))
        self.tokenizer = LastR1ActionTokenizer(int(self.model.bins))

    # -- Propiedades -------------------------------------------------------------

    @property
    def last_processor(self) -> LastR1Processor:
        """El procesador con su tipo concreto (cámara, tamaño y recorte)."""
        assert isinstance(self.processor, LastR1Processor)
        return self.processor

    @property
    def capabilities(self) -> set[Capability]:
        return {Capability.LOG_PROB, Capability.ENTROPY, Capability.VALUE}

    @property
    def chunk_size(self) -> int:
        return int(self.model.chunk_size)

    @property
    def action_dim(self) -> int:
        return int(self.model.action_dim)

    @property
    def num_groups(self) -> int:
        return int(self.model.num_groups)

    @property
    def latents_per_group(self) -> int:
        return int(self.model.latents_per_group)

    @property
    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    # -- Ajuste parcial ----------------------------------------------------------

    def freeze_except(self, trainable: list[str]) -> None:
        """Congela todo salvo los parámetros cuyo nombre contenga un patrón de
        ``trainable`` (p. ej. ``["lora_", "value_head"]``). Lanza ``ValueError`` si
        ninguno coincide. Misma mecánica que ``Pi0Policy.freeze_except``."""
        coincide = False
        for nombre, parametro in self.model.named_parameters():
            entrenar = any(patron in nombre for patron in trainable)
            parametro.requires_grad_(entrenar)
            coincide = coincide or entrenar
        if not coincide:
            raise ValueError(f"Ningún parámetro coincide con trainable={trainable!r}")

    # -- Acciones: normalizadas ↔ reales -----------------------------------------

    def tokens_to_actions(self, tokens: Tensor) -> Tensor:
        """Índices de bin ``[B, H·A]`` → acciones reales ``[B, H, A]``."""
        normalizadas = self.tokenizer.decode(tokens).reshape(
            tokens.shape[0], self.chunk_size, self.action_dim
        )
        # Gripper (dims sin desnormalizar): binarizado como en el original.
        binarias = (normalizadas >= self.gripper_threshold).float()
        q01 = self.q01.to(normalizadas.device)
        q99 = self.q99.to(normalizadas.device)
        mascara = self.norm_mask.to(normalizadas.device)
        reales = 0.5 * (normalizadas + 1.0) * (q99 - q01) + q01
        acciones = torch.where(mascara, reales, binarias)
        # Gripper a la convención de vla-env (−1 abierto, +1 cerrado): el original
        # mapea 0 → +1 y 1 → −1 (normalize_gripper_action + invert_gripper_action).
        return torch.where(mascara, acciones, 1.0 - 2.0 * acciones)

    def actions_to_tokens(self, actions: Tensor) -> Tensor:
        """Acciones reales ``[B, H, A]`` → índices de bin ``[B, H·A]`` (para BC)."""
        q01 = self.q01.to(actions.device)
        q99 = self.q99.to(actions.device)
        mascara = self.norm_mask.to(actions.device)
        rango = torch.where(q99 > q01, q99 - q01, torch.ones_like(q99))
        normalizadas = 2.0 * (actions - q01) / rango - 1.0
        # Gripper: −1 (abierto) → 1, +1 (cerrado) → 0, que el tokenizer pone en un bin.
        gripper = (1.0 - actions) / 2.0
        normalizadas = torch.where(mascara, normalizadas, gripper)
        return self.tokenizer.encode(normalizadas).reshape(actions.shape[0], -1)

    # -- Interno -----------------------------------------------------------------

    def _move(self, inputs: ModelInput) -> dict[str, Tensor]:
        return {k: v.to(self._device) for k, v in inputs.tensors.items()}

    def _active_mask(self, group: Tensor) -> Tensor:
        """``[B]`` grupo elegido → ``[B, G·K]`` ranuras latentes activas."""
        total = self.num_groups * self.latents_per_group
        posiciones = torch.arange(total, device=group.device)
        return posiciones.unsqueeze(0) < (group.unsqueeze(1) + 1) * self.latents_per_group

    def _deterministic_group(self, end_vocab_logprob: Tensor, end_logits: Tensor) -> Tensor:
        """Regla ``first`` del original: el primer grupo con p(<latent_end>) ≥ 0,99
        sobre el vocabulario; si ninguno llega, el de mayor logit."""
        supera = end_vocab_logprob >= math.log(self.end_threshold)
        primero = torch.where(
            supera.any(dim=1),
            supera.float().argmax(dim=1),
            end_logits.argmax(dim=1),
        )
        return primero.long()

    def _sample_group(self, end_logits: Tensor) -> Tensor:
        probabilidades = torch.softmax(end_logits.float() / self.temperature, dim=-1)
        return torch.multinomial(probabilidades, 1).squeeze(1)

    def _sample_tokens(self, logits: Tensor, deterministic: bool) -> Tensor:
        if deterministic:
            return logits.argmax(dim=-1)
        probabilidades = torch.softmax(logits.float() / self.temperature, dim=-1)
        planas = probabilidades.reshape(-1, probabilidades.shape[-1])
        return torch.multinomial(planas, 1).reshape(logits.shape[:-1])

    def _log_probs(
        self,
        action_logits: Tensor,
        tokens: Tensor,
        end_logits: Tensor,
        group: Tensor,
        latent_old: Tensor | None,
        latent_pred: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Devuelve (log π conjunta, log p(tokens), log p(grupo)), en float32."""
        logp_tokens_todos = F.log_softmax(action_logits.float() / self.temperature, dim=-1)
        logp_tokens = logp_tokens_todos.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).sum(-1)
        logp_grupos = F.log_softmax(end_logits.float() / self.temperature, dim=-1)
        logp_grupo = logp_grupos.gather(-1, group.unsqueeze(-1)).squeeze(-1)
        total = logp_tokens + logp_grupo
        if latent_old is not None and latent_pred is not None:
            activos = self._active_mask(group).float()
            distancia = ((latent_old.float() - latent_pred.float()) ** 2).sum(-1)
            total = total - (distancia * activos).sum(-1) / (2.0 * self.sigma_latent**2)
        return total, logp_tokens, logp_grupo

    def _entropy(self, action_logits: Tensor, end_logits: Tensor) -> Tensor:
        logp = F.log_softmax(action_logits.float() / self.temperature, dim=-1)
        h_tokens = -(logp.exp() * logp).sum(-1).sum(-1)
        logp_g = F.log_softmax(end_logits.float() / self.temperature, dim=-1)
        h_grupo = -(logp_g.exp() * logp_g).sum(-1)
        return h_tokens + h_grupo

    # -- Interfaz VLAPolicy -----------------------------------------------------

    def act(self, inputs: ModelInput, deterministic: bool = False) -> PolicyOutput:
        with torch.no_grad():
            cond = self._move(inputs)
            rollout = self.model.latent_rollout(cond)
            if deterministic:
                grupo = self._deterministic_group(rollout.end_vocab_logprob, rollout.end_logits)
            else:
                grupo = self._sample_group(rollout.end_logits)
            logits = self.model.action_logits(cond, rollout, grupo)
            tokens = self._sample_tokens(logits, deterministic)
            log_probs, _, _ = self._log_probs(logits, tokens, rollout.end_logits, grupo, None, None)
            indices = torch.arange(grupo.shape[0], device=grupo.device)
            valores = self.model.value(rollout.end_hidden[indices, grupo]).float()
            acciones = self.tokens_to_actions(tokens)
        extras = {
            "action_tokens": tokens.long(),
            "latents": rollout.latents.detach(),
            "latent_group": grupo.long(),
        }
        return PolicyOutput(actions=acciones, log_probs=log_probs, values=valores, extras=extras)

    def evaluate_actions(
        self,
        inputs: ModelInput,
        actions: Tensor,
        extras: dict[str, Tensor] | None = None,
    ) -> ActionEvaluation:
        if not extras or not {"action_tokens", "latents", "latent_group"} <= set(extras):
            raise ValueError(
                "LastR1Policy.evaluate_actions necesita los extras de act (action_tokens, "
                "latents, latent_group): la acción ejecutada no determina la muestra."
            )
        cond = self._move(inputs)
        tokens = extras["action_tokens"].to(self._device).long()
        latentes = extras["latents"].to(self._device)
        grupo = extras["latent_group"].to(self._device).long()
        salida = self.model.teacher_forced(cond, latentes, grupo)
        log_probs, _, _ = self._log_probs(
            salida.action_logits, tokens, salida.end_logits, grupo, latentes, salida.latent_pred
        )
        indices = torch.arange(grupo.shape[0], device=grupo.device)
        valores = self.model.value(salida.end_hidden[indices, grupo]).float()
        entropia = self._entropy(salida.action_logits, salida.end_logits)
        return ActionEvaluation(log_probs=log_probs, entropy=entropia, values=valores)

    def imitation_loss(self, inputs: ModelInput, actions: Tensor) -> LossOutput:
        """SFT solo de acciones: cross-entropy sobre los tokens, con los latentes que
        genera el propio modelo (sin gradiente) y su corte determinista. La
        supervisión de latentes contra DINOv3 del warmup original no se reproduce."""
        cond = self._move(inputs)
        with torch.no_grad():
            rollout = self.model.latent_rollout(cond)
            grupo = self._deterministic_group(rollout.end_vocab_logprob, rollout.end_logits)
        salida = self.model.teacher_forced(cond, rollout.latents, grupo)
        objetivo = self.actions_to_tokens(actions.to(self._device).float())
        logits = salida.action_logits.float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), objetivo.reshape(-1))
        exactitud = (logits.argmax(-1) == objetivo).float().mean()
        return LossOutput(
            loss=loss, metrics={"token_ce": float(loss.detach()), "token_acc": float(exactitud)}
        )

    # -- Persistencia -------------------------------------------------------------

    def save_pretrained(self, directory: Path) -> None:
        """Guarda la config del adaptador, las estadísticas y el estado del modelo.

        El modelo decide qué estado guarda (``config_dict``/``trainable_state``): el
        doble de prueba guarda todo; el Qwen real, solo LoRA y la cabeza de valor, y
        recarga la base desde ``source``.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "adapter": "last_r1",
            "camera": self.last_processor.camera,
            "image_size": self.last_processor.image_size,
            "crop_scale": self.last_processor.crop_scale,
            "temperature": self.temperature,
            "sigma_latent": self.sigma_latent,
            "end_threshold": self.end_threshold,
            "gripper_threshold": self.gripper_threshold,
            "source": self.source,
            "model": self.model.config_dict(),
        }
        (directory / ADAPTER_FILE).write_text(json.dumps(meta, indent=2))
        (directory / STATS_FILE).write_text(json.dumps(self.stats.to_dict(), indent=2))
        estado = getattr(self.model, "trainable_state", None)
        torch.save(
            estado() if callable(estado) else self.model.state_dict(), directory / MODEL_STATE_FILE
        )

    @classmethod
    def from_pretrained(cls, directory: str | Path, **overrides: Any) -> LastR1Policy:
        """Carga un checkpoint guardado por ``save_pretrained`` o, si ``directory``
        no tiene ``last_r1_adapter.json``, un checkpoint **original** de LaST-R1
        (id de HF o ruta con ``statistics.json``) con el Qwen real (extra ``last_r1``).
        """
        directory = Path(directory)
        if (directory / ADAPTER_FILE).exists():
            return cls._from_saved(directory, **overrides)
        from vla_learner.policy.adapters.last_r1_qwen import (  # noqa: PLC0415
            load_original_last_r1,
        )

        return load_original_last_r1(str(directory), **overrides)

    @classmethod
    def _from_saved(cls, directory: Path, **overrides: Any) -> LastR1Policy:
        meta = json.loads((directory / ADAPTER_FILE).read_text())
        stats = LastR1Stats.from_dict(json.loads((directory / STATS_FILE).read_text()))
        config_modelo = dict(meta["model"])
        modulo = importlib.import_module(config_modelo.pop("module"))
        clase = getattr(modulo, config_modelo.pop("class"))
        model, encoder = clase.from_config_dict(config_modelo)
        estado = torch.load(directory / MODEL_STATE_FILE, map_location="cpu", weights_only=True)
        cargar = getattr(model, "load_trainable_state", None)
        if callable(cargar):
            cargar(estado)
        else:
            model.load_state_dict(estado)
        processor = LastR1Processor(
            meta["camera"],
            image_size=meta["image_size"],
            crop_scale=meta["crop_scale"],
            encoder=encoder,
        )
        opciones = {
            "temperature": meta["temperature"],
            "sigma_latent": meta["sigma_latent"],
            "end_threshold": meta["end_threshold"],
            "gripper_threshold": meta["gripper_threshold"],
            "source": meta.get("source"),
        }
        opciones.update(overrides)
        return cls(model, processor, stats, **opciones)
