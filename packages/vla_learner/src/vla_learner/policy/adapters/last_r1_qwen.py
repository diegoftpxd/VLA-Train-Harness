"""LaST-R1 real: Qwen3-VL-4B de ``transformers`` (PyPI) al contrato ``LastR1Model``.

Necesita el extra ``last_r1`` y corre en su propio venv::

    UV_PROJECT_ENVIRONMENT=.venv-last uv sync --package vla-learner --extra last_r1

Port de la inferencia y del *teacher forcing* de LaST-R1 (``rob_rollout.py``,
``dp_rob.py`` y su fork de ``modeling_qwen3_vl.py``) **sin** el fork de
``transformers``: armamos nosotros los ``inputs_embeds`` (el embedding de cada
ranura latente es un estado oculto), la máscara 4D y las posiciones de rope.

Secuencia (por fila, con el prompt rellenado a la izquierda hasta ``P``)::

    [prompt (P)] [<latent_start>] [z z <latent_end>] × G [0 … 0 (H·A)]

- Posiciones: las del prompt salen de ``get_rope_index`` (rope 3D de Qwen3-VL con
  la imagen); desde ``<latent_start>`` siguen de a uno, como el ``cache_position +
  rope_deltas`` del rollout original. Son las mismas en ``act`` y en la
  evaluación, aun con grupos enmascarados.
- Máscara: causal, sin las claves de relleno; las consultas de acción tampoco ven
  las ranuras de los grupos posteriores al corte (``full_attention`` del original).
- Sin caché KV: cada paso latente recalcula la secuencia (≤ 177 tokens). Es más
  simple, compatible con gradient checkpointing y deja ``act`` y
  ``evaluate_actions`` con exactamente el mismo cómputo. Si hiciera falta
  velocidad, el caché es una optimización local a este archivo.
- ``lm_head`` se aplica solo a las filas que hacen falta (los 256 bins y
  ``<latent_end>``), no a todo el vocabulario.

Verificación con pesos: LAST-H01…H03 (``heavy``) en
``packages/vla_learner/tests/test_last_r1_heavy.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from vla_learner.policy.adapters.last_r1 import (
    DEFAULT_CAMERA,
    LastR1Policy,
    LastR1Processor,
    LastR1Stats,
    LatentRollout,
    TeacherForced,
)

INSTALL = (
    "LaST-R1 necesita el extra `last_r1`: "
    "UV_PROJECT_ENVIRONMENT=.venv-last uv sync --package vla-learner --extra last_r1"
)

# Hiperparámetros fijos del checkpoint publicado (run_libero_rl_training.sh).
MAX_PROMPT_LENGTH = 95
NUM_GROUPS = 4
LATENTS_PER_GROUP = 2
CHUNK_SIZE = 8
ACTION_DIM = 7
BINS = 256
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def resolve_checkpoint(source: str) -> Path:
    """Ruta local de un checkpoint original. Acepta una carpeta local o
    ``<org>/<repo>[/<subcarpeta>…]`` de Hugging Face (los pesos de LaST-R1 viven en
    subcarpetas de ``chenhao01/LaST-R1``) y baja solo esa subcarpeta."""
    ruta = Path(source).expanduser()
    if ruta.is_dir():
        return ruta
    partes = source.strip("/").split("/")
    if len(partes) < 2 or ruta.is_absolute() or source.startswith("."):
        raise FileNotFoundError(f"no existe el checkpoint {source!r}")
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    repo = "/".join(partes[:2])
    sub = "/".join(partes[2:])
    patron = [f"{sub}/*"] if sub else None
    base = Path(snapshot_download(repo_id=repo, allow_patterns=patron))
    return base / sub if sub else base


class _ValueHead(nn.Module):
    """MLP 2560 → 512 → 256 → 128 → 1 (ReLU), como ``ValueHead`` del original."""

    def __init__(self, dim: int, hidden: tuple[int, ...] = (512, 256, 128)) -> None:
        super().__init__()
        capas: list[nn.Module] = []
        entrada = dim
        for salida in hidden:
            capas += [nn.Linear(entrada, salida), nn.ReLU()]
            entrada = salida
        capas.append(nn.Linear(entrada, 1))
        self.net = nn.Sequential(*capas)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x.float()).squeeze(-1)

    def load_original(self, state: dict[str, Tensor]) -> None:
        """Carga las 8 claves ``value_head.*`` del checkpoint en orden de capa.

        Los nombres internos del original no están fijados, así que se ordenan por
        los números que contienen y se asignan por orden a las ``Linear``,
        verificando las formas."""
        pesos = sorted(
            (k for k in state if k.endswith("weight")),
            key=lambda k: [int(n) for n in re.findall(r"\d+", k)],
        )
        lineales = [m for m in self.net if isinstance(m, nn.Linear)]
        if len(pesos) != len(lineales):
            raise ValueError(
                f"value_head: {len(pesos)} pesos en el checkpoint, {len(lineales)} capas"
            )
        with torch.no_grad():
            for clave, lineal in zip(pesos, lineales, strict=True):
                peso = state[clave]
                if tuple(peso.shape) != tuple(lineal.weight.shape):
                    raise ValueError(f"{clave}: {tuple(peso.shape)} ≠ {tuple(lineal.weight.shape)}")
                lineal.weight.copy_(peso.float())
                sesgo = state.get(clave[: -len("weight")] + "bias")
                if sesgo is not None:
                    lineal.bias.copy_(sesgo.float())


class QwenPromptEncoder:
    """(imágenes uint8 HWC, instrucciones) → tensores del prompt de LaST-R1.

    Chat template del checkpoint (``chat_template.jinja``) sin mensaje de sistema,
    una imagen y la instrucción literal, rellenado a la izquierda hasta
    ``max_prompt_length`` (95). ``pixel_values`` sale con el batch primero
    (``[B, N, F]``): todas las imágenes son de 256×256 y dan los mismos parches.
    """

    TEMPLATE = (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    def __init__(self, processor: Any, max_prompt_length: int = MAX_PROMPT_LENGTH) -> None:
        self.processor = processor
        self.max_prompt_length = max_prompt_length
        self.pad_id = int(processor.tokenizer.pad_token_id)

    def __call__(self, images: list[np.ndarray], instructions: list[str]) -> dict[str, Tensor]:
        from PIL import Image  # noqa: PLC0415

        textos = [self.TEMPLATE.format(text=t) for t in instructions]
        codificado = self.processor(
            text=textos,
            images=[Image.fromarray(im) for im in images],
            return_tensors="pt",
            padding=True,
            padding_side="left",
        )
        ids = codificado["input_ids"]
        mascara = codificado["attention_mask"]
        largo = max(self.max_prompt_length, ids.shape[1])
        if ids.shape[1] < largo:
            relleno = largo - ids.shape[1]
            ids = torch.cat([torch.full((ids.shape[0], relleno), self.pad_id), ids], dim=1)
            mascara = torch.cat(
                [torch.zeros(ids.shape[0], relleno, dtype=mascara.dtype), mascara], 1
            )
        grilla = codificado["image_grid_thw"]
        parches = int(grilla[0].prod())
        if not bool((grilla.prod(-1) == parches).all()):
            raise ValueError("todas las imágenes deben dar la misma grilla de parches")
        pixeles = codificado["pixel_values"].reshape(len(images), parches, -1)
        return {
            "input_ids": ids.long(),
            "attention_mask": mascara.long(),
            "pixel_values": pixeles,
            "image_grid_thw": grilla.long(),
        }


class QwenLastR1Model(nn.Module):
    """Contrato ``LastR1Model`` sobre ``Qwen3VLForConditionalGeneration``."""

    num_groups = NUM_GROUPS
    latents_per_group = LATENTS_PER_GROUP
    chunk_size = CHUNK_SIZE
    action_dim = ACTION_DIM
    bins = BINS

    def __init__(
        self,
        qwen: Any,
        token_ids: dict[str, int],
        value_head: _ValueHead,
        *,
        source: str,
        lora: dict | None,
    ) -> None:
        super().__init__()
        self.qwen = qwen
        self.value_head = value_head
        self.token_ids = dict(token_ids)
        self.source = source
        self.lora = dict(lora) if lora else None
        self.hidden_size = int(qwen.config.text_config.hidden_size)

    # -- Piezas de Qwen ------------------------------------------------------------

    @property
    def _inner(self) -> Any:
        return self.qwen.model  # Qwen3VLModel (visual + language_model)

    def _embed(self, ids: Tensor) -> Tensor:
        return self._inner.get_input_embeddings()(ids)

    def _lm_rows(self, start: int, count: int) -> Tensor:
        return self.qwen.lm_head.weight[start : start + count]

    @property
    def _dtype(self) -> torch.dtype:
        return self._embed(torch.zeros(1, dtype=torch.long, device=self._device)).dtype

    @property
    def _device(self) -> torch.device:
        return self.qwen.lm_head.weight.device

    # -- Secuencia, posiciones y máscara ----------------------------------------------

    def _prompt_positions(self, cond: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Posiciones rope ``[3, B, P]`` del prompt y su ``delta`` ``[B, 1]``."""
        posiciones, delta = self._inner.get_rope_index(
            cond["input_ids"], cond["image_grid_thw"], None, cond["attention_mask"]
        )
        return posiciones, delta

    def _positions(self, cond: dict[str, Tensor], extra: int) -> Tensor:
        """Posiciones de ``[prompt, extra tokens]``: el resto sigue de a uno."""
        prompt, delta = self._prompt_positions(cond)
        largo = cond["input_ids"].shape[1]
        cola = torch.arange(largo, largo + extra, device=prompt.device).unsqueeze(0) + delta
        cola = cola.unsqueeze(0).expand(prompt.shape[0], -1, -1)
        return torch.cat([prompt, cola.to(prompt.dtype)], dim=-1)

    def _mask(
        self, prompt_mask: Tensor, extra: int, action_start: int | None, active_body: Tensor | None
    ) -> Tensor:
        """Máscara aditiva ``[B, 1, L, L]``."""
        batch, largo_prompt = prompt_mask.shape
        largo = largo_prompt + extra
        dispositivo = prompt_mask.device
        validas = torch.cat(
            [prompt_mask.bool(), torch.ones(batch, extra, dtype=torch.bool, device=dispositivo)], 1
        )
        causal = torch.ones(largo, largo, dtype=torch.bool, device=dispositivo).tril()
        permitido = causal.unsqueeze(0) & validas.unsqueeze(1)
        if action_start is not None and active_body is not None:
            inicio_cuerpo = action_start - active_body.shape[1]
            claves = torch.ones(batch, largo, dtype=torch.bool, device=dispositivo)
            claves[:, inicio_cuerpo:action_start] = active_body
            permitido[:, action_start:, :] &= claves.unsqueeze(1)
        permitido |= torch.eye(largo, dtype=torch.bool, device=dispositivo).unsqueeze(0)
        aditiva = torch.zeros(batch, 1, largo, largo, dtype=self._dtype, device=dispositivo)
        return aditiva.masked_fill(~permitido.unsqueeze(1), torch.finfo(self._dtype).min)

    def _hidden(
        self,
        cond: dict[str, Tensor],
        tail: Tensor,
        action_start: int | None = None,
        active_body: Tensor | None = None,
    ) -> Tensor:
        """Estados ocultos (post-norm) de ``[prompt, tail]``. ``tail``: ``[B, T, D]``."""
        prompt = self._embed(cond["input_ids"])
        entrada = torch.cat([prompt, tail.to(prompt.dtype)], dim=1)
        extra = tail.shape[1]
        grilla = cond["image_grid_thw"]
        salida = self._inner(
            inputs_embeds=entrada,
            pixel_values=cond["pixel_values"].reshape(-1, cond["pixel_values"].shape[-1]),
            image_grid_thw=grilla,
            attention_mask=self._mask(
                cond["attention_mask"],
                extra,
                None if action_start is None else cond["input_ids"].shape[1] + action_start,
                active_body,
            ),
            position_ids=self._positions(cond, extra),
            use_cache=False,
        )
        return salida.last_hidden_state

    def _token(self, nombre: str, batch: int) -> Tensor:
        ids = torch.full((batch, 1), self.token_ids[nombre], device=self._device)
        return self._embed(ids)

    def _end_logit(self, h: Tensor) -> Tensor:
        return h.float() @ self._lm_rows(self.token_ids["latent_end"], 1).float().T

    def _end_vocab_logprob(self, h: Tensor) -> Tensor:
        logits = self.qwen.lm_head(h).float()
        return torch.log_softmax(logits, -1)[..., self.token_ids["latent_end"]]

    def _action_logits(self, h: Tensor) -> Tensor:
        return h.float() @ self._lm_rows(self.token_ids["action_0"], self.bins).float().T

    @property
    def _body_len(self) -> int:
        return self.num_groups * (self.latents_per_group + 1)

    def _body(self, latents: Tensor) -> Tensor:
        batch = latents.shape[0]
        fin = self._token("latent_end", batch)
        bloques = []
        for g in range(self.num_groups):
            inicio = g * self.latents_per_group
            bloques += [latents[:, inicio : inicio + self.latents_per_group].to(fin.dtype), fin]
        return torch.cat(bloques, dim=1)

    def _active_body(self, group: Tensor) -> Tensor:
        paso = self.latents_per_group + 1
        posiciones = torch.arange(self._body_len, device=group.device)
        return posiciones.unsqueeze(0) < (group.unsqueeze(1) + 1) * paso

    # -- Contrato LastR1Model -----------------------------------------------------------

    def latent_rollout(self, cond: dict[str, Tensor]) -> LatentRollout:
        batch = cond["input_ids"].shape[0]
        cola = self._token("latent_start", batch)
        previo = self._hidden(cond, cola)[:, -1]
        latentes, end_logits, end_vocab, end_hidden = [], [], [], []
        for _ in range(self.num_groups):
            for _ in range(self.latents_per_group):
                latentes.append(previo)
                cola = torch.cat([cola, previo.unsqueeze(1).to(cola.dtype)], dim=1)
                previo = self._hidden(cond, cola)[:, -1]
            end_logits.append(self._end_logit(previo).squeeze(-1))
            end_vocab.append(self._end_vocab_logprob(previo))
            cola = torch.cat([cola, self._token("latent_end", batch)], dim=1)
            previo = self._hidden(cond, cola)[:, -1]
            end_hidden.append(previo)
        return LatentRollout(
            latents=torch.stack(latentes, 1),
            end_logits=torch.stack(end_logits, 1),
            end_vocab_logprob=torch.stack(end_vocab, 1),
            end_hidden=torch.stack(end_hidden, 1),
        )

    def _full(self, cond: dict[str, Tensor], latents: Tensor, group: Tensor) -> Tensor:
        batch = latents.shape[0]
        n_acciones = self.chunk_size * self.action_dim
        ceros = torch.zeros(batch, n_acciones, self.hidden_size, device=self._device)
        cola = torch.cat(
            [self._token("latent_start", batch), self._body(latents), ceros.to(latents.dtype)], 1
        )
        return self._hidden(cond, cola, 1 + self._body_len, self._active_body(group))

    def action_logits(
        self, cond: dict[str, Tensor], rollout: LatentRollout, group: Tensor
    ) -> Tensor:
        h = self._full(cond, rollout.latents, group)
        return self._action_logits(h[:, -self.chunk_size * self.action_dim :])

    def teacher_forced(
        self, cond: dict[str, Tensor], latents: Tensor, group: Tensor
    ) -> TeacherForced:
        h = self._full(cond, latents, group)
        largo = cond["input_ids"].shape[1]
        paso = self.latents_per_group + 1
        # Índices absolutos: <latent_start> en ``largo``; la ranura (g, j) en
        # ``largo + 1 + g·paso + j``; su predicción es el oculto de la posición anterior.
        ranuras = [
            largo + g * paso + j
            for g in range(self.num_groups)
            for j in range(self.latents_per_group)
        ]
        finales = [largo + g * paso + self.latents_per_group for g in range(self.num_groups)]
        ocultos_fin = [
            largo + 1 + g * paso + self.latents_per_group for g in range(self.num_groups)
        ]
        return TeacherForced(
            latent_pred=h[:, ranuras],
            end_logits=self._end_logit(h[:, finales]).squeeze(-1),
            action_logits=self._action_logits(h[:, -self.chunk_size * self.action_dim :]),
            end_hidden=h[:, ocultos_fin],
        )

    def value(self, end_hidden: Tensor) -> Tensor:
        return self.value_head(end_hidden)

    # -- Persistencia -------------------------------------------------------------------

    def config_dict(self) -> dict[str, Any]:
        return {
            "module": __name__,
            "class": type(self).__name__,
            "source": self.source,
            "lora": self.lora,
            "dtype": str(self._dtype).removeprefix("torch."),
        }

    def trainable_state(self) -> dict[str, Tensor]:
        """Solo lo que se entrena: LoRA y la cabeza de valor (la base se recarga)."""
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if "lora_" in k or k.startswith("value_head.")
        }

    def load_trainable_state(self, state: dict[str, Tensor]) -> None:
        faltan = self.load_state_dict(state, strict=False)
        if faltan.unexpected_keys:
            raise ValueError(
                f"claves inesperadas en el estado entrenable: {faltan.unexpected_keys}"
            )

    @classmethod
    def from_config_dict(cls, config: dict[str, Any]) -> tuple[QwenLastR1Model, QwenPromptEncoder]:
        modelo, encoder, _ = _load_qwen(
            config["source"], torch_dtype=getattr(torch, config["dtype"]), lora=config["lora"]
        )
        return modelo, encoder


def _load_qwen(
    source: str,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | None = None,
    lora: dict | None = None,
    gradient_checkpointing: bool = False,
    attn_implementation: str = "sdpa",
) -> tuple[QwenLastR1Model, QwenPromptEncoder, Path]:
    try:
        from safetensors import safe_open  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            AutoProcessor,
            Qwen3VLForConditionalGeneration,  # pyright: ignore[reportAttributeAccessIssue]
        )
    except ImportError as error:  # pragma: no cover - depende del extra
        raise ImportError(INSTALL) from error

    ruta = resolve_checkpoint(source)
    processor = AutoProcessor.from_pretrained(ruta)
    tokenizer = processor.tokenizer
    token_ids = {
        "action_0": tokenizer.convert_tokens_to_ids("<action_0>"),
        "latent_start": tokenizer.convert_tokens_to_ids("<latent_start>"),
        "latent_end": tokenizer.convert_tokens_to_ids("<latent_end>"),
    }
    if any(v is None or v == tokenizer.unk_token_id for v in token_ids.values()):
        raise ValueError(f"el tokenizer de {ruta} no trae los tokens de LaST-R1: {token_ids}")
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        ruta, dtype=torch_dtype, attn_implementation=attn_implementation
    )
    qwen.requires_grad_(False)

    # La cabeza de valor viene en el checkpoint (``value_head.*``), que la clase de
    # PyPI no conoce: se lee aparte de los safetensors.
    estado_valor: dict[str, Tensor] = {}
    for archivo in sorted(ruta.glob("*.safetensors")):
        with safe_open(str(archivo), framework="pt") as f:
            for clave in f.keys():  # noqa: SIM118
                if clave.startswith("value_head."):
                    estado_valor[clave] = f.get_tensor(clave)
    cabeza = _ValueHead(int(qwen.config.text_config.hidden_size))
    if estado_valor:
        cabeza.load_original(estado_valor)

    if lora:
        from peft import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            LoraConfig,
            inject_adapter_in_model,
        )

        objetivos = lora.get("targets", list(LORA_TARGETS))
        config = LoraConfig(
            r=int(lora.get("r", 32)),
            lora_alpha=int(lora.get("alpha", 64)),
            lora_dropout=float(lora.get("dropout", 0.0)),
            # Solo el modelo de texto: la visión queda congelada y sin gradiente.
            target_modules=rf".*language_model.*\.({'|'.join(objetivos)})$",
        )
        inject_adapter_in_model(config, qwen)
        for nombre, parametro in qwen.named_parameters():
            parametro.requires_grad_("lora_" in nombre)
    if gradient_checkpointing:
        qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    modelo = QwenLastR1Model(qwen, token_ids, cabeza, source=source, lora=lora)
    if device is not None:
        modelo.to(device)
    modelo.value_head.float()
    return modelo, QwenPromptEncoder(processor), ruta


def load_original_last_r1(
    source: str,
    *,
    unnorm_key: str = "libero",
    camera: str = DEFAULT_CAMERA,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | None = None,
    lora: dict | None = None,
    gradient_checkpointing: bool = False,
    attn_implementation: str = "sdpa",
    **options: Any,
) -> LastR1Policy:
    """``LastR1Policy`` desde un checkpoint original de LaST-R1 (warmup o RL)."""
    modelo, encoder, ruta = _load_qwen(
        source,
        torch_dtype=torch_dtype,
        device=device,
        lora=lora,
        gradient_checkpointing=gradient_checkpointing,
        attn_implementation=attn_implementation,
    )
    estadisticas = ruta / "statistics.json"
    if not estadisticas.exists():
        raise FileNotFoundError(f"{ruta} no tiene statistics.json")
    stats = LastR1Stats.from_statistics_json(estadisticas, unnorm_key)
    processor = LastR1Processor(camera, image_size=256, crop_scale=0.9, encoder=encoder)
    policy = LastR1Policy(modelo, processor, stats, source=source, **options)
    if lora:
        # La cabeza de valor se entrena junto con LoRA (lr propio en el config).
        for parametro in modelo.value_head.parameters():
            parametro.requires_grad_(True)
    return policy


def describe_checkpoint(source: str) -> dict[str, Any]:
    """Resumen sin cargar pesos (para depurar en el cluster)."""
    ruta = resolve_checkpoint(source)
    config = json.loads((ruta / "config.json").read_text())
    texto = config.get("text_config", {})
    return {
        "path": str(ruta),
        "hidden_size": texto.get("hidden_size"),
        "intermediate_size": texto.get("intermediate_size"),
        "num_hidden_layers": texto.get("num_hidden_layers"),
        "vocab_size": texto.get("vocab_size"),
        "files": sorted(p.name for p in ruta.iterdir()),
    }
