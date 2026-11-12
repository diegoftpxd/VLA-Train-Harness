"""``TinyLastR1Model``: doble diminuto de LaST-R1 para los tests en CPU.

Cumple el contrato ``LastR1Model`` de ``vla_learner.policy.adapters.last_r1`` con la
**misma mecánica** que el Qwen real, a escala de juguete:

- un transformer causal de dos bloques sobre ``[prefijo, <latent_start>, cuerpo,
  acciones]``, con embeddings de posición aprendidos;
- el prefijo son 4 tokens de imagen (promedio por cuadrante) más la instrucción;
- el cuerpo son ``G`` grupos de ``K`` ranuras latentes y un ``<latent_end>``; los
  latentes se generan de forma autorregresiva (el estado oculto de la posición
  anterior entra como embedding de la ranura, como en Coconut);
- las ``H·A`` posiciones de acción entran como embeddings en cero y ven el
  prefijo, los grupos activos y las acciones previas (causal).

No usa caché KV: recalcula la secuencia en cada paso, lo que a esta escala es
barato y hace que ``act`` y ``evaluate_actions`` compartan exactamente el mismo
cómputo (POL-08 exacto en float32).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from vla_learner.policy.adapters.last_r1 import (
    LastR1Processor,
    LastR1Stats,
    LatentRollout,
    PromptEncoder,
    TeacherForced,
    hashed_prompt_encoder,
)


class _Block(nn.Module):
    """Bloque pre-norm de una cabeza de atención con máscara explícita."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x: Tensor, allowed: Tensor) -> Tensor:
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        scores = scores.masked_fill(~allowed, float("-inf"))
        x = x + self.proj(torch.softmax(scores, dim=-1) @ v)
        return x + self.mlp(self.ln2(x))


class TinyLastR1Model(nn.Module):
    def __init__(
        self,
        hidden_size: int = 16,
        vocab: int = 64,
        max_prompt: int = 12,
        num_groups: int = 4,
        latents_per_group: int = 2,
        chunk_size: int = 8,
        action_dim: int = 7,
        bins: int = 256,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab = vocab
        self.max_prompt = max_prompt
        self.num_groups = num_groups
        self.latents_per_group = latents_per_group
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.bins = bins
        self.seed = seed
        generador = torch.Generator().manual_seed(seed)
        self.image_proj = nn.Linear(3, hidden_size)
        self.text = nn.Embedding(vocab, hidden_size)
        largo = 4 + max_prompt + 1 + self.body_len + self.n_actions
        self.pos = nn.Parameter(0.1 * torch.randn(largo, hidden_size, generator=generador))
        self.latent_start = nn.Parameter(torch.randn(hidden_size, generator=generador))
        self.latent_end = nn.Parameter(torch.randn(hidden_size, generator=generador))
        self.blocks = nn.ModuleList([_Block(hidden_size), _Block(hidden_size)])
        self.norm = nn.LayerNorm(hidden_size)
        self.end_head = nn.Linear(hidden_size, 1)
        self.action_head = nn.Linear(hidden_size, bins)
        self.value_head = nn.Sequential(nn.Linear(hidden_size, 16), nn.ReLU(), nn.Linear(16, 1))
        # Inicialización reproducible independiente del estado global de torch.
        with torch.no_grad():
            for parametro in self.parameters():
                if parametro.ndim >= 2 and parametro is not self.pos:
                    parametro.copy_(
                        torch.randn(parametro.shape, generator=generador)
                        / math.sqrt(parametro.shape[-1])
                    )

    # -- Geometría de la secuencia -------------------------------------------------

    @property
    def body_len(self) -> int:
        return self.num_groups * (self.latents_per_group + 1)

    @property
    def n_actions(self) -> int:
        return self.chunk_size * self.action_dim

    def _slot_positions(self) -> list[int]:
        """Índices (dentro del cuerpo) de las ranuras latentes, en orden."""
        paso = self.latents_per_group + 1
        return [g * paso + j for g in range(self.num_groups) for j in range(self.latents_per_group)]

    def _end_positions(self) -> list[int]:
        paso = self.latents_per_group + 1
        return [g * paso + self.latents_per_group for g in range(self.num_groups)]

    # -- Cómputo -------------------------------------------------------------------

    def _prefix(self, cond: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        pixels = cond["pixels"].float()
        cuadrantes = nn.functional.adaptive_avg_pool2d(pixels, 2).flatten(2).transpose(1, 2)
        imagen = self.image_proj(cuadrantes)  # [B, 4, D]
        texto = self.text(cond["input_ids"].long())  # [B, P, D]
        mascara_texto = cond["attention_mask"].bool()
        mascara = torch.cat(
            [torch.ones(imagen.shape[:2], dtype=torch.bool, device=imagen.device), mascara_texto],
            dim=1,
        )
        inicio = self.latent_start.expand(imagen.shape[0], 1, -1)
        mascara = torch.cat([mascara, torch.ones_like(mascara[:, :1])], dim=1)
        return torch.cat([imagen, texto, inicio], dim=1), mascara

    def _run(
        self, x: Tensor, key_valid: Tensor, action_start: int | None, active: Tensor | None
    ) -> Tensor:
        """Pasada causal. Las consultas de acción (desde ``action_start``) no ven las
        ranuras del cuerpo inactivas (``active``: ``[B, body_len]``)."""
        largo = x.shape[1]
        causal = torch.ones(largo, largo, dtype=torch.bool, device=x.device).tril()
        allowed = causal.unsqueeze(0) & key_valid.unsqueeze(1)
        if action_start is not None and active is not None:
            inicio_cuerpo = action_start - self.body_len
            claves = torch.ones(x.shape[0], largo, dtype=torch.bool, device=x.device)
            claves[:, inicio_cuerpo:action_start] = active
            allowed[:, action_start:, :] &= claves.unsqueeze(1)
        diagonal = torch.eye(largo, dtype=torch.bool, device=x.device).unsqueeze(0)
        allowed = allowed | diagonal  # ninguna fila queda vacía (relleno)
        h = x + self.pos[:largo]
        for bloque in self.blocks:
            h = bloque(h, allowed)
        return self.norm(h)

    def _body_from_latents(self, latents: Tensor) -> Tensor:
        """Latentes ``[B, G·K, D]`` → embeddings del cuerpo ``[B, body_len, D]``."""
        batch = latents.shape[0]
        cuerpo = self.latent_end.expand(batch, self.body_len, -1).clone()
        cuerpo[:, self._slot_positions()] = latents.to(cuerpo.dtype)
        return cuerpo

    def _active_body(self, group: Tensor) -> Tensor:
        paso = self.latents_per_group + 1
        posiciones = torch.arange(self.body_len, device=group.device)
        return posiciones.unsqueeze(0) < (group.unsqueeze(1) + 1) * paso

    def _forward_full(
        self, cond: dict[str, Tensor], latents: Tensor, group: Tensor
    ) -> tuple[Tensor, int]:
        prefijo, mascara = self._prefix(cond)
        cuerpo = self._body_from_latents(latents)
        acciones = torch.zeros(
            prefijo.shape[0], self.n_actions, self.hidden_size, device=prefijo.device
        )
        x = torch.cat([prefijo, cuerpo, acciones], dim=1)
        validas = torch.cat(
            [
                mascara,
                torch.ones(
                    prefijo.shape[0],
                    self.body_len + self.n_actions,
                    dtype=torch.bool,
                    device=prefijo.device,
                ),
            ],
            dim=1,
        )
        inicio_acciones = prefijo.shape[1] + self.body_len
        h = self._run(x, validas, inicio_acciones, self._active_body(group))
        return h, prefijo.shape[1]

    # -- Contrato LastR1Model --------------------------------------------------------

    def latent_rollout(self, cond: dict[str, Tensor]) -> LatentRollout:
        prefijo, mascara = self._prefix(cond)
        batch = prefijo.shape[0]
        secuencia = prefijo
        validas = mascara
        uno = torch.ones(batch, 1, dtype=torch.bool, device=prefijo.device)
        latentes: list[Tensor] = []
        end_logits: list[Tensor] = []
        end_hidden: list[Tensor] = []
        previo = self._run(secuencia, validas, None, None)[:, -1]
        for _ in range(self.num_groups):
            for _ in range(self.latents_per_group):
                latentes.append(previo)
                secuencia = torch.cat([secuencia, previo.unsqueeze(1)], dim=1)
                validas = torch.cat([validas, uno], dim=1)
                previo = self._run(secuencia, validas, None, None)[:, -1]
            end_logits.append(self.end_head(previo).squeeze(-1))
            fin = self.latent_end.expand(batch, 1, -1)
            secuencia = torch.cat([secuencia, fin], dim=1)
            validas = torch.cat([validas, uno], dim=1)
            previo = self._run(secuencia, validas, None, None)[:, -1]
            end_hidden.append(previo)
        logits = torch.stack(end_logits, dim=1)
        return LatentRollout(
            latents=torch.stack(latentes, dim=1),
            end_logits=logits,
            end_vocab_logprob=nn.functional.logsigmoid(logits),
            end_hidden=torch.stack(end_hidden, dim=1),
        )

    def action_logits(
        self, cond: dict[str, Tensor], rollout: LatentRollout, group: Tensor
    ) -> Tensor:
        h, largo_prefijo = self._forward_full(cond, rollout.latents, group)
        return self.action_head(h[:, largo_prefijo + self.body_len :])

    def teacher_forced(
        self, cond: dict[str, Tensor], latents: Tensor, group: Tensor
    ) -> TeacherForced:
        h, largo_prefijo = self._forward_full(cond, latents, group)
        # z_θ de cada ranura = estado oculto de la posición anterior.
        ranuras = [largo_prefijo + p - 1 for p in self._slot_positions()]
        finales = [largo_prefijo + p - 1 for p in self._end_positions()]
        ocultos_fin = [largo_prefijo + p for p in self._end_positions()]
        return TeacherForced(
            latent_pred=h[:, ranuras],
            end_logits=self.end_head(h[:, finales]).squeeze(-1),
            action_logits=self.action_head(h[:, largo_prefijo + self.body_len :]),
            end_hidden=h[:, ocultos_fin],
        )

    def value(self, end_hidden: Tensor) -> Tensor:
        return self.value_head(end_hidden).squeeze(-1)

    def config_dict(self) -> dict[str, Any]:
        return {
            "module": __name__,
            "class": type(self).__name__,
            "hidden_size": self.hidden_size,
            "vocab": self.vocab,
            "max_prompt": self.max_prompt,
            "num_groups": self.num_groups,
            "latents_per_group": self.latents_per_group,
            "chunk_size": self.chunk_size,
            "action_dim": self.action_dim,
            "bins": self.bins,
            "seed": self.seed,
        }

    @classmethod
    def from_config_dict(cls, config: dict[str, Any]) -> tuple[TinyLastR1Model, PromptEncoder]:
        modelo = cls(**config)
        return modelo, hashed_prompt_encoder(vocab=modelo.vocab, max_len=modelo.max_prompt)


def make_tiny_last_r1(
    *,
    seed: int = 0,
    scale: float = 5.0,
    camera: str = "observation.images.base_0_rgb",
    temperature: float = 1.6,
    sigma_latent: float = 10.0,
    hidden_size: int = 16,
) -> Any:
    """``LastR1Policy`` con el modelo diminuto y estadísticas de escala ``scale``
    (las 6 primeras dims en ``[−scale, scale]``, el gripper sin normalizar)."""
    from vla_learner.policy.adapters.last_r1 import LastR1Policy  # noqa: PLC0415

    modelo = TinyLastR1Model(hidden_size=hidden_size, seed=seed)
    stats = LastR1Stats(
        q01=torch.tensor([-scale] * 6 + [0.0]).numpy(),
        q99=torch.tensor([scale] * 6 + [1.0]).numpy(),
        mask=torch.tensor([True] * 6 + [False]).numpy(),
    )
    processor = LastR1Processor(
        camera, image_size=32, encoder=hashed_prompt_encoder(modelo.vocab, modelo.max_prompt)
    )
    return LastR1Policy(
        modelo, processor, stats, temperature=temperature, sigma_latent=sigma_latent
    )
