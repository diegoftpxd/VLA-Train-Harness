"""Suites PRB-REC, PRB-NOISE, PRB-HOOK, PRB-INV y PRB-GRID de la sonda de embeddings.

``docs/probe/Probe Design.md`` (sección "Tests"). Se prueban contra un π0 falso con la
**misma estructura de módulos** que el ``PI0Policy`` de LeRobot 0.4.4: proyector
multimodal, ``language_model`` con ``layers`` y ``norm``, y un ``predict_action_chunk``
que llama a ``language_model.forward()`` directo (como LeRobot), así que un hook mal
puesto en ``language_model`` no se dispararía. Sin ``lerobot`` ni pesos.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from vla_common import Observation
from vla_learner.policy.adapters.pi0 import Pi0Policy, Pi0Processor, _LeRobotPi0Model
from vla_learner.probe import (
    EmbeddingProbe,
    ProbeWriter,
    RecordingPolicy,
    pool_prefix,
)

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[3]
D = 8  # ancho del "backbone"
H = 3  # largo del chunk
A = 5  # max_action_dim
LT = 6  # tokens de texto
CAMS = ["observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb"]
SLOTS = [*CAMS, "observation.images.right_wrist_0_rgb"]  # la tercera queda vacía


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(D, D)

    def forward(self, x: Tensor) -> tuple[Tensor, None]:  # tupla, como Gemma de HF
        return x + torch.tanh(self.lin(x)), None


class _Norm(nn.Module):
    def forward(self, x: Tensor) -> tuple[Tensor, None]:  # (normed, gate), como el fork
        return x / (x.norm(dim=-1, keepdim=True) + 1e-6), None


class _Gemma(nn.Module):
    def __init__(self, n_layers: int = 12) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_Layer() for _ in range(n_layers))
        self.norm = _Norm()
        self.veces = 1  # >1 simula una API que dispara el prefijo de nuevo

    def forward(self, x: Tensor) -> Tensor:
        salida = x
        for _ in range(self.veces):
            h = x
            for capa in self.layers:
                h = capa(h)[0]
            salida = self.norm(h)[0]
        return salida


class _PaliGemmaModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.multi_modal_projector = nn.Linear(3, D)
        self.language_model = _Gemma()
        self.embed_tokens = nn.Embedding(100, D)


class _PaliGemma(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _PaliGemmaModel()


class _WithExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.paligemma = _PaliGemma()


class _Pi0Core(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.paligemma_with_expert = _WithExpert()


class FakeLeRobotPi0(nn.Module):
    """La forma del ``PI0Policy`` de LeRobot que tocan los hooks, con tensores chicos."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.config = SimpleNamespace(
            image_features={k: None for k in SLOTS},
            chunk_size=H,
            n_action_steps=H,
            max_action_dim=A,
            tokenizer_max_length=LT,
        )
        self.model = _Pi0Core()
        self.expert = nn.Linear(D, A)
        self.denoise_steps = 3

    @property
    def _pg(self) -> _PaliGemmaModel:
        return self.model.paligemma_with_expert.paligemma.model

    def _imagen(self, img: Tensor) -> Tensor:
        parches = nn.functional.adaptive_avg_pool2d(img, 2).flatten(2).transpose(1, 2)  # [B,4,3]
        return self._pg.multi_modal_projector(parches)  # hook: una vez por ranura

    def predict_action_chunk(self, batch: dict[str, Any], noise: Tensor | None = None) -> Tensor:
        presentes = [k for k in self.config.image_features if k in batch]
        faltan = [k for k in self.config.image_features if k not in batch]
        b = batch["observation.state"].shape[0]
        ranuras = [batch[k] for k in presentes] + [torch.zeros(b, 3, 8, 8) for _ in faltan]
        texto = self._pg.embed_tokens(batch["observation.language.tokens"])
        prefijo = torch.cat([*(self._imagen(img) for img in ranuras), texto], dim=1)
        salida = self._pg.language_model.forward(prefijo)  # directo, como LeRobot
        if noise is None:
            noise = torch.randn(b, H, A)
        x = noise
        contexto = salida.mean(dim=1)
        for _ in range(self.denoise_steps):  # el prefijo no se vuelve a correr
            x = x + 0.1 * self.expert(contexto)[:, None, :]
            x = x + 0.01 * batch["observation.state"].sum(-1)[:, None, None]
        return x


class _Wrapped(_LeRobotPi0Model):
    """El envoltorio real, con las claves del batch escritas a mano (sin ``lerobot``)."""

    def _batch(self, cond: dict[str, Tensor], actions: Tensor | None) -> dict[str, Any]:
        batch: dict[str, Any] = {
            k.removeprefix("image."): v for k, v in cond.items() if k.startswith("image.")
        }
        batch["observation.state"] = cond["state"]
        batch["observation.language.tokens"] = cond["lang_tokens"]
        batch["observation.language.attention_mask"] = cond["lang_masks"]
        return batch


class _Tokenizer:
    """Un carácter por token; relleno a la derecha con 0."""

    def __call__(self, textos: list[str], max_length: int, **_: Any) -> dict[str, Tensor]:
        ids = torch.zeros(len(textos), max_length, dtype=torch.long)
        for i, texto in enumerate(textos):
            codigos = [ord(c) % 97 + 1 for c in texto][:max_length]
            ids[i, : len(codigos)] = torch.tensor(codigos, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": ids != 0}


def _policy() -> tuple[Pi0Policy, FakeLeRobotPi0]:
    falso = FakeLeRobotPi0()
    modelo = _Wrapped(falso, _Tokenizer())
    procesador = Pi0Processor(CAMS, tokenizer=_Tokenizer(), image_size=8, max_lang_len=LT)
    return Pi0Policy(modelo, procesador, action_dim=A, chunk_size=H), falso


def _obs(semilla: int, instruccion: str) -> Observation:
    rng = np.random.default_rng(semilla)
    imagenes = {c: rng.random((3, 8, 8), dtype=np.float32) for c in CAMS}
    return Observation(
        images=imagenes, proprio=rng.random(8, dtype=np.float32), instruction=instruccion
    )


def _inputs(policy: Pi0Policy, obs: list[Observation]) -> Any:
    return policy.processor(obs)


# -- pool_prefix ---------------------------------------------------------------


def test_prb_pool_promedia_por_tipo_y_descarta_la_ranura_vacia() -> None:
    oculto = torch.arange(2 * 9 * 2, dtype=torch.float32).reshape(2, 9, 2)  # 3 ranuras×2 + 3 texto
    mascara = torch.tensor([[True, True, False], [True, False, False]])
    promedios, n = pool_prefix(
        oculto, image_keys=["a", "b"], tokens_per_slot=[2, 2, 2], n_present=2, text_mask=mascara
    )
    assert torch.allclose(promedios["image.a"], oculto[:, 0:2].mean(1))
    assert torch.allclose(promedios["image.b"], oculto[:, 2:4].mean(1))
    assert torch.allclose(promedios["text"][0], oculto[0, 6:8].mean(0))
    assert torch.allclose(promedios["text"][1], oculto[1, 6])
    todos_0 = torch.cat([oculto[0, 0:4], oculto[0, 6:8]]).mean(0)  # sin la ranura vacía (4:6)
    assert torch.allclose(promedios["all"][0], todos_0)
    assert n["text"].tolist() == [2, 1] and n["all"].tolist() == [6, 5]
    assert n["image.a"].tolist() == [2, 2]


def test_prb_pool_largo_inconsistente_es_error() -> None:
    with pytest.raises(ValueError, match="tokens"):
        pool_prefix(
            torch.zeros(1, 7, 2),
            image_keys=["a"],
            tokens_per_slot=[2, 2],
            n_present=1,
            text_mask=torch.ones(1, 2, dtype=torch.bool),
        )


# -- PRB-REC: act_with_probes y RecordingPolicy -------------------------------


def test_prbrec01_puntos_y_formas() -> None:
    policy, _ = _policy()
    assert isinstance(policy, EmbeddingProbe)
    obs = [_obs(0, "pick up the cube"), _obs(1, "push")]
    res = policy.act_with_probes(_inputs(policy, obs), layers=[2, 9], noise_seed=3)
    assert res.output.actions.shape == (2, H, A)
    assert set(res.embeddings) == {"vision", "vlm_layer_02", "vlm_layer_09", "vlm_final"}
    assert set(res.embeddings["vision"]) == {f"image.{c}" for c in CAMS}  # sin la vacía
    tipos = {*(f"image.{c}" for c in CAMS), "text", "all"}
    for punto in ("vlm_layer_02", "vlm_layer_09", "vlm_final"):
        assert set(res.embeddings[punto]) == tipos
        for vector in res.embeddings[punto].values():
            assert vector.shape == (2, D) and vector.dtype == torch.float32
    assert res.n_tokens["text"].tolist() == [len("pick up the cube\n"[:LT]), len("push\n")]


def test_prbrec02_misma_accion_que_act_con_el_mismo_ruido(monkeypatch: pytest.MonkeyPatch) -> None:
    policy, falso = _policy()
    entradas = _inputs(policy, [_obs(0, "pick")])
    res = policy.act_with_probes(entradas, noise_seed=5)
    ruido = policy.model._noise(policy._move_cond(entradas), 5)
    original = falso.predict_action_chunk
    monkeypatch.setattr(falso, "predict_action_chunk", lambda b: original(b, noise=ruido))
    assert torch.allclose(policy.act(entradas).actions, res.output.actions)


def test_prbrec03_recording_policy_escribe_registros_completos(tmp_path: Path) -> None:
    policy, _ = _policy()
    grabadora = RecordingPolicy(policy, ProbeWriter(tmp_path, {"checkpoint": "fake"}), layers=[9])
    obs = [_obs(0, "pick up the cube"), _obs(0, "sing a song")]
    metas = [
        {"scene_id": "s0", "instruction": o.instruction, "matched": i == 0}
        for i, o in enumerate(obs)
    ]
    res = grabadora.record(_inputs(policy, obs), metas, noise_seed=11)
    assert json.loads((tmp_path / "run.json").read_text())["checkpoint"] == "fake"
    lineas = [json.loads(x) for x in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert [x["call_id"] for x in lineas] == ["000000", "000001"]
    assert lineas[1]["instruction"] == "sing a song" and lineas[1]["noise_seed"] == 11
    assert lineas[0]["matched"] is True and "vlm_final.text" in lineas[0]["norms"]
    with np.load(tmp_path / lineas[1]["file"]) as datos:
        for cam in CAMS:
            imagen = datos[f"image.{cam}"]
            assert imagen.dtype == np.uint8 and imagen.shape == (8, 8, 3)  # 1)
        assert str(datos["instruction"]) == "sing a song"  # 2)
        assert datos["emb.vlm_final.all"].shape == (D,)  # 3)
        assert datos["emb.vlm_layer_09.text"].shape == (D,)  # 4)
        assert datos["emb.vision.image." + CAMS[0]].shape == (D,)
        assert np.allclose(datos["action_raw"], res.output.actions[1].numpy())  # 5)
        assert int(datos["noise_seed"]) == 11 and datos["lang_tokens"].shape == (LT,)


def test_prbrec04_act_registra_y_devuelve_la_accion(tmp_path: Path) -> None:
    policy, _ = _policy()
    grabadora = RecordingPolicy(policy, ProbeWriter(tmp_path))
    salida = grabadora.act(_inputs(policy, [_obs(0, "x")]))
    assert salida.actions.shape == (1, H, A)
    assert len((tmp_path / "records.jsonl").read_text().splitlines()) == 1
    assert grabadora.chunk_size == H and grabadora.action_dim == A


def test_prbrec05_ids_continuan_en_la_misma_carpeta(tmp_path: Path) -> None:
    policy, _ = _policy()
    for _ in range(2):
        RecordingPolicy(policy, ProbeWriter(tmp_path)).act(_inputs(policy, [_obs(0, "x")]))
    ids = [json.loads(x)["call_id"] for x in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert ids == ["000000", "000001"]


def test_prbrec06_politica_sin_sonda_es_error(tmp_path: Path) -> None:
    from vla_learner.policy.adapters.openvla import OpenVLAPolicy

    with pytest.raises(TypeError, match="no expone embeddings"):
        RecordingPolicy(object.__new__(OpenVLAPolicy), ProbeWriter(tmp_path))


# -- PRB-NOISE ---------------------------------------------------------------


def test_prbnoise_misma_semilla_misma_accion_y_filas_iguales() -> None:
    policy, _ = _policy()
    obs = [_obs(0, "pick"), _obs(0, "pick")]
    a = policy.act_with_probes(_inputs(policy, obs), noise_seed=7).output.actions
    b = policy.act_with_probes(_inputs(policy, obs), noise_seed=7).output.actions
    c = policy.act_with_probes(_inputs(policy, obs), noise_seed=8).output.actions
    assert torch.equal(a, b) and not torch.allclose(a, c)
    assert torch.equal(a[0], a[1])  # el mismo ruido en todas las filas del batch


# -- PRB-HOOK ----------------------------------------------------------------


def test_prbhook01_los_hooks_se_retiran(tmp_path: Path) -> None:
    policy, falso = _policy()
    policy.act_with_probes(_inputs(policy, [_obs(0, "x")]), layers=[1, 9])
    for modulo in falso.modules():
        assert not modulo._forward_hooks


def test_prbhook02_un_prefijo_repetido_es_error() -> None:
    policy, falso = _policy()
    falso._pg.language_model.veces = 2
    with pytest.raises(RuntimeError, match="se disparó 2 veces"):
        policy.act_with_probes(_inputs(policy, [_obs(0, "x")]))
    for modulo in falso.modules():
        assert not modulo._forward_hooks  # también tras el error


# -- PRB-INV -----------------------------------------------------------------


def test_prbinv_vision_no_depende_de_la_instruccion() -> None:
    policy, _ = _policy()
    obs = [_obs(0, "pick up the red cube"), _obs(0, "sing a song"), _obs(0, "")]
    res = policy.act_with_probes(_inputs(policy, obs), noise_seed=1)
    for vector in res.embeddings["vision"].values():
        assert torch.equal(vector[0], vector[1]) and torch.equal(vector[0], vector[2])
    texto = res.embeddings["vlm_final"]["text"]
    assert not torch.allclose(texto[0], texto[1])  # el backbone sí ve el texto


# -- PRB-GRID: scripts/probe_pi0.py ------------------------------------------


@pytest.fixture(scope="module")
def probe_pi0() -> ModuleType:
    ruta = REPO / "scripts" / "probe_pi0.py"
    spec = importlib.util.spec_from_file_location("probe_pi0", ruta)
    assert spec is not None and spec.loader is not None
    modulo = importlib.util.module_from_spec(spec)
    sys.modules["probe_pi0"] = modulo
    spec.loader.exec_module(modulo)
    return modulo


ESCENAS = [
    {"scene_id": f"{e}_s{s}", "env_id": e, "scene_task": f"do {e}", "seed": s, "file": "x"}
    for e in ("A-v1", "B-v1")
    for s in (0, 1)
]
POOL = [
    {"instruction": "do A-v1", "env_id": "A-v1", "kind": "task"},
    {"instruction": "do B-v1", "env_id": "B-v1", "kind": "task"},
    {"instruction": "", "env_id": None, "kind": "control"},
]


def test_prbgrid01_metadatos_y_matched(probe_pi0: ModuleType) -> None:
    metas = probe_pi0.call_metas(ESCENAS[2], POOL)  # B-v1_s0
    assert [m["matched"] for m in metas] == [False, True, False]
    assert metas[2]["instruction_kind"] == "control" and metas[0]["scene_id"] == "B-v1_s0"


def test_prbgrid02_cortes(probe_pi0: ModuleType) -> None:
    escenas, pool = probe_pi0.select(ESCENAS, POOL, max_scenes=3, max_instructions=2)
    assert len(escenas) == 3 and [p["instruction"] for p in pool] == ["do A-v1", "do B-v1"]
    escenas, pool = probe_pi0.select(ESCENAS, POOL, scene_ids=["B-v1_s1"], instructions=[""])
    assert [e["scene_id"] for e in escenas] == ["B-v1_s1"] and pool == [POOL[2]]
    with pytest.raises(ValueError, match="no están en el banco"):
        probe_pi0.select(ESCENAS, POOL, scene_ids=["C-v1_s0"])


def test_prbgrid03_ruido_por_escena_estable(probe_pi0: ModuleType) -> None:
    a = probe_pi0.noise_seed_for(ESCENAS[0], "per_scene", 0)
    assert a == probe_pi0.noise_seed_for(dict(ESCENAS[0]), "per_scene", 0)
    assert a != probe_pi0.noise_seed_for(ESCENAS[1], "per_scene", 0)
    assert probe_pi0.noise_seed_for(ESCENAS[1], "fixed", 42) == 42
    with pytest.raises(ValueError):
        probe_pi0.noise_seed_for(ESCENAS[0], "per_call", 0)


def test_prbgrid04_config_de_la_sonda(probe_pi0: ModuleType) -> None:
    import yaml

    config = yaml.safe_load((REPO / "configs" / "probe" / "pi0_base.yaml").read_text())
    assert config["policy"]["pretrained"] == "lerobot/pi0_base"
    assert "normalizer" not in config["policy"]  # π0 base no trae estadísticas
    assert config["probe"]["probe_layers"] == [9]
    escenas = yaml.safe_load((REPO / "configs" / "probe" / "scenes_tabletop.yaml").read_text())
    assert config["policy"]["cameras"] == list(escenas["environment"]["cameras"])


def test_prbgrid06_dimension_de_accion_declarada_por_el_modelo() -> None:
    def envoltorio(**extra: Any) -> _LeRobotPi0Model:
        config = SimpleNamespace(max_action_dim=32, chunk_size=50, **extra)
        return _LeRobotPi0Model(SimpleNamespace(config=config), tokenizer=None)

    assert envoltorio().action_dim == 32
    assert envoltorio(action_feature=None).action_dim == 32
    assert envoltorio(action_feature=SimpleNamespace(shape=(7,))).action_dim == 7


def test_prbgrid05_config_libero_misma_grilla_y_camaras(
    probe_pi0: ModuleType, tmp_path: Path
) -> None:
    import yaml

    base, libero = (
        yaml.safe_load((REPO / "configs" / "probe" / f"{n}.yaml").read_text())
        for n in ("pi0_base", "pi0_libero")
    )
    propias = {"camera_map", "state_stats"}
    assert {k: v for k, v in libero["probe"].items() if k not in propias} == base["probe"]
    mapa = libero["probe"]["camera_map"]
    assert list(mapa) == base["policy"]["cameras"]
    assert list(mapa.values()) == libero["policy"]["cameras"]
    assert "normalizer" not in libero["policy"]  # acción cruda, como en π0 base

    pixeles = {cam: np.full((4, 4, 3), i * 50, np.uint8) for i, cam in enumerate(mapa)}
    np.savez(
        tmp_path / "s.npz",
        proprio=np.zeros(8),
        **{f"image.{c}": v for c, v in pixeles.items()},  # pyright: ignore[reportArgumentType]
    )
    imagenes, _ = probe_pi0.load_scene(tmp_path, {"file": "s.npz"}, mapa)
    assert list(imagenes) == list(mapa.values())
    for banco, modelo in mapa.items():
        assert np.allclose(imagenes[modelo] * 255, pixeles[banco].transpose(2, 0, 1))


def test_prbgrid07_estadisticas_de_openpi(tmp_path: Path) -> None:
    ruta = REPO / "scripts" / "export_openpi_state_stats.py"
    spec = importlib.util.spec_from_file_location("export_openpi_state_stats", ruta)
    assert spec is not None and spec.loader is not None
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    estado = {"mean": [1.0, 2.0], "std": [2.0, 4.0], "q01": [0.0, 0.0], "q99": [3.0, 5.0]}
    archivo = tmp_path / "norm_stats.json"
    archivo.write_text(json.dumps({"norm_stats": {"state": estado}}))
    normalizador = modulo.state_normalizer(archivo)
    z = normalizador.normalize(torch.tensor([[3.0, 6.0]]), normalizador.default_embodiment())
    assert torch.allclose(z, torch.ones(1, 2), atol=1e-4)


def test_prbgrid08_config_openpi_es_la_de_pi0_base() -> None:
    import yaml

    base, openpi = (
        yaml.safe_load((REPO / "configs" / "probe" / f"{n}.yaml").read_text())
        for n in ("pi0_base", "pi0_libero_openpi")
    )
    assert {**openpi["policy"], "pretrained": None} == {**base["policy"], "pretrained": None}
    sin_estado = {k: v for k, v in openpi["probe"].items() if k != "state_stats"}
    assert sin_estado == base["probe"]


def _script(nombre: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(nombre, REPO / "scripts" / f"{nombre}.py")
    assert spec is not None and spec.loader is not None
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_prbgrid09_empaquetado_sin_perdida(tmp_path: Path) -> None:
    run, banco = tmp_path / "run", tmp_path / "scenes"
    (run / "records").mkdir(parents=True)
    banco.mkdir()
    filas = []
    for s in range(2):
        imagen = np.full((2, 2, 3), s, np.uint8)
        np.savez(banco / f"e{s}.npz", **{"image.a": imagen})  # pyright: ignore[reportArgumentType]
        for i in range(3):
            archivo = f"records/{s}{i}.npz"
            arreglos = {"image.b": imagen, "emb.vision.x": np.ones(4) * s, "action_raw": s + i}
            np.savez(run / archivo, **arreglos)  # pyright: ignore[reportArgumentType]
            filas.append({"scene_id": f"e{s}", "instruction": f"t{i}", "file": archivo})
    (run / "records.jsonl").write_text("".join(json.dumps(f) + "\n" for f in filas))
    for nombre in ("run.json", "summary.json"):
        (run / nombre).write_text("{}")
    _script("probe_pack").pack_run(run, banco, tmp_path / "out")
    vision = np.load(tmp_path / "out" / "vision.npz")
    assert vision["escena.emb.vision.x"].shape == (2, 4)
    assert np.load(tmp_path / "out" / "resto.npz")["action_raw"].tolist() == [[0, 1, 2], [1, 2, 3]]


def test_prbgrid10_descomposicion_de_varianza() -> None:
    shares = _script("probe_compare").shares
    escena, texto = np.arange(4.0)[:, None, None], np.arange(3.0)[None, :, None]
    assert np.allclose(shares(np.broadcast_to(escena, (4, 3, 2))), (100, 0, 0))
    assert np.allclose(shares(np.broadcast_to(texto, (4, 3, 2))), (0, 100, 0))


def test_prbgrid11_comparacion_por_prefijo(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    (run / "grid.json").write_text(
        json.dumps({"scenes": ["a_0", "a_1", "b_0"], "instructions": ["ta", "tb", ""]})
    )
    filas = [{"scene_id": s, "scene_task": f"t{s[0]}"} for s in ("a_0", "a_1", "b_0")]
    (run / "records.jsonl").write_text("".join(json.dumps(f) + "\n" for f in filas))
    x = np.random.default_rng(0).normal(size=(3, 3, 4))
    for nombre in ("vision", "vlm_layer_09", "vlm_final", "resto"):
        np.savez(run / f"{nombre}.npz", **{f"emb.{nombre}.x": x})  # pyright: ignore[reportArgumentType]
    compare = _script("probe_compare").compare
    assert "2 escenas, 1 textos" in compare(tmp_path, "a_")
    with pytest.raises(ValueError, match="ninguna escena"):
        compare(tmp_path, "z_")


# -- LIBERO-PRO (scripts/probe_libero_pro.py) ---------------------------------


def test_prbpro01_matched_por_env_id(probe_pi0: ModuleType) -> None:
    """Con la instrucción reescrita, la propia se reconoce por ``env_ids``."""
    pool = [
        {"instruction": "hacé A", "env_id": "A-v1", "env_ids": ["A-v1", "B-v1"], "kind": "task"},
        {"instruction": "", "env_id": None, "kind": "control"},
    ]
    escena = {**ESCENAS[2], "scene_task": "hacé A"}  # B-v1_s0 comparte la instrucción
    assert [m["matched"] for m in probe_pi0.call_metas(escena, pool)] == [True, False]


def test_prbpro02_language_como_libero() -> None:
    pro = _script("probe_libero_pro")
    assert (
        pro.language_from_filename("put_the_bowl_on_the_stove.bddl") == "put the bowl on the stove"
    )
    assert (
        pro.language_from_filename("KITCHEN_SCENE3_turn_on_the_stove.bddl") == "turn on the stove"
    )
    assert pro.language_from_filename("LIVING_ROOM_SCENE10_pick_it.bddl") == "pick it"
    assert (
        pro.bddl_language("(define\n  (:language Put the  plate\n on it)\n)")
        == "put the plate on it"
    )
    assert (
        pro.suite_of("libero_goal_1") == "libero_goal"
        and pro.suite_of("libero_10_8") == "libero_10"
    )


def _banco(tmp_path: Path) -> tuple[Path, Path]:
    banco, hf = tmp_path / "banco", tmp_path / "hf"
    banco.mkdir()
    escenas = [
        {
            "scene_id": f"libero_goal_{i}_s0",
            "env_id": f"libero_goal_{i}",
            "scene_task": t,
            "seed": 0,
        }
        for i, t in ((1, "put the bowl on the stove"), (2, "put the plate on the stove"))
    ]
    (banco / "scenes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in escenas))
    pool = [
        {"instruction": e["scene_task"], "env_id": e["env_id"], "kind": "task"} for e in escenas
    ] + [{"instruction": "", "env_id": None, "kind": "control"}]
    (banco / "instructions.json").write_text(json.dumps(pool))
    for e in escenas:
        np.savez(banco / f"{e['scene_id']}.npz", proprio=np.zeros(8))
    carpeta = hf / "bddl_files" / "libero_goal_task"
    carpeta.mkdir(parents=True)
    for nombre in ("put_the_bowl_on_the_stove", "put_the_plate_on_the_stove"):
        (carpeta / f"{nombre}.bddl").write_text("(define (:language Put the cream cheese on it))")
    return banco, hf


def test_prbpro03_derive_cambia_el_pool_y_junta_repetidas(tmp_path: Path) -> None:
    banco, hf = _banco(tmp_path)
    pool = _script("probe_libero_pro").derive(banco, tmp_path / "out", "task", hf)
    assert [p["instruction"] for p in pool] == ["put the cream cheese on it", ""]
    assert pool[0]["env_ids"] == ["libero_goal_1", "libero_goal_2"]
    escenas = [json.loads(x) for x in (tmp_path / "out" / "scenes.jsonl").read_text().splitlines()]
    assert {e["scene_task"] for e in escenas} == {"put the cream cheese on it"}
    assert escenas[0]["original_task"] == "put the bowl on the stove"
    assert (tmp_path / "out" / "libero_goal_2_s0.npz").exists()


def test_prbpro04_derive_sin_bddl_es_error(tmp_path: Path) -> None:
    banco, hf = _banco(tmp_path)
    (hf / "bddl_files" / "libero_goal_task" / "put_the_bowl_on_the_stove.bddl").unlink()
    with pytest.raises(ValueError, match="0 bddl"):
        _script("probe_libero_pro").derive(banco, tmp_path / "out", "task", hf)


def test_prbpro05_estados_iniciales_solo_numpy(tmp_path: Path) -> None:
    """La revisión estática acepta un arreglo de numpy y rechaza cualquier otro import."""
    import os
    import pickle
    import zipfile

    pro = _script("probe_libero_pro")
    bueno = tmp_path / "ok" / "a.pruned_init"
    bueno.parent.mkdir()
    with zipfile.ZipFile(bueno, "w") as z:
        z.writestr("archive/data.pkl", pickle.dumps(np.zeros((2, 3)), protocol=4))
    assert pro.check_init_files(bueno.parent) == 1
    malo = tmp_path / "malo" / "b.pruned_init"
    malo.parent.mkdir()
    with zipfile.ZipFile(malo, "w") as z:
        z.writestr("archive/data.pkl", pickle.dumps(os.getcwd, protocol=2))
    with pytest.raises(SystemExit, match="importa"):
        pro.check_init_files(malo.parent)


def test_prbpro06_fetch_solo_bddl_e_init_de_las_suites() -> None:
    wanted = _script("probe_libero_pro").wanted
    assert wanted("bddl_files/libero_goal_swap/put_the_bowl_on_the_stove.bddl")
    assert wanted("init_files/libero_10_lan/KITCHEN_SCENE3_x.pruned_init")
    assert not wanted("bddl_files/01_libero_goal_x/a.bddl")
    assert not wanted("bddl_files/libero_goal_swap/sub/a.bddl")
    assert not wanted("README.md")
