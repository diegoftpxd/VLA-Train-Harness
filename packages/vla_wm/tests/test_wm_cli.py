"""Suite WCLI y factory de ``vla-wm`` (``docs/world-model/Test World Model.md``)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from vla_wm.cli import build_server, load_config, main, run_smoke
from vla_wm.factory import build_world_model
from vla_wm.reach import ReachWorldModel
from vla_wm.testing import SlowWorldModel

pytestmark = pytest.mark.fast

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "wm" / "reach.yaml"


def test_fact01_reach_desde_config() -> None:
    model = build_world_model(load_config(CONFIG)["world_model"])
    assert isinstance(model, ReachWorldModel)
    assert model.spec.max_steps == 20


def test_wcli01_smoke_reporta_y_termina_bien(capsys: pytest.CaptureFixture[str]) -> None:
    reporte = run_smoke(ReachWorldModel(), 3, [0.05, 0.05])
    assert reporte.sequences == 3
    # Cada secuencia avanza hasta terminar o truncar: como mucho max_steps acciones.
    assert 3 <= reporte.frames <= 3 * 20
    assert reporte.seconds_rollout >= 0 and reporte.frames_per_second > 0
    assert main(["--config", str(CONFIG), "--smoke", "2"]) == 0
    salida = capsys.readouterr().out
    assert "spec:" in salida and "rollout:" in salida and "acciones/s" in salida


def test_wcli01_smoke_exige_un_inicio_propio() -> None:
    # Un modelo sin smoke_start() (aquí, envuelto) no admite --smoke.
    with pytest.raises(ValueError, match="smoke_start"):
        run_smoke(SlowWorldModel(ReachWorldModel(), 0.0), 1)


def test_wcli02_address_pisa_la_config() -> None:
    config = load_config(CONFIG)
    assert build_server(config).address == config["server"]["address"]
    assert build_server(config, "tcp://127.0.0.1:0").address == "tcp://127.0.0.1:0"


def test_wcli03_config_invalida_da_mensaje_claro(tmp_path: Path) -> None:
    def correr(bloque: str) -> None:
        yaml = tmp_path / "malo.yaml"
        yaml.write_text(f"world_model: {bloque}\n", encoding="utf-8")
        main(["--config", str(yaml), "--smoke", "1"])

    with pytest.raises(ValueError, match="Disponibles: fake_video, reach, wan_libero"):
        correr("{ type: marte }")
    with pytest.raises(ValueError, match="falta `type`"):
        correr("{ max_steps: 3 }")
    with pytest.raises(ValueError, match=r"claves desconocidas.*\['velocidad'\]"):
        correr("{ type: reach, velocidad: 3 }")


def test_wcli04_wan_sin_el_extra_da_el_comando_de_instalacion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Sin el fork de DiffSynth (como en el venv del workspace). Se fuerza con
    # sys.modules para que el test dé lo mismo en .venv-wm, donde sí está.
    monkeypatch.setitem(sys.modules, "diffsynth", None)
    config = CONFIG.parent / "wan_libero_spatial.yaml"
    with pytest.raises(ImportError, match=r"uv sync --package vla-wm --extra wan"):
        main(["--config", str(config), "--smoke", "1"])
