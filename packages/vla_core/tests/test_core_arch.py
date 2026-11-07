"""Reglas de arquitectura de ``vla_core`` (ARCH-WM-04).

Core es CPU y solo enruta mensajes y arrays de numpy (``CLAUDE.md``): no importa
``torch`` ni los paquetes de los procesos que consume o que lo consumen. Se
encuentra con el Learner, ``vla_env`` y ``vla_wm`` solo en ``vla_common``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast

RAIZ = Path(__file__).resolve().parents[1] / "src" / "vla_core"
PROHIBIDOS = {"torch", "vla_learner", "vla_env", "vla_wm"}


def test_arch_wm04_core_sin_torch_ni_otros_procesos() -> None:
    archivos = list(RAIZ.rglob("*.py"))
    assert archivos
    for archivo in archivos:
        nombres: set[str] = set()
        for nodo in ast.walk(ast.parse(archivo.read_text(encoding="utf-8"))):
            if isinstance(nodo, ast.Import):
                nombres.update(alias.name.split(".")[0] for alias in nodo.names)
            elif isinstance(nodo, ast.ImportFrom) and nodo.module and nodo.level == 0:
                nombres.add(nodo.module.split(".")[0])
        prohibidos = nombres & PROHIBIDOS
        assert not prohibidos, f"{archivo.relative_to(RAIZ)} importa {sorted(prohibidos)}"
