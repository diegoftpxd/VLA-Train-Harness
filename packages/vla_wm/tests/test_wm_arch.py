"""Reglas de arquitectura de ``vla_wm`` (ARCH-WM-02/03).

``vla_wm`` no depende de ``vla_core``, del Learner ni de ``vla_env``: se encuentra
con Core solo en ``vla_common``. Su base tampoco importa ``torch``; un modelo que
lo necesite (Wan) lo importa de forma perezosa, dentro de una función, así
``import vla_wm`` funciona sin el extra ``wan``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast

RAIZ = Path(__file__).resolve().parents[1] / "src" / "vla_wm"


def _nombres(nodos: list[ast.stmt] | list[ast.AST]) -> set[str]:
    nombres: set[str] = set()
    for nodo in nodos:
        if isinstance(nodo, ast.Import):
            nombres.update(alias.name.split(".")[0] for alias in nodo.names)
        elif isinstance(nodo, ast.ImportFrom) and nodo.module and nodo.level == 0:
            nombres.add(nodo.module.split(".")[0])
    return nombres


def test_arch_wm02_no_importa_core_learner_ni_env() -> None:
    archivos = list(RAIZ.rglob("*.py"))
    assert archivos
    for archivo in archivos:
        arbol = ast.parse(archivo.read_text(encoding="utf-8"))
        prohibidos = _nombres(list(ast.walk(arbol))) & {"vla_core", "vla_learner", "vla_env"}
        assert not prohibidos, f"{archivo.name} importa {sorted(prohibidos)}"


def test_arch_wm03_torch_solo_perezoso() -> None:
    for archivo in RAIZ.rglob("*.py"):
        cuerpo = ast.parse(archivo.read_text(encoding="utf-8")).body
        assert "torch" not in _nombres(cuerpo), f"{archivo.name} importa torch al cargar"
