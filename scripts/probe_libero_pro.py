"""Prepara la sonda de π0 sobre LIBERO-PRO (docs/probe/Probe Design.md, "LIBERO-PRO").

LIBERO-PRO (Zxy-MLlab/LIBERO-PRO) perturba las tareas de LIBERO de cuatro maneras;
la sonda arma una grilla por perturbación, con las mismas 13 tareas × 5 semillas y
los mismos dos controles que ``configs/probe/scenes_libero.yaml``:

- ``object``: cambian los objetos de la escena (otros assets); instrucciones originales.
- ``swap``: se intercambian posiciones de objetos; instrucciones originales.
- ``lan``: misma escena; la instrucción está reescrita con otras palabras.
- ``task``: misma escena; la instrucción pide otra tarea.

LIBERO-PRO no entra en uv (``.libero_pro/``, ignorada por git): su código va
fijado al commit ``CODE_REV`` y los bddl/init de las perturbaciones al revision
``HF_REV`` del dataset ``zhouxueyang/LIBERO-Pro``. Subcomandos:

``fetch``
    Baja de HF los bddl y estados iniciales de las perturbaciones (revision fija).

``setup``
    Arma, sin importar LIBERO, una raíz por perturbación de escena (``object``,
    ``swap``, y ``orig`` como control) donde cada suite (``libero_goal``, …)
    apunta a los archivos perturbados, y su ``config.yaml`` de LIBERO. Con
    ``PYTHONPATH=.libero_pro/py`` el paquete ``libero`` es el de LIBERO-PRO (que
    trae los objetos nuevos) y con ``LIBERO_CONFIG_PATH=.libero_pro/config/<p>``
    el ambiente ``type: libero`` de siempre carga la escena perturbada con los
    mismos ``env_id``, así que los ``scene_id`` coinciden con el banco original.

``derive``
    Banco de ``lan`` o ``task``: copia las escenas del banco original y cambia
    el pool de instrucciones por el ``(:language ...)`` del bddl perturbado de
    cada tarea (en minúsculas, como las instrucciones originales de LIBERO).
"""

from __future__ import annotations

import argparse
import io
import json
import pickletools
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PRO = REPO / ".libero_pro"
CODE_REV = "eafdb809426b13153aa1e4c42d6601844217dfec"
HF_REV = "c86fc3b8293185a6f373677018ff3e37f8391602"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SCENE_PERTURBATIONS = ("object", "swap")
LANGUAGE_PERTURBATIONS = ("lan", "task")


OVERLAY_INIT = """# Generado por `probe_libero_pro.py setup`: LIBERO-PRO como ``libero.libero``.
import sys as _sys

import gymnasium as _gymnasium

# LIBERO-PRO importa ``gym``; hf-libero (el LIBERO del venv) usa ``gymnasium``.
_sys.modules.setdefault("gym", _gymnasium)
__path__ = ["{code}"]
__file__ = "{code}/__init__.py"
with open(__file__, encoding="utf-8") as _f:
    exec(compile(_f.read(), __file__, "exec"))


def get_assets_path():
    return get_libero_path("assets")
"""


def language_from_filename(nombre: str) -> str:
    """El ``language`` que LIBERO deriva del nombre del bddl (``grab_language_from_filename``)."""
    if nombre[0].isupper():  # LIBERO-100: KITCHEN_SCENE3_..., LIVING_ROOM_SCENE10_...
        nombre = nombre[nombre.find("SCENE") + (8 if "SCENE10" in nombre else 7) :]
    texto = " ".join(nombre.split("_"))
    return texto[: texto.find(".bddl")]


def bddl_language(texto: str) -> str:
    """El ``(:language ...)`` de un bddl, en minúsculas y con espacios normalizados."""
    m = re.search(r"\(:language\s+(.*?)\)", texto, flags=re.S)
    if m is None:
        raise ValueError("el bddl no tiene (:language ...)")
    return " ".join(m.group(1).split()).lower()


def suite_of(env_id: str) -> str:
    """``libero_goal_1`` → ``libero_goal``."""
    return env_id.rsplit("_", 1)[0]


def perturbed_bddl(hf: Path, env_id: str, instruction: str, perturbacion: str) -> Path:
    """El bddl perturbado de la tarea con ese ``env_id`` e instrucción original."""
    carpeta = hf / "bddl_files" / f"{suite_of(env_id)}_{perturbacion}"
    hallados = [p for p in carpeta.glob("*.bddl") if language_from_filename(p.name) == instruction]
    if len(hallados) != 1:
        raise ValueError(f"{env_id}: {len(hallados)} bddl en {carpeta} para {instruction!r}")
    return hallados[0]


# Lo único que pueden nombrar los pickles de estados iniciales: arreglos de numpy.
INIT_GLOBALS = {
    "numpy.core.multiarray _reconstruct",
    "numpy._core.multiarray _reconstruct",
    "numpy ndarray",
    "numpy dtype",
    "_codecs encode",
}


def pickle_globals(datos: bytes) -> set[str]:
    """Los objetos que un pickle importaría, leídos sin ejecutarlo (``pickletools``).

    ``STACK_GLOBAL`` toma módulo y nombre de la pila, que pueden venir de la memo
    (``BINGET``): se sigue qué texto hay arriba de la pila y en cada memo.
    """
    nombres: set[str] = set()
    memo: dict[int, object] = {}
    pila: list[object] = []  # solo lo necesario: textos recién apilados
    for op, arg, _ in pickletools.genops(io.BytesIO(datos)):
        nombre = op.name
        if "UNICODE" in nombre:
            pila.append(arg)
        elif nombre in ("BINGET", "LONG_BINGET", "GET"):
            pila.append(memo.get(int(arg)))  # pyright: ignore[reportArgumentType]
        elif nombre == "MEMOIZE":
            memo[len(memo)] = pila[-1] if pila else None
        elif nombre in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[int(arg)] = pila[-1] if pila else None  # pyright: ignore[reportArgumentType]
        elif nombre == "GLOBAL":
            nombres.add(str(arg))
            pila.append(None)
        elif nombre == "STACK_GLOBAL":
            nombres.add(f"{pila[-2]} {pila[-1]}" if len(pila) >= 2 else "<?>")
            pila.append(None)
        elif nombre in ("INST", "OBJ", "NEWOBJ", "NEWOBJ_EX", "EXT1", "EXT2", "EXT4"):
            nombres.add(f"<{nombre}>")
        elif nombre not in ("FRAME", "PROTO"):
            pila.append(None)
    return nombres


def check_init_files(carpeta: Path) -> int:
    """Verifica, sin cargarlos, que los ``.pruned_init`` solo contienen arreglos de numpy.

    LIBERO los lee con ``torch.load(weights_only=False)`` (un pickle). Los de
    LIBERO-PRO vienen de un tercero: antes de permitir esa carga se revisa que
    ningún pickle importe otra cosa que lo necesario para reconstruir un arreglo.
    """
    n = 0
    for archivo in sorted(carpeta.rglob("*.pruned_init")):
        with zipfile.ZipFile(archivo) as z:
            pkl = [x for x in z.namelist() if x.endswith("data.pkl")]
            if len(pkl) != 1:
                raise SystemExit(f"{archivo}: formato inesperado {z.namelist()}")
            extra = pickle_globals(z.read(pkl[0])) - INIT_GLOBALS
        if extra:
            raise SystemExit(f"{archivo}: el pickle importa {sorted(extra)}; no se usa")
        n += 1
    return n


HF_DATASET = "zhouxueyang/LIBERO-Pro"


def wanted(ruta: str) -> bool:
    """Los archivos de HF que usa la sonda: bddl e init de las suites, sin los de 7 casos."""
    partes = ruta.split("/")
    return (
        len(partes) == 3
        and partes[0] in ("bddl_files", "init_files")
        and partes[1].startswith(SUITES)
        and partes[2].endswith((".bddl", ".pruned_init"))
    )


def fetch(pro: Path) -> int:
    """Baja de HF (revision ``HF_REV``) los bddl e init de las perturbaciones a ``pro/hf``.

    Usa la API pública de HF con ``urllib`` (sin dependencias nuevas) y verifica el
    tamaño de cada archivo; los que ya están con el tamaño correcto no se bajan.
    """
    base = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/{HF_REV}?recursive=true"
    with urllib.request.urlopen(base, timeout=60) as r:
        arbol = json.load(r)
    archivos = [
        (x["path"], int(x["size"])) for x in arbol if x["type"] == "file" and wanted(x["path"])
    ]
    for ruta, tam in archivos:
        destino = pro / "hf" / ruta
        if destino.exists() and destino.stat().st_size == tam:
            continue
        destino.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_REV}/{ruta}"
        with urllib.request.urlopen(url, timeout=120) as r:
            destino.write_bytes(r.read())
        if destino.stat().st_size != tam:
            raise SystemExit(f"{ruta}: tamaño {destino.stat().st_size}, se esperaba {tam}")
    return len(archivos)


def setup(pro: Path) -> None:
    code = pro / "code" / "libero" / "libero"
    hf = pro / "hf"
    if not code.is_dir() or not hf.is_dir():
        raise SystemExit(f"falta {code} o {hf}: ver docs/probe/README.md (LIBERO-PRO)")
    # Paquete ``libero`` regular (el clon es un namespace package y perdería
    # contra el ``libero`` de hf-libero instalado en el venv).
    print(f"estados iniciales verificados: {check_init_files(hf / 'init_files')}")
    # ``libero.libero`` ejecuta el ``__init__`` de LIBERO-PRO y toma de su clon
    # los submódulos; agrega ``get_assets_path`` (lo usa ``LiberoEnvironment`` y
    # LIBERO-PRO, basado en el LIBERO original, no lo tiene) y ``gym`` → ``gymnasium``.
    py = pro / "py" / "libero"
    sub = py / "libero"
    if sub.is_symlink():
        sub.unlink()
    sub.mkdir(parents=True, exist_ok=True)
    (py / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text(OVERLAY_INIT.format(code=code.resolve()), encoding="utf-8")
    for p in ("orig", *SCENE_PERTURBATIONS):
        raiz = pro / "roots" / p
        for tipo, origen in (("bddl_files", "bddl_files"), ("init_files", "init_files")):
            destino = raiz / tipo
            destino.mkdir(parents=True, exist_ok=True)
            for suite in SUITES:
                fuente = (
                    code / origen / suite if p == "orig" else hf / origen / f"{suite}_{p}"
                ).resolve()
                if not fuente.is_dir():
                    raise SystemExit(f"falta {fuente}")
                link = destino / suite
                if link.is_symlink():
                    link.unlink()
                link.symlink_to(fuente)
        config = pro / "config" / p
        config.mkdir(parents=True, exist_ok=True)
        rutas = {
            "benchmark_root": code.resolve(),
            "bddl_files": raiz.resolve() / "bddl_files",
            "init_states": raiz.resolve() / "init_files",
            "datasets": pro.resolve() / "datasets",
            "assets": code.resolve() / "assets",
        }
        texto = "".join(f"{k}: {v}\n" for k, v in rutas.items())
        (config / "config.yaml").write_text(texto, encoding="utf-8")
        print(f"{p}: LIBERO_CONFIG_PATH={config}")


def derive(bank: Path, out: Path, perturbacion: str, hf: Path) -> list[dict[str, Any]]:
    """Banco ``lan``/``task``: mismas escenas, pool con las instrucciones perturbadas."""
    pool = json.loads((bank / "instructions.json").read_text(encoding="utf-8"))
    nueva: dict[str, str] = {}
    nuevo_pool: list[dict[str, Any]] = []
    for p in pool:
        if p.get("kind", "task") != "task":
            nuevo_pool.append(p)
            continue
        bddl = perturbed_bddl(hf, p["env_id"], p["instruction"], perturbacion)
        texto = bddl_language(bddl.read_text(encoding="utf-8"))
        nueva[p["instruction"]] = texto
        previa = next((q for q in nuevo_pool if q["instruction"] == texto), None)
        if previa is not None:
            # Dos tareas con la misma instrucción perturbada (pasa en ``task``): una
            # sola entrada, porque π0 no puede distinguirlas; las dos la tienen como propia.
            previa["env_ids"].append(p["env_id"])
            previa["original_instruction"] += " | " + p["instruction"]
            continue
        nuevo_pool.append(
            {
                **p,
                "instruction": texto,
                "env_ids": [p["env_id"]],
                "original_instruction": p["instruction"],
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    escenas = []
    for linea in (bank / "scenes.jsonl").read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        e = json.loads(linea)
        shutil.copy2(bank / f"{e['scene_id']}.npz", out / f"{e['scene_id']}.npz")
        escenas.append(
            {**e, "scene_task": nueva[e["scene_task"]], "original_task": e["scene_task"]}
        )
    (out / "scenes.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in escenas), encoding="utf-8"
    )
    (out / "instructions.json").write_text(json.dumps(nuevo_pool, indent=1), encoding="utf-8")
    for extra in ("failures.json", "sheet.png"):
        if (bank / extra).exists():
            shutil.copy2(bank / extra, out / extra)
    (out / "source.json").write_text(
        json.dumps(
            {
                "perturbation": perturbacion,
                "bank": str(bank),
                "code_rev": CODE_REV,
                "hf_rev": HF_REV,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return nuevo_pool


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="baja de HF los bddl e init de las perturbaciones")
    f.add_argument("--pro", type=Path, default=PRO)
    s = sub.add_parser("setup", help="raíces y configs de LIBERO por perturbación de escena")
    s.add_argument("--pro", type=Path, default=PRO)
    d = sub.add_parser("derive", help="banco lan/task desde el banco original")
    d.add_argument("--bank", type=Path, default=REPO / "probe" / "scenes_libero")
    d.add_argument("--perturbation", choices=LANGUAGE_PERTURBATIONS, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--pro", type=Path, default=PRO)
    args = parser.parse_args(argv)
    if args.cmd == "fetch":
        print(f"{fetch(args.pro)} archivos en {args.pro / 'hf'}")
    elif args.cmd == "setup":
        setup(args.pro)
    else:
        for p in derive(args.bank, args.out, args.perturbation, args.pro / "hf"):
            if p.get("original_instruction"):
                print(f"{p['env_id']}: {p['original_instruction']!r} → {p['instruction']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
