# Resultados de la sonda de π0

Datos de las corridas descritas en [`docs/probe/Probe Design.md`](../../docs/probe/Probe%20Design.md).
La tabla resumen está en [`comparison.md`](./comparison.md).

| Carpeta | Modelo | Job | Uso |
|---|---|---|---|
| `pi0_base-tabletop` | `lerobot/pi0_base` | 42363 | Referencia |
| `pi0_libero_openpi-tabletop` | `hxu612/pi0-libero-base` | 43219 | Comparación con LIBERO |
| `pi0_libero-tabletop` | `lerobot/pi0_libero_finetuned_v044` | 43103 | **Descartado:** no sirve para comparar con π0 base |
| `scenes` | — | 42361 | Las 65 imágenes iniciales y las 15 instrucciones |

En cada corrida, los `.npz` tienen un arreglo por dato, con forma `[65 escenas, 15
instrucciones, ...]`. Los que empiezan con `escena.` no cambian con la instrucción y
tienen forma `[65, ...]`. El orden de ambas listas está en `grid.json`. El campo `file`
de `records.jsonl` apunta a los registros originales, que no están en git. Las imágenes
están solo en `scenes`. `run.json` dice `git_dirty: true` porque las corridas se hicieron
antes del commit del código.

```python
import json, numpy as np
d = "results/probe/pi0_base-tabletop"
grid = json.load(open(f"{d}/grid.json"))
x = np.load(f"{d}/vlm_final.npz")["emb.vlm_final.all"]   # [65, 15, 2048]
s, i = grid["scenes"].index("PickCube-v1_s2"), grid["instructions"].index("sing a song")
x[s, i]                                                  # un vector de 2048
```
