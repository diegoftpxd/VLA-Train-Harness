# Probe

Sondas de embeddings: cómo cambian las representaciones internas de π0 al variar la
imagen o la instrucción, en una sola inferencia desde el cuadro inicial de escenas de
ManiSkill3. **Estado: implementado y verificado en el cluster** (falta el análisis). Decisiones: π0 base, embeddings promediados por tipo de token, 2080 Ti en `bfloat16`.

El diseño está en [`Probe Design.md`](./Probe%20Design.md):

- el **banco de escenas** (etapa 1, `vla_env`/ManiSkill): cuadros iniciales congelados
  de tareas `tabletop`;
- la **`RecordingPolicy`** (etapa 2, `vla_learner`): infiere con π0 y guarda por llamada
  la imagen, la instrucción, la salida del backbone visión-lenguaje, una capa intermedia
  y la acción generada;
- los experimentos (imagen fija con instrucciones variables, y al revés) como cortes de
  una misma grilla escenas × instrucciones;
- el formato de los registros, los tests (PRB) y las preguntas abiertas.

No pasa por Core: no hay `step`. Ver la sección "Arquitectura" del diseño.

## Cómo se usa

```bash
sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_scenes.sbatch   # etapa 1 → probe/scenes/
sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_pi0.sbatch      # etapa 2 → probe/runs/pi0-<job>/
ARGS="--max-scenes 3 --max-instructions 3" sbatch ... slurm/probe_pi0.sbatch  # prueba chica
# π0 ajustado a LIBERO (preparar antes el checkpoint: Probe Design.md, "Configuración y CLI")
PROBE_CONFIG=configs/probe/pi0_libero_openpi.yaml OUT=probe/runs/pi0_libero_openpi-tabletop \
    sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_pi0.sbatch
```

Resultados (datos y tabla): [`results/probe/`](../../results/probe/README.md).

Con escenas de LIBERO ([`results/probe_libero/`](../../results/probe_libero/README.md)):

```bash
sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_scenes_libero.sbatch   # → probe/scenes_libero/
ARGS="--bank probe/scenes_libero" PROBE_CONFIG=configs/probe/pi0_libero_openpi.yaml \
    OUT=probe/runs/pi0_libero_openpi-libero sbatch --nodelist=scylla --gres=gpu:2080_ti:1 slurm/probe_pi0.sbatch
```
