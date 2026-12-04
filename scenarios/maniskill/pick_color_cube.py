"""Escenario propio de ManiSkill3: dos cubos de colores; hay que llevar a la meta el pedido.

Es la **plantilla** para escribir situaciones propias y probar una hipótesis.
Ejemplo de hipótesis: "¿la política sigue el color de la instrucción o toma
siempre el mismo cubo?". Ver ``configs/env/maniskill_color_cube.yaml`` y
``docs/environment/Environment Design.md`` (sección "ManiSkill3").

Se carga desde la config del ambiente, sin tocar ``vla_env``::

    environment:
      type: maniskill
      scene_modules: [scenarios/maniskill/pick_color_cube.py]
      tasks:
        - instruction: "pick up the red cube"
          env_id: HarnessPickColorCube-v1
          kwargs: { colors: [[1, 0, 0, 1], [0, 0, 1, 1]] }
          reset_options: { target: 0 }

Hay dos formas de variar la situación, y conviene elegir bien cuál usar:

- ``kwargs`` (van a ``gym.make`` y llegan al ``__init__``): cambian **la escena**
  (colores, qué objetos existen). Si cambian entre tareas, el simulador se recrea.
- ``reset_options`` (van a ``env.reset`` y llegan a ``_initialize_episode``):
  cambian **el estado inicial y el objetivo** (qué cubo, posiciones). Las tareas
  con la misma escena comparten el simulador, así que alternarlas es barato.

Lo que el harness exige de un escenario (lo verifica la suite ENV):

- ``evaluate()`` devuelve ``"success"`` (el harness lo lee como ``info["success"]``);
- con la misma semilla, el mismo estado inicial: sorteá con ``torch.rand`` o con
  ``self._batched_episode_rng`` (ManiSkill los siembra con la semilla del reset),
  nunca con ``random`` ni ``np.random`` globales;
- las cámaras que nombra la config existen (``_default_sensor_configs``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import sapien
import torch
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.envs.utils import randomization
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

# Separación en y entre el objetivo y el otro cubo cuando no se fija la posición.
GAP = 0.1
RED = (1.0, 0.0, 0.0, 1.0)
BLUE = (0.0, 0.0, 1.0, 1.0)


@register_env("HarnessPickColorCube-v1", max_episode_steps=50)
class PickColorCubeEnv(PickCubeEnv):
    """``PickCube-v1`` con varios cubos de colores; el objetivo se elige en cada reset.

    El éxito es el de ``PickCube-v1`` sobre el cubo **objetivo**: llevarlo a la meta
    (esfera verde, invisible para las cámaras) y dejar el robot quieto.

    ``kwargs``: ``colors``, lista de RGBA en ``[0, 1]``, uno por cubo (por defecto
    rojo y azul; con uno solo no hay distractor).

    ``reset_options`` (todas opcionales; lo que no se fija se sortea con la semilla):

    - ``target``: índice en ``colors`` del cubo que hay que llevar (por defecto 0);
    - ``target_xy`` y ``distractor_xy``: posición sobre la mesa, en metros (el
      robot está en ``x = -0.615``: un ``x`` menor queda más cerca);
    - ``goal_xyz``: posición de la meta.
    """

    def __init__(
        self,
        *args: Any,
        colors: Sequence[Sequence[float]] = (RED, BLUE),
        **kwargs: Any,
    ) -> None:
        if not 1 <= len(colors) <= 2:
            raise ValueError(f"`colors` admite uno o dos cubos; recibió {len(colors)}")
        # Antes de super().__init__: ManiSkill arma la escena dentro del constructor.
        self.colors = [list(c) for c in colors]
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict) -> None:
        # Igual que PickCubeEnv, pero con un cubo por color.
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.cubes = [
            actors.build_cube(
                self.scene,
                half_size=self.cube_half_size,
                color=color,
                name=f"cube_{i}",
                initial_pose=sapien.Pose(p=[0, 2 * GAP * i, self.cube_half_size]),
            )
            for i, color in enumerate(self.colors)
        ]
        # `cube` es el objetivo: evaluate() y la recompensa de PickCubeEnv lo usan.
        self.cube = self.cubes[0]
        self.goal_site = actors.build_sphere(
            self.scene,
            radius=self.goal_thresh,
            color=[0, 1, 0, 1],
            name="goal_site",
            body_type="kinematic",
            add_collision=False,
            initial_pose=sapien.Pose(),
        )
        self._hidden_objects.append(self.goal_site)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        objetivo = int(options.get("target", 0))
        if not 0 <= objetivo < len(self.cubes):
            raise ValueError(f"`target` fuera de rango: {objetivo} (hay {len(self.cubes)} cubos)")
        self.cube = self.cubes[objetivo]
        super()._initialize_episode(env_idx, options)  # sortea el objetivo y la meta
        with torch.device(self.device):
            b = len(env_idx)
            p = self.cube.pose.p[env_idx].clone()
            if "target_xy" in options:
                p[:, :2] = torch.tensor(options["target_xy"], dtype=torch.float32)
                self.cube.set_pose(Pose.create_from_pq(p, self.cube.pose.q[env_idx]))
            if "goal_xyz" in options:
                meta = torch.tensor(options["goal_xyz"], dtype=torch.float32).repeat(b, 1)
                self.goal_site.set_pose(Pose.create_from_pq(meta))
            for otro in self.cubes:
                if otro is self.cube:
                    continue
                d = p.clone()
                if "distractor_xy" in options:
                    d[:, :2] = torch.tensor(options["distractor_xy"], dtype=torch.float32)
                else:  # del otro lado del objetivo, sin chocarlo
                    d[:, 1] = torch.where(p[:, 1] < 0, p[:, 1] + GAP, p[:, 1] - GAP)
                q = randomization.random_quaternions(b, lock_x=True, lock_y=True)
                otro.set_pose(Pose.create_from_pq(d, q))
