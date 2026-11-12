# Learner

Proceso que tiene el modelo VLA: genera acciones durante los rollouts y actualiza los pesos. **Terminado** (`packages/vla_learner`). Visión general y su interfaz hacia Core en [`../Architecture.md`](../Architecture.md) (sección "Learner").

Documentos:

- [`Learner Design.md`](./Learner%20Design.md) — clases e interfaces del Learner. Es la especificación implementada.
- [`Test Learners.md`](./Test%20Learners.md) — suites de contrato que toda implementación debe pasar.
- [`LaST-R1 Implementation Plan.md`](./LaST-R1%20Implementation%20Plan.md) — plan (no implementado) para integrar LaST-R1 como `VLAPolicy` y entrenarlo con GRPO en LIBERO y en el world model.
