# WorldModel

Predice cómo cambian las observaciones ante una secuencia de acciones. Trabaja en su espacio latente: `encode` convierte una observación real en estado latente y `rollout` simula varias secuencias desde ahí. Se usa preentrenado y congelado: entrenarlo queda fuera de este harness. Ver [`../Architecture.md`](../Architecture.md) (sección "Environment, WorldModel, Reward Model y Dataset").

**Estado:** diseñado, sin implementar. Core se construye y se prueba contra un WorldModel *fake* en CPU (`FakeWorldModel`).

- [`World Model Design.md`](World%20Model%20Design.md): el componente. Alcance, decisiones, convenciones, interfaz y protocolo, partes principales, integración con Core y el Learner, elección del primer modelo real (WoVR/RLinf sobre Wan2.2, para LIBERO), tests, fases, riesgos y decisiones abiertas.
- [`World Model Architecture.md`](World%20Model%20Architecture.md): cada clase, con su responsabilidad, firmas, comportamiento, colaboradores y errores, más los diagramas de clases y de secuencia.
- [`Test World Model.md`](Test%20World%20Model.md): las suites que todo world model debe pasar (contrato WM, base de video, servidor, CLI, integración con Core y el Learner, fidelidad contra LIBERO y tiempos) y cuáles corresponden a cada implementación.
- [`World Model Implementation Plan.md`](World%20Model%20Implementation%20Plan.md): la implementación dividida en 7 fases, con archivos, tests por ID, integración verificada y criterio de cierre de cada una.
