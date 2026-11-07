"""Herramientas de prueba de ``vla_wm`` (ver docs/world-model/Test World Model.md)."""

from vla_wm.testing.fake_video import FakeVideoWorldModel, ScriptedSuccessDetector
from vla_wm.testing.slow import SlowWorldModel

__all__ = ["FakeVideoWorldModel", "ScriptedSuccessDetector", "SlowWorldModel"]
