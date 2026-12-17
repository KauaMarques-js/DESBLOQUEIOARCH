"""Testes unitários para storage.py (config.toml e gestos.json)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from desbloqueio_arch.geometry import PoseSignature
from desbloqueio_arch.storage import (
    DEFAULT_CONFIG_TOML,
    load_config,
    load_gestures,
    save_gestures,
)


class StorageTests(unittest.TestCase):
    def test_load_default_config_toml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "config.toml"
            cfg_file.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
            cfg = load_config(cfg_file)
            self.assertEqual(cfg.camera.device_index, 0)
            self.assertEqual(cfg.camera.fps, 15)
            self.assertEqual(cfg.matching.hold_time_seconds, 0.3)
            self.assertEqual(cfg.system.unlock_command, "loginctl unlock-session")

    def test_save_and_load_gestures_roundtrip(self) -> None:
        pose = PoseSignature(
            name="passo_1",
            handedness="Right",
            landmarks_norm=[[float(i), 0.0, 0.0] for i in range(21)],
            joint_angles_deg=[160.0] * 15,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gestos.json"
            save_gestures([pose], path=path)
            loaded = load_gestures(path=path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].name, "passo_1")
            self.assertEqual(loaded[0].handedness, "Right")
            self.assertEqual(len(loaded[0].landmarks_norm), 21)
            self.assertEqual(len(loaded[0].joint_angles_deg), 15)


if __name__ == "__main__":
    unittest.main()
