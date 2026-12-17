"""Testes unitários para o classificador de gestos padronizados e sequência."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from desbloqueio_arch.gestures import (
    GestureSequenceMatcher,
    GestureStep,
    classify_gesture,
    resolve_gesture_id,
)
from desbloqueio_arch.storage import load_profile, save_gesture_sequence


def _make_hand(
    *,
    thumb_mode: str = "tucked",  # "out", "up", "down", "tucked", "pinch"
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    mirror_x: bool = False,
    offset: tuple[float, float] = (0.5, 0.7),
    scale: float = 0.22,
) -> list[list[float]]:
    """Constrói uma mão sintética realista em coordenadas de imagem [0..1] (y cresce p/ baixo)."""
    # Coordenadas locais (y negativo = para cima na imagem)
    pts = [[0.0, 0.0, 0.0] for _ in range(21)]

    # Bases MCP dos 4 dedos
    mcps = {
        "index": (5, (-0.30, -0.95)),
        "middle": (9, (0.00, -1.00)),
        "ring": (13, (0.28, -0.92)),
        "pinky": (17, (0.52, -0.80)),
    }
    ext_map = {"index": index, "middle": middle, "ring": ring, "pinky": pinky}

    for name, (mcp_idx, (mx, my)) in mcps.items():
        pts[mcp_idx] = [mx, my, 0.0]
        if ext_map[name]:
            # Dedo esticado para cima
            pts[mcp_idx + 1] = [mx * 1.05, my - 0.38, 0.0]
            pts[mcp_idx + 2] = [mx * 1.08, my - 0.68, 0.0]
            pts[mcp_idx + 3] = [mx * 1.10, my - 0.96, 0.0]
        else:
            # Dedo dobrado em direção à palma
            pts[mcp_idx + 1] = [mx, my - 0.22, -0.05]
            pts[mcp_idx + 2] = [mx, my + 0.12, -0.10]
            pts[mcp_idx + 3] = [mx, my + 0.36, -0.08]

    # Polegar
    if thumb_mode == "out":
        pts[1] = [-0.30, -0.25, 0.0]
        pts[2] = [-0.55, -0.45, 0.0]
        pts[3] = [-0.80, -0.68, 0.0]
        pts[4] = [-1.05, -0.90, 0.0]
    elif thumb_mode == "up":
        # Mão de lado com polegar apontando claramente para cima (y negativo)
        pts[0] = [0.0, 0.0, 0.0]
        pts[1] = [-0.20, -0.35, 0.0]
        pts[2] = [-0.25, -0.75, 0.0]
        pts[3] = [-0.25, -1.20, 0.0]
        pts[4] = [-0.25, -1.65, 0.0]
    elif thumb_mode == "down":
        # Mão virada para baixo com polegar apontando claramente para baixo (y positivo)
        pts[0] = [0.0, 0.0, 0.0]
        # Reorienta MCPs para baixo quando mão está virada para baixo
        for name, (mcp_idx, (mx, _my)) in mcps.items():
            pts[mcp_idx] = [mx + 0.35, 0.30, 0.0]
            pts[mcp_idx + 1] = [mx + 0.45, 0.40, -0.05]
            pts[mcp_idx + 2] = [mx + 0.20, 0.45, -0.10]
            pts[mcp_idx + 3] = [mx + 0.05, 0.35, -0.08]
        pts[1] = [-0.15, 0.35, 0.0]
        pts[2] = [-0.20, 0.75, 0.0]
        pts[3] = [-0.20, 1.20, 0.0]
        pts[4] = [-0.20, 1.65, 0.0]
    elif thumb_mode == "pinch":
        # Polegar e indicador unidos em círculo (OK)
        pts[1] = [-0.30, -0.25, 0.0]
        pts[2] = [-0.50, -0.50, 0.0]
        pts[3] = [-0.55, -0.82, 0.0]
        pts[4] = [-0.42, -1.08, 0.0]
        pts[5] = [-0.28, -0.95, 0.0]
        pts[6] = [-0.35, -1.25, 0.0]
        pts[7] = [-0.40, -1.20, 0.0]
        pts[8] = [-0.40, -1.08, 0.0]
    else:  # tucked
        pts[1] = [-0.26, -0.22, 0.0]
        pts[2] = [-0.36, -0.45, 0.0]
        pts[3] = [-0.15, -0.62, -0.05]
        pts[4] = [0.05, -0.60, -0.08]

    ox, oy = offset
    aspect = 4.0 / 3.0
    out: list[list[float]] = []
    for x, y, z in pts:
        if mirror_x:
            x = -x
        out.append([ox + (x * scale) / aspect, oy + y * scale, (z * scale) / aspect])
    return out


class GestureClassifierTests(unittest.TestCase):
    def test_all_12_standard_gestures_both_hands(self) -> None:
        cases = [
            ("joia", dict(thumb_mode="up")),
            ("deslike", dict(thumb_mode="down")),
            ("ok", dict(thumb_mode="pinch", middle=True, ring=True, pinky=True)),
            ("paz", dict(thumb_mode="tucked", index=True, middle=True)),
            ("mao_aberta", dict(thumb_mode="out", index=True, middle=True, ring=True, pinky=True)),
            ("punho", dict(thumb_mode="tucked")),
            ("apontar", dict(thumb_mode="tucked", index=True)),
            ("tres", dict(thumb_mode="tucked", index=True, middle=True, ring=True)),
            ("quatro", dict(thumb_mode="tucked", index=True, middle=True, ring=True, pinky=True)),
            ("rock", dict(thumb_mode="tucked", index=True, pinky=True)),
            ("eu_te_amo", dict(thumb_mode="out", index=True, pinky=True)),
            ("shaka", dict(thumb_mode="out", pinky=True)),
        ]
        for expected, kwargs in cases:
            for mirror in (False, True):
                for scale in (0.12, 0.30):
                    hand = _make_hand(mirror_x=mirror, scale=scale, **kwargs)
                    res = classify_gesture(hand, aspect_ratio=4.0 / 3.0)
                    self.assertEqual(
                        res.gesture_id,
                        expected,
                        f"Falha em {expected} (mirror={mirror}, scale={scale}): got={res}",
                    )

    def test_aliases_resolve(self) -> None:
        self.assertEqual(resolve_gesture_id("joinha"), "joia")
        self.assertEqual(resolve_gesture_id("OK"), "ok")
        self.assertEqual(resolve_gesture_id("2"), "paz")
        self.assertEqual(resolve_gesture_id("5"), "mao_aberta")
        self.assertEqual(resolve_gesture_id("hang-loose"), "shaka")

    def test_sequence_matcher_multi_step_and_repeat(self) -> None:
        steps = [
            GestureStep("joia", "passo_1"),
            GestureStep("joia", "passo_2"),
            GestureStep("ok", "passo_3"),
        ]
        matcher = GestureSequenceMatcher(steps, hold_time_seconds=0.3, sequence_timeout_seconds=5.0)

        # Passo 1: joia mantido por 0.35s
        s1 = matcher.update(["joia"], now=1.0)
        self.assertEqual(s1.step_index, 0)
        self.assertFalse(s1.unlocked)

        s2 = matcher.update(["joia"], now=1.35)
        self.assertEqual(s2.step_index, 1)
        self.assertTrue(s2.waiting_release)

        # Continuar segurando joia sem soltar não pode disparar o passo 2
        s3 = matcher.update(["joia"], now=2.0)
        self.assertEqual(s3.step_index, 1)
        self.assertTrue(s3.waiting_release)

        # Solta / muda a mão brevemente -> libera passo 2
        s4 = matcher.update([None], now=2.1)
        self.assertFalse(s4.waiting_release)

        # Faz joia novamente por 0.35s -> avança para passo 3 (ok)
        matcher.update(["joia"], now=2.2)
        s5 = matcher.update(["joia"], now=2.55)
        self.assertEqual(s5.step_index, 2)
        self.assertEqual(s5.expected_gesture, "ok")

        # Faz ok por 0.35s -> desbloqueia!
        matcher.update(["ok"], now=2.7)
        s6 = matcher.update(["ok"], now=3.05)
        self.assertTrue(s6.unlocked)

    def test_profile_v2_roundtrip(self) -> None:
        steps = [GestureStep("joia", "passo_1"), GestureStep("ok", "passo_2")]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gestos.json"
            save_gesture_sequence(steps, path=p)
            profile = load_profile(path=p)
            self.assertEqual(profile.mode, "gestures")
            self.assertEqual([s.gesture for s in profile.gesture_steps], ["joia", "ok"])


if __name__ == "__main__":
    unittest.main()
