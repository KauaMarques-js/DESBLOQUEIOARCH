"""Testes unitários para normalização, ângulos, comparação e sequência de gestos."""

from __future__ import annotations

import unittest

from desbloqueio_arch.geometry import (
    SequenceMatcher,
    average_poses,
    compare_pose,
    compute_joint_angles,
    extract_pose_signature,
    normalize_landmarks,
)


def _make_open_hand(offset=(0.0, 0.0, 0.0), scale=1.0) -> list[list[float]]:
    """Gera 21 pontos sintéticos de uma mão aberta com translação e escala arbitrárias."""
    base = [
        (0.0, 0.0, 0.0),    # 0 wrist
        (-0.3, 0.2, 0.0),   # 1 thumb CMC
        (-0.5, 0.4, 0.0),   # 2 thumb MCP
        (-0.7, 0.6, 0.0),   # 3 thumb IP
        (-0.9, 0.8, 0.0),   # 4 thumb TIP
        (-0.2, 0.9, 0.0),   # 5 index MCP
        (-0.2, 1.3, 0.0),   # 6 index PIP
        (-0.2, 1.6, 0.0),   # 7 index DIP
        (-0.2, 1.9, 0.0),   # 8 index TIP
        (0.0, 1.0, 0.0),    # 9 middle MCP (escala base = 1.0)
        (0.0, 1.4, 0.0),    # 10 middle PIP
        (0.0, 1.7, 0.0),    # 11 middle DIP
        (0.0, 2.0, 0.0),    # 12 middle TIP
        (0.2, 0.9, 0.0),    # 13 ring MCP
        (0.2, 1.3, 0.0),    # 14 ring PIP
        (0.2, 1.6, 0.0),    # 15 ring DIP
        (0.2, 1.9, 0.0),    # 16 ring TIP
        (0.4, 0.8, 0.0),    # 17 pinky MCP
        (0.4, 1.1, 0.0),    # 18 pinky PIP
        (0.4, 1.3, 0.0),    # 19 pinky DIP
        (0.4, 1.5, 0.0),    # 20 pinky TIP
    ]
    ox, oy, oz = offset
    return [[x * scale + ox, y * scale + oy, z * scale + oz] for x, y, z in base]


def _make_fist(offset=(0.0, 0.0, 0.0), scale=1.0) -> list[list[float]]:
    """Gera 21 pontos sintéticos de uma mão fechada (dedos dobrados)."""
    pts = _make_open_hand(offset=(0.0, 0.0, 0.0), scale=1.0)
    # Dobra pontas dos dedos em direção à palma
    for tip_idx, dip_idx, pip_idx in (
        (8, 7, 6),
        (12, 11, 10),
        (16, 15, 14),
        (20, 19, 18),
    ):
        pts[dip_idx] = [pts[pip_idx][0], pts[pip_idx][1] - 0.3, -0.3]
        pts[tip_idx] = [pts[pip_idx][0], pts[pip_idx][1] - 0.6, -0.1]
    ox, oy, oz = offset
    return [[x * scale + ox, y * scale + oy, z * scale + oz] for x, y, z in pts]


class GeometryTests(unittest.TestCase):
    def test_translation_and_scale_invariance(self) -> None:
        p1 = extract_pose_signature(_make_open_hand(offset=(0.1, 0.2, 0.0), scale=0.25))
        p2 = extract_pose_signature(_make_open_hand(offset=(0.7, 0.8, -0.3), scale=2.5))

        res = compare_pose(p1, p2)
        self.assertTrue(res.is_match)
        self.assertAlmostEqual(res.landmark_error, 0.0, places=6)
        self.assertAlmostEqual(res.angle_error_deg, 0.0, places=5)
        self.assertGreaterEqual(res.score_percent, 99.9)

    def test_distinct_poses_do_not_match(self) -> None:
        open_hand = extract_pose_signature(_make_open_hand())
        fist = extract_pose_signature(_make_fist())

        res = compare_pose(fist, open_hand)
        self.assertFalse(res.is_match)
        self.assertGreater(res.landmark_error, 0.14)
        self.assertGreater(res.angle_error_deg, 18.0)

    def test_joint_angles_count(self) -> None:
        norm = normalize_landmarks(_make_open_hand())
        angles = compute_joint_angles(norm)
        self.assertEqual(len(angles), 15)
        for a in angles:
            self.assertGreaterEqual(a, 0.0)
            self.assertLessEqual(a, 180.0)

    def test_average_poses(self) -> None:
        samples = [
            extract_pose_signature(_make_open_hand(scale=0.5), handedness="Right"),
            extract_pose_signature(_make_open_hand(scale=1.2), handedness="Right"),
        ]
        avg = average_poses(samples, name="passo_1")
        self.assertEqual(avg.name, "passo_1")
        self.assertEqual(avg.handedness, "Right")
        res = compare_pose(samples[0], avg)
        self.assertTrue(res.is_match)

    def test_sequence_matcher_two_steps_with_hold_and_timeout(self) -> None:
        pose1 = extract_pose_signature(_make_open_hand(), name="passo_1")
        pose2 = extract_pose_signature(_make_fist(), name="passo_2")
        matcher = SequenceMatcher(
            [pose1, pose2],
            hold_time_seconds=0.4,
            sequence_timeout_seconds=3.0,
        )

        # Mantém passo 1 por 0.2s (ainda não completou)
        s0 = matcher.update([pose1], now=10.0)
        self.assertFalse(s0.unlocked)
        self.assertEqual(s0.step_index, 0)

        s1 = matcher.update([pose1], now=10.2)
        self.assertFalse(s1.unlocked)
        self.assertAlmostEqual(s1.hold_progress, 0.5, places=2)

        # Completa passo 1 em 10.45s -> avança para passo 2
        s2 = matcher.update([pose1], now=10.45)
        self.assertFalse(s2.unlocked)
        self.assertEqual(s2.step_index, 1)

        # Mantém passo 2 até completar em 11.45s -> desbloqueia!
        s3 = matcher.update([pose2], now=11.0)
        self.assertFalse(s3.unlocked)
        s4 = matcher.update([pose2], now=11.45)
        self.assertTrue(s4.unlocked)

    def test_sequence_matcher_resets_after_timeout(self) -> None:
        pose1 = extract_pose_signature(_make_open_hand(), name="passo_1")
        pose2 = extract_pose_signature(_make_fist(), name="passo_2")
        matcher = SequenceMatcher(
            [pose1, pose2],
            hold_time_seconds=0.2,
            sequence_timeout_seconds=2.0,
        )
        matcher.update([pose1], now=1.0)
        s_adv = matcher.update([pose1], now=1.25)
        self.assertEqual(s_adv.step_index, 1)

        # Passa do timeout (1.25 + 2.5 > 3.25) -> volta ao passo 0
        s_timeout = matcher.update([pose2], now=3.8)
        self.assertEqual(s_timeout.step_index, 0)
        self.assertFalse(s_timeout.unlocked)


if __name__ == "__main__":
    unittest.main()
