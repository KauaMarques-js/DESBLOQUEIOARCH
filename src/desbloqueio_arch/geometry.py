"""Reconhecimento geométrico de poses da mão baseado nos 21 landmarks do MediaPipe.

Implementa:
1. Invariância de posição (translação colocando o pulso L[0] na origem).
2. Invariância de distância (escala pela distância euclidiana pulso L[0] -> base do médio L[9]).
3. Assinatura de ângulos internos das 15 juntas dos 5 dedos.
4. Comparação de poses e máquina de estados para sequências com hold_time e timeout.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Iterable, Sequence

import numpy as np

NUM_LANDMARKS = 21

# Triplas (a, b, c) representando cada junta dos 5 dedos, onde b é o vértice do ângulo.
JOINT_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    # Polegar
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),
    # Indicador
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    # Médio
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
    # Anelar
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),
    # Mínimo
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20),
)

# Conexões anatômicas padrão dos 21 pontos da mão (usadas para visualização).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass(frozen=True)
class PoseSignature:
    """Assinatura matemática normalizada de uma pose da mão."""

    landmarks_norm: list[list[float]]
    joint_angles_deg: list[float]
    handedness: str = "Any"
    name: str = "passo_1"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "handedness": self.handedness,
            "landmarks_norm": [
                [round(float(c), 6) for c in pt] for pt in self.landmarks_norm
            ],
            "joint_angles_deg": [round(float(a), 3) for a in self.joint_angles_deg],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PoseSignature":
        return cls(
            name=str(data.get("name", "passo_1")),
            handedness=str(data.get("handedness", "Any")),
            landmarks_norm=[
                [float(c) for c in pt] for pt in data["landmarks_norm"]
            ],
            joint_angles_deg=[float(a) for a in data["joint_angles_deg"]],
        )


@dataclass(frozen=True)
class MatchResult:
    """Resultado da comparação entre uma pose ao vivo e uma pose cadastrada."""

    landmark_error: float
    angle_error_deg: float
    is_match: bool
    score_percent: float
    handedness_ok: bool


@dataclass(frozen=True)
class SequenceStatus:
    """Estado atual da máquina de estados de validação de sequência."""

    step_index: int
    total_steps: int
    hold_progress: float
    unlocked: bool
    last_match: MatchResult | None
    step_name: str


def _as_landmark_array(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.shape != (NUM_LANDMARKS, 3):
        raise ValueError(
            f"Esperado array de forma ({NUM_LANDMARKS}, 3), recebido {arr.shape}"
        )
    return arr


def normalize_landmarks(landmarks: Sequence[Sequence[float]]) -> list[list[float]]:
    """Normaliza os 21 pontos para invariância de translação e escala.

    - Origem no pulso (índice 0).
    - Escala dividida pela distância euclidiana entre pulso (0) e base do médio (9).
    """
    pts = _as_landmark_array(landmarks)
    centered = pts - pts[0]
    scale = float(np.linalg.norm(centered[9]))
    if scale < 1e-6:
        # Fallback caso o ponto 9 coincida com o pulso por ruído extremo.
        norms = np.linalg.norm(centered, axis=1)
        scale = float(np.max(norms))
        if scale < 1e-6:
            scale = 1.0
    normalized = centered / scale
    return normalized.tolist()


def compute_joint_angles(landmarks: Sequence[Sequence[float]]) -> list[float]:
    """Calcula os 15 ângulos internos das juntas dos 5 dedos em graus (0..180)."""
    pts = _as_landmark_array(landmarks)
    angles: list[float] = []
    for a, b, c in JOINT_TRIPLETS:
        v1 = pts[a] - pts[b]
        v2 = pts[c] - pts[b]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-8 or n2 < 1e-8:
            angles.append(180.0)
            continue
        cos_theta = float(np.dot(v1, v2) / (n1 * n2))
        cos_theta = max(-1.0, min(1.0, cos_theta))
        angles.append(math.degrees(math.acos(cos_theta)))
    return angles


def extract_pose_signature(
    landmarks: Sequence[Sequence[float]],
    handedness: str = "Any",
    name: str = "live",
) -> PoseSignature:
    """Gera uma PoseSignature a partir dos 21 landmarks brutos."""
    norm = normalize_landmarks(landmarks)
    angles = compute_joint_angles(norm)
    return PoseSignature(
        landmarks_norm=norm,
        joint_angles_deg=angles,
        handedness=handedness,
        name=name,
    )


def average_poses(
    poses: Iterable[PoseSignature],
    name: str = "passo_1",
    handedness: str | None = None,
) -> PoseSignature:
    """Calcula a assinatura média de vários frames para reduzir ruído no enroll."""
    pose_list = list(poses)
    if not pose_list:
        raise ValueError("Nenhuma amostra de pose fornecida para calcular a média.")

    lm_stack = np.asarray([p.landmarks_norm for p in pose_list], dtype=np.float64)
    ang_stack = np.asarray([p.joint_angles_deg for p in pose_list], dtype=np.float64)

    mean_lm = np.mean(lm_stack, axis=0)
    # Re-normaliza o resultado médio para manter escala exata 1.0 em 0->9.
    mean_lm_norm = normalize_landmarks(mean_lm.tolist())
    mean_angles = np.mean(ang_stack, axis=0).tolist()

    if handedness is None:
        counts: dict[str, int] = {}
        for p in pose_list:
            counts[p.handedness] = counts.get(p.handedness, 0) + 1
        resolved_handedness = max(counts.items(), key=lambda kv: kv[1])[0]
    else:
        resolved_handedness = handedness

    return PoseSignature(
        landmarks_norm=mean_lm_norm,
        joint_angles_deg=mean_angles,
        handedness=resolved_handedness,
        name=name,
    )


def compare_pose(
    live: PoseSignature,
    saved: PoseSignature,
    max_landmark_error: float = 0.14,
    max_angle_error_deg: float = 18.0,
    check_handedness: bool = False,
) -> MatchResult:
    """Compara uma pose ao vivo com uma pose cadastrada."""
    handedness_ok = True
    if check_handedness and saved.handedness not in ("Any", "", None):
        handedness_ok = live.handedness.lower() == saved.handedness.lower()

    live_lm = _as_landmark_array(live.landmarks_norm)
    saved_lm = _as_landmark_array(saved.landmarks_norm)
    dists = np.linalg.norm(live_lm - saved_lm, axis=1)
    landmark_error = float(np.mean(dists))

    live_ang = np.asarray(live.joint_angles_deg, dtype=np.float64)
    saved_ang = np.asarray(saved.joint_angles_deg, dtype=np.float64)
    if live_ang.shape != saved_ang.shape:
        raise ValueError(
            f"Quantidade de ângulos incompatível: {live_ang.shape} vs {saved_ang.shape}"
        )
    angle_error = float(np.mean(np.abs(live_ang - saved_ang)))

    is_match = (
        handedness_ok
        and landmark_error <= max_landmark_error
        and angle_error <= max_angle_error_deg
    )

    # Pontuação intuitiva 0..100% combinando ambos os erros normalizados pelo limiar.
    lm_ratio = landmark_error / max(max_landmark_error, 1e-6)
    ang_ratio = angle_error / max(max_angle_error_deg, 1e-6)
    combined_ratio = 0.5 * (lm_ratio + ang_ratio)
    score = max(0.0, min(100.0, (1.0 - 0.5 * combined_ratio) * 100.0))
    if not handedness_ok:
        score = min(score, 40.0)

    return MatchResult(
        landmark_error=landmark_error,
        angle_error_deg=angle_error,
        is_match=is_match,
        score_percent=score,
        handedness_ok=handedness_ok,
    )


class SequenceMatcher:
    """Máquina de estados para validar 1 ou N gestos em sequência com hold_time."""

    def __init__(
        self,
        sequence: Sequence[PoseSignature],
        max_landmark_error: float = 0.14,
        max_angle_error_deg: float = 18.0,
        hold_time_seconds: float = 0.4,
        sequence_timeout_seconds: float = 5.0,
        check_handedness: bool = False,
        grace_seconds: float = 0.15,
    ) -> None:
        if not sequence:
            raise ValueError("A sequência de gestos não pode estar vazia.")
        self.sequence = list(sequence)
        self.max_landmark_error = max_landmark_error
        self.max_angle_error_deg = max_angle_error_deg
        self.hold_time_seconds = max(0.0, hold_time_seconds)
        self.sequence_timeout_seconds = max(0.5, sequence_timeout_seconds)
        self.check_handedness = check_handedness
        self.grace_seconds = max(0.0, grace_seconds)

        self._step_index = 0
        self._hold_start: float | None = None
        self._last_good_time: float | None = None
        self._step_advanced_at: float | None = None
        self._unlocked = False

    def reset(self) -> None:
        self._step_index = 0
        self._hold_start = None
        self._last_good_time = None
        self._step_advanced_at = None
        self._unlocked = False

    def update(
        self,
        live_poses: Sequence[PoseSignature],
        now: float | None = None,
    ) -> SequenceStatus:
        """Atualiza o estado da sequência com as mãos detectadas no frame atual."""
        ts = time.monotonic() if now is None else now
        total = len(self.sequence)

        if self._unlocked:
            return SequenceStatus(
                step_index=total,
                total_steps=total,
                hold_progress=1.0,
                unlocked=True,
                last_match=None,
                step_name="concluido",
            )

        # Verifica timeout entre passos da sequência.
        if (
            self._step_index > 0
            and self._step_advanced_at is not None
            and (ts - self._step_advanced_at) > self.sequence_timeout_seconds
        ):
            self.reset()

        target = self.sequence[self._step_index]
        best_match: MatchResult | None = None

        for pose in live_poses:
            res = compare_pose(
                live=pose,
                saved=target,
                max_landmark_error=self.max_landmark_error,
                max_angle_error_deg=self.max_angle_error_deg,
                check_handedness=self.check_handedness,
            )
            if best_match is None or res.score_percent > best_match.score_percent:
                best_match = res

        if best_match is not None and best_match.is_match:
            if self._hold_start is None:
                self._hold_start = ts
            self._last_good_time = ts
            elapsed = ts - self._hold_start
            if self.hold_time_seconds <= 0.0:
                progress = 1.0
            else:
                progress = min(1.0, elapsed / self.hold_time_seconds)

            if elapsed >= self.hold_time_seconds:
                self._step_index += 1
                self._hold_start = None
                self._last_good_time = None
                self._step_advanced_at = ts
                if self._step_index >= total:
                    self._unlocked = True
                    return SequenceStatus(
                        step_index=total,
                        total_steps=total,
                        hold_progress=1.0,
                        unlocked=True,
                        last_match=best_match,
                        step_name=target.name,
                    )
                return SequenceStatus(
                    step_index=self._step_index,
                    total_steps=total,
                    hold_progress=0.0,
                    unlocked=False,
                    last_match=best_match,
                    step_name=self.sequence[self._step_index].name,
                )

            return SequenceStatus(
                step_index=self._step_index,
                total_steps=total,
                hold_progress=progress,
                unlocked=False,
                last_match=best_match,
                step_name=target.name,
            )

        # Sem match neste frame: tolera breves falhas de 1-2 frames (grace_seconds).
        if (
            self._hold_start is not None
            and self._last_good_time is not None
            and (ts - self._last_good_time) <= self.grace_seconds
        ):
            elapsed = self._last_good_time - self._hold_start
            progress = (
                min(1.0, elapsed / self.hold_time_seconds)
                if self.hold_time_seconds > 0
                else 0.0
            )
        else:
            self._hold_start = None
            self._last_good_time = None
            progress = 0.0

        return SequenceStatus(
            step_index=self._step_index,
            total_steps=total,
            hold_progress=progress,
            unlocked=False,
            last_match=best_match,
            step_name=target.name,
        )
