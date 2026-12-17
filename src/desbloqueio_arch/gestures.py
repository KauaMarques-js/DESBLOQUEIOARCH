"""Classificador de gestos padronizados da mão sobre os 21 landmarks do MediaPipe.

Reconhece instantaneamente gestos sem depender da posição, distância ou inclinação
exata da mão, usando anatomia dos dedos (extensão por ângulos das juntas + razão
de distância ao pulso) e geometria do polegar/pinça.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np

from .geometry import NUM_LANDMARKS


@dataclass(frozen=True)
class GestureInfo:
    """Metadados de um gesto padronizado suportado."""

    id: str
    label: str
    description: str


GESTURE_CATALOG: dict[str, GestureInfo] = {
    "joia": GestureInfo("joia", "JOINHA", "Polegar para cima, demais dedos fechados"),
    "deslike": GestureInfo("deslike", "DESLIKE", "Polegar para baixo, demais dedos fechados"),
    "ok": GestureInfo("ok", "OK", "Polegar e indicador unidos em circulo, outros 3 esticados"),
    "paz": GestureInfo("paz", "PAZ", "Indicador e medio esticados (V / 2)"),
    "mao_aberta": GestureInfo("mao_aberta", "MAO ABERTA", "Todos os 5 dedos esticados"),
    "punho": GestureInfo("punho", "PUNHO", "Mao fechada com todos os dedos dobrados"),
    "apontar": GestureInfo("apontar", "APONTAR", "Apenas o indicador esticado (1)"),
    "tres": GestureInfo("tres", "TRES", "Indicador, medio e anelar esticados (3)"),
    "quatro": GestureInfo("quatro", "QUATRO", "Quatro dedos esticados, polegar dobrado (4)"),
    "rock": GestureInfo("rock", "ROCK", "Indicador e minimo esticados, polegar dobrado"),
    "eu_te_amo": GestureInfo("eu_te_amo", "EU TE AMO", "Polegar, indicador e minimo esticados"),
    "shaka": GestureInfo("shaka", "SHAKA", "Polegar e minimo esticados (hang loose)"),
}

# Aliases amigáveis para uso na CLI (--gestos)
GESTURE_ALIASES: dict[str, str] = {
    "joinha": "joia",
    "like": "joia",
    "thumb_up": "joia",
    "dislike": "deslike",
    "thumb_down": "deslike",
    "v": "paz",
    "dois": "paz",
    "2": "paz",
    "victory": "paz",
    "aberta": "mao_aberta",
    "cinco": "mao_aberta",
    "5": "mao_aberta",
    "open_palm": "mao_aberta",
    "fechada": "punho",
    "zero": "punho",
    "0": "punho",
    "fist": "punho",
    "um": "apontar",
    "1": "apontar",
    "indicador": "apontar",
    "3": "tres",
    "4": "quatro",
    "hang_loose": "shaka",
    "iloveyou": "eu_te_amo",
}


def resolve_gesture_id(name: str) -> str:
    """Normaliza nome/alias de gesto para um ID válido do catálogo."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = GESTURE_ALIASES.get(key, key)
    if key not in GESTURE_CATALOG:
        valid = ", ".join(GESTURE_CATALOG.keys())
        raise ValueError(f"Gesto desconhecido '{name}'. Gestos validos: {valid}")
    return key


def gesture_label(gesture_id: str) -> str:
    info = GESTURE_CATALOG.get(gesture_id)
    return info.label if info else gesture_id.upper()


@dataclass(frozen=True)
class FingerStates:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool


@dataclass(frozen=True)
class GestureClassification:
    """Resultado da classificação de uma mão em um frame."""

    gesture_id: str | None  # None se a pose não corresponder a nenhum gesto padronizado
    label: str
    confidence: float
    fingers: FingerStates


@dataclass(frozen=True)
class GestureStep:
    """Um passo em uma sequência de gestos padronizados."""

    gesture: str
    name: str = "passo_1"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "gesture": self.gesture,
            "label": gesture_label(self.gesture),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GestureStep":
        gid = resolve_gesture_id(str(data["gesture"]))
        return cls(
            gesture=gid,
            name=str(data.get("name", gid)),
        )


@dataclass(frozen=True)
class GestureSequenceStatus:
    """Estado atual da máquina de estados para sequência de gestos padronizados."""

    step_index: int
    total_steps: int
    expected_gesture: str
    expected_label: str
    detected_gesture: str | None
    detected_label: str
    hold_progress: float
    is_match: bool
    unlocked: bool
    waiting_release: bool
    step_name: str


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Ângulo interno no vértice b (em graus, 0..180)."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 180.0
    cos_t = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
    return math.degrees(math.acos(cos_t))


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def _is_finger_extended(
    pts: np.ndarray, mcp: int, pip: int, dip: int, tip: int
) -> bool:
    """Determina se um dedo (indicador..mínimo) está esticado (invariante à rotação)."""
    ang_pip = _angle_deg(pts[mcp], pts[pip], pts[dip])
    ang_dip = _angle_deg(pts[pip], pts[dip], pts[tip])
    d_tip = _dist2d(pts[0], pts[tip])
    d_pip = _dist2d(pts[0], pts[pip])
    d_mcp = _dist2d(pts[0], pts[mcp])

    if d_tip <= d_pip * 1.04:
        return False
    if d_tip <= d_mcp * 1.22:
        return False
    return ang_pip >= 132.0 and ang_dip >= 128.0


def _is_finger_clearly_curled(
    pts: np.ndarray, mcp: int, pip: int, dip: int, tip: int
) -> bool:
    """Verifica se o dedo está claramente dobrado."""
    ang_pip = _angle_deg(pts[mcp], pts[pip], pts[dip])
    d_tip = _dist2d(pts[0], pts[tip])
    d_pip = _dist2d(pts[0], pts[pip])
    return d_tip <= d_pip * 1.08 or ang_pip < 125.0


def classify_gesture(
    raw_landmarks: Sequence[Sequence[float]],
    aspect_ratio: float = 4.0 / 3.0,
) -> GestureClassification:
    """Classifica os 21 landmarks normalizados de imagem [0..1] em um gesto padronizado."""
    arr = np.asarray(raw_landmarks, dtype=np.float64)
    if arr.shape != (NUM_LANDMARKS, 3):
        raise ValueError(
            f"Esperado ({NUM_LANDMARKS}, 3), recebido {arr.shape}"
        )

    # Corrige proporção da imagem (width/height) para distâncias e ângulos 2D reais.
    pts = arr.copy()
    pts[:, 0] *= float(aspect_ratio)
    pts[:, 2] *= float(aspect_ratio)

    palm_len = _dist2d(pts[0], pts[9])
    if palm_len < 1e-5:
        palm_len = max(_dist2d(pts[0], pts[5]), _dist2d(pts[0], pts[17]), 1e-4)

    index_ext = _is_finger_extended(pts, 5, 6, 7, 8)
    middle_ext = _is_finger_extended(pts, 9, 10, 11, 12)
    ring_ext = _is_finger_extended(pts, 13, 14, 15, 16)
    pinky_ext = _is_finger_extended(pts, 17, 18, 19, 20)

    # Geometria do polegar (invariante à mão esquerda/direita e posição)
    ang_thumb_ip = _angle_deg(pts[2], pts[3], pts[4])
    ang_thumb_mcp = _angle_deg(pts[1], pts[2], pts[3])
    d_thumb_to_index_mcp = _dist2d(pts[4], pts[5]) / palm_len
    d_thumb_to_pinky_mcp = _dist2d(pts[4], pts[17]) / palm_len
    d_thumb_len = _dist2d(pts[2], pts[4]) / palm_len
    d_pinch = _dist2d(pts[4], pts[8]) / palm_len

    thumb_ext = (
        ang_thumb_ip >= 132.0
        and ang_thumb_mcp >= 125.0
        and d_thumb_to_index_mcp >= 0.42
        and d_thumb_to_pinky_mcp >= 0.85
        and d_thumb_len >= 0.42
    )

    fingers = FingerStates(
        thumb=thumb_ext,
        index=index_ext,
        middle=middle_ext,
        ring=ring_ext,
        pinky=pinky_ext,
    )

    # 1. OK: ponta do polegar tocando ponta do indicador + médio, anelar e mínimo esticados
    if d_pinch <= 0.40 and middle_ext and ring_ext and pinky_ext:
        return GestureClassification("ok", gesture_label("ok"), 0.95, fingers)

    # 2. Quatro dedos fechados: JOINHA, DESLIKE ou PUNHO
    if not index_ext and not middle_ext and not ring_ext and not pinky_ext:
        v_thumb = pts[4, :2] - pts[2, :2]
        v_len = float(np.linalg.norm(v_thumb))
        thumb_sticking_out = (
            ang_thumb_ip >= 130.0
            and d_thumb_to_index_mcp >= 0.38
            and d_thumb_len >= 0.40
            and v_len > 1e-5
        )
        if thumb_sticking_out:
            # Em coordenadas de imagem, y menor = para cima; y maior = para baixo.
            dy_norm = v_thumb[1] / v_len
            if dy_norm <= -0.55 and pts[4, 1] < pts[5, 1]:
                return GestureClassification("joia", gesture_label("joia"), 0.96, fingers)
            if dy_norm >= 0.55 and pts[4, 1] > pts[5, 1]:
                return GestureClassification("deslike", gesture_label("deslike"), 0.96, fingers)

        # Todos os 4 dedos claramente dobrados e polegar recolhido -> PUNHO
        all_curled = (
            _is_finger_clearly_curled(pts, 5, 6, 7, 8)
            and _is_finger_clearly_curled(pts, 9, 10, 11, 12)
            and _is_finger_clearly_curled(pts, 13, 14, 15, 16)
            and _is_finger_clearly_curled(pts, 17, 18, 19, 20)
        )
        if all_curled and not thumb_ext:
            return GestureClassification("punho", gesture_label("punho"), 0.93, fingers)

        return GestureClassification(None, "...", 0.0, fingers)

    # 3. Mão aberta (5 dedos) vs Quatro (4 dedos, polegar dobrado)
    if index_ext and middle_ext and ring_ext and pinky_ext:
        if thumb_ext:
            return GestureClassification("mao_aberta", gesture_label("mao_aberta"), 0.95, fingers)
        return GestureClassification("quatro", gesture_label("quatro"), 0.92, fingers)

    # 4. Três (indicador, médio e anelar esticados; mínimo fechado)
    if index_ext and middle_ext and ring_ext and not pinky_ext:
        return GestureClassification("tres", gesture_label("tres"), 0.92, fingers)

    # 5. Paz (indicador e médio esticados; anelar e mínimo fechados)
    if index_ext and middle_ext and not ring_ext and not pinky_ext:
        return GestureClassification("paz", gesture_label("paz"), 0.95, fingers)

    # 6. Apontar (só indicador esticado)
    if index_ext and not middle_ext and not ring_ext and not pinky_ext:
        return GestureClassification("apontar", gesture_label("apontar"), 0.94, fingers)

    # 7. Rock vs Eu Te Amo (indicador e mínimo esticados; médio e anelar fechados)
    if index_ext and not middle_ext and not ring_ext and pinky_ext:
        if thumb_ext:
            return GestureClassification("eu_te_amo", gesture_label("eu_te_amo"), 0.93, fingers)
        return GestureClassification("rock", gesture_label("rock"), 0.93, fingers)

    # 8. Shaka / Hang Loose (polegar e mínimo esticados; indicador, médio e anelar fechados)
    if thumb_ext and not index_ext and not middle_ext and not ring_ext and pinky_ext:
        return GestureClassification("shaka", gesture_label("shaka"), 0.94, fingers)

    return GestureClassification(None, "...", 0.0, fingers)


class GestureSequenceMatcher:
    """Máquina de estados para validar 1 ou N gestos padronizados em sequência."""

    def __init__(
        self,
        sequence: Sequence[GestureStep],
        hold_time_seconds: float = 0.3,
        sequence_timeout_seconds: float = 8.0,
        grace_seconds: float = 0.2,
    ) -> None:
        if not sequence:
            raise ValueError("A sequência de gestos não pode estar vazia.")
        self.sequence = list(sequence)
        self.hold_time_seconds = max(0.0, hold_time_seconds)
        self.sequence_timeout_seconds = max(1.0, sequence_timeout_seconds)
        self.grace_seconds = max(0.0, grace_seconds)

        self._step_index = 0
        self._hold_start: float | None = None
        self._last_good_time: float | None = None
        self._step_advanced_at: float | None = None
        self._waiting_release_for: str | None = None
        self._unlocked = False

    def reset(self) -> None:
        self._step_index = 0
        self._hold_start = None
        self._last_good_time = None
        self._step_advanced_at = None
        self._waiting_release_for = None
        self._unlocked = False

    def update(
        self,
        detected_gestures: Sequence[str | None],
        now: float | None = None,
    ) -> GestureSequenceStatus:
        """Atualiza o estado com os gestos detectados no frame atual."""
        ts = time.monotonic() if now is None else now
        total = len(self.sequence)

        if self._unlocked:
            last_step = self.sequence[-1]
            return GestureSequenceStatus(
                step_index=total,
                total_steps=total,
                expected_gesture=last_step.gesture,
                expected_label=gesture_label(last_step.gesture),
                detected_gesture=last_step.gesture,
                detected_label=gesture_label(last_step.gesture),
                hold_progress=1.0,
                is_match=True,
                unlocked=True,
                waiting_release=False,
                step_name="concluido",
            )

        if (
            self._step_index > 0
            and self._step_advanced_at is not None
            and (ts - self._step_advanced_at) > self.sequence_timeout_seconds
        ):
            self.reset()

        target = self.sequence[self._step_index]
        target_id = target.gesture
        valid_detected = [g for g in detected_gestures if g is not None]
        has_target = target_id in valid_detected
        primary_detected = target_id if has_target else (valid_detected[0] if valid_detected else None)
        primary_label = gesture_label(primary_detected) if primary_detected else "..."

        # Se dois passos consecutivos tiverem o MESMO gesto, exige soltar brevemente antes do próximo.
        if self._waiting_release_for is not None:
            if self._waiting_release_for in valid_detected:
                return GestureSequenceStatus(
                    step_index=self._step_index,
                    total_steps=total,
                    expected_gesture=target_id,
                    expected_label=gesture_label(target_id),
                    detected_gesture=primary_detected,
                    detected_label=primary_label,
                    hold_progress=0.0,
                    is_match=False,
                    unlocked=False,
                    waiting_release=True,
                    step_name=target.name,
                )
            self._waiting_release_for = None

        if has_target:
            if self._hold_start is None:
                self._hold_start = ts
            self._last_good_time = ts
            elapsed = ts - self._hold_start
            progress = 1.0 if self.hold_time_seconds <= 0.0 else min(1.0, elapsed / self.hold_time_seconds)

            if elapsed >= self.hold_time_seconds:
                prev_gesture = target_id
                self._step_index += 1
                self._hold_start = None
                self._last_good_time = None
                self._step_advanced_at = ts

                if self._step_index >= total:
                    self._unlocked = True
                    return GestureSequenceStatus(
                        step_index=total,
                        total_steps=total,
                        expected_gesture=target_id,
                        expected_label=gesture_label(target_id),
                        detected_gesture=target_id,
                        detected_label=gesture_label(target_id),
                        hold_progress=1.0,
                        is_match=True,
                        unlocked=True,
                        waiting_release=False,
                        step_name=target.name,
                    )

                next_step = self.sequence[self._step_index]
                if next_step.gesture == prev_gesture:
                    self._waiting_release_for = prev_gesture

                return GestureSequenceStatus(
                    step_index=self._step_index,
                    total_steps=total,
                    expected_gesture=next_step.gesture,
                    expected_label=gesture_label(next_step.gesture),
                    detected_gesture=primary_detected,
                    detected_label=primary_label,
                    hold_progress=0.0,
                    is_match=True,
                    unlocked=False,
                    waiting_release=(self._waiting_release_for is not None),
                    step_name=next_step.name,
                )

            return GestureSequenceStatus(
                step_index=self._step_index,
                total_steps=total,
                expected_gesture=target_id,
                expected_label=gesture_label(target_id),
                detected_gesture=target_id,
                detected_label=gesture_label(target_id),
                hold_progress=progress,
                is_match=True,
                unlocked=False,
                waiting_release=False,
                step_name=target.name,
            )

        # Sem match neste frame: tolera breves oscilações (grace_seconds)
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

        return GestureSequenceStatus(
            step_index=self._step_index,
            total_steps=total,
            expected_gesture=target_id,
            expected_label=gesture_label(target_id),
            detected_gesture=primary_detected,
            detected_label=primary_label,
            hold_progress=progress,
            is_match=False,
            unlocked=False,
            waiting_release=False,
            step_name=target.name,
        )
