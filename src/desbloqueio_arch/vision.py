"""Captura de webcam com OpenCV e extração dos 21 landmarks com MediaPipe Hands.

Suporta a API moderna MediaPipe Tasks (HandLandmarker, compatível com Python 3.14
e mediapipe >= 0.10.21) com fallback automático para a API legada mp.solutions.hands.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
import urllib.request

import cv2
import numpy as np

from .geometry import HAND_CONNECTIONS, PoseSignature, extract_pose_signature
from .gestures import GestureClassification, classify_gesture
from .storage import CameraConfig, MatchingConfig, get_data_dir, resolve_model_path

logger = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass(frozen=True)
class HandDetection:
    """Resultado de uma mão detectada em um frame."""

    raw_landmarks: list[tuple[float, float, float]]  # coordenadas normalizadas [0..1] da imagem
    signature: PoseSignature
    handedness: str
    score: float
    gesture: GestureClassification


def ensure_model_file(configured_path: str = "", allow_download: bool = False) -> Path:
    """Retorna o caminho do hand_landmarker.task, baixando se permitido."""
    found = resolve_model_path(configured_path)
    if found is not None:
        return found

    if not allow_download:
        raise FileNotFoundError(
            "Modelo 'hand_landmarker.task' não encontrado. "
            "Instale o pacote pelo PKGBUILD ou execute 'desbloqueio-arch enroll' "
            "para baixar o modelo em ~/.local/share/desbloqueio-arch/."
        )

    dest_dir = get_data_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "hand_landmarker.task"
    tmp = dest.with_suffix(".task.part")
    logger.info("Baixando modelo hand_landmarker.task para %s ...", dest)
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(dest)
    return dest


def draw_hand_skeleton(
    frame_bgr: np.ndarray,
    detections: list[HandDetection],
    line_color: tuple[int, int, int] = (0, 230, 118),
    point_color: tuple[int, int, int] = (0, 140, 255),
) -> np.ndarray:
    """Desenha os 21 landmarks e conexões anatômicas no frame BGR."""
    out = frame_bgr.copy()
    height, width = out.shape[:2]

    for det in detections:
        pixels = [
            (int(lm[0] * width), int(lm[1] * height)) for lm in det.raw_landmarks
        ]
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(out, pixels[start_idx], pixels[end_idx], line_color, 2, cv2.LINE_AA)
        for idx, pt in enumerate(pixels):
            radius = 5 if idx in (0, 4, 8, 12, 16, 20) else 3
            cv2.circle(out, pt, radius, point_color, -1, cv2.LINE_AA)

        # Rótulo do gesto reconhecido próximo ao pulso
        wrist_x, wrist_y = pixels[0]
        if det.gesture.gesture_id is not None:
            tag = det.gesture.label
            tag_color = (0, 255, 130)
        else:
            tag = f"{det.handedness}"
            tag_color = (220, 225, 235)
        cv2.putText(
            out,
            tag,
            (max(8, wrist_x - 36), min(height - 10, wrist_y + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            tag_color,
            2,
            cv2.LINE_AA,
        )
    return out


class HandDetector:
    """Wrapper unificado para MediaPipe Tasks (HandLandmarker) e legado (solutions.hands)."""

    def __init__(
        self,
        matching_cfg: MatchingConfig,
        model_path: str = "",
        max_num_hands: int = 2,
        allow_download: bool = False,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self._mode = "unknown"
        self._landmarker = None
        self._legacy_hands = None
        self._last_ts_ms = 0

        # Prefere a API moderna MediaPipe Tasks (compatível com Python 3.14 / mediapipe >= 0.10.21)
        has_tasks = hasattr(mp, "tasks") and hasattr(mp.tasks, "vision")
        if has_tasks:
            resolved_model = ensure_model_file(
                configured_path=model_path,
                allow_download=allow_download,
            )
            base_kwargs: dict = {"model_asset_path": str(resolved_model)}
            delegate_enum = getattr(mp.tasks.BaseOptions, "Delegate", None)
            if delegate_enum is not None and hasattr(delegate_enum, "CPU"):
                base_kwargs["delegate"] = delegate_enum.CPU
            base_options = mp.tasks.BaseOptions(**base_kwargs)
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=matching_cfg.min_detection_confidence,
                min_hand_presence_confidence=matching_cfg.min_detection_confidence,
                min_tracking_confidence=matching_cfg.min_tracking_confidence,
            )
            # Workaround para MediaPipe LiteRT 1.4 no Linux/Wayland:
            # remover XDG_RUNTIME_DIR apenas durante create_from_options evita SIGKILL
            # ao inicializar o runtime CPU mantendo D-Bus e GUI intactos no processo.
            saved_xdg_runtime = os.environ.pop("XDG_RUNTIME_DIR", None)
            try:
                self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(
                    options
                )
            finally:
                if saved_xdg_runtime is not None:
                    os.environ["XDG_RUNTIME_DIR"] = saved_xdg_runtime
            self._mode = "tasks"
            logger.debug("HandDetector inicializado via MediaPipe Tasks (%s)", resolved_model)
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._legacy_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=matching_cfg.min_detection_confidence,
                min_tracking_confidence=matching_cfg.min_tracking_confidence,
            )
            self._mode = "solutions"
            logger.debug("HandDetector inicializado via MediaPipe solutions.hands")
        else:
            raise RuntimeError(
                "Instalação do MediaPipe incompatível: nem 'mediapipe.tasks.vision' "
                "nem 'mediapipe.solutions.hands' encontrados."
            )

    def detect(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        """Extrai as mãos, gestos padronizados e assinaturas geométricas de um frame BGR."""
        h, w = frame_bgr.shape[:2]
        aspect_ratio = float(w) / float(max(1, h))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections: list[HandDetection] = []

        if self._mode == "tasks" and self._landmarker is not None:
            now_ms = int(time.monotonic() * 1000)
            if now_ms <= self._last_ts_ms:
                now_ms = self._last_ts_ms + 1
            self._last_ts_ms = now_ms

            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=rgb,
            )
            result = self._landmarker.detect_for_video(mp_image, now_ms)
            hand_landmarks_list = result.hand_landmarks or []
            handedness_list = result.handedness or []

            for idx, lm_list in enumerate(hand_landmarks_list):
                raw = [(float(lm.x), float(lm.y), float(lm.z)) for lm in lm_list]
                label = "Any"
                score = 1.0
                if idx < len(handedness_list) and handedness_list[idx]:
                    top = handedness_list[idx][0]
                    label = str(top.category_name or "Any")
                    score = float(top.score)
                sig = extract_pose_signature(raw, handedness=label)
                gesture = classify_gesture(raw, aspect_ratio=aspect_ratio)
                detections.append(
                    HandDetection(
                        raw_landmarks=raw,
                        signature=sig,
                        handedness=label,
                        score=score,
                        gesture=gesture,
                    )
                )
        elif self._mode == "solutions" and self._legacy_hands is not None:
            result = self._legacy_hands.process(rgb)
            if result.multi_hand_landmarks:
                handedness_list = result.multi_handedness or []
                for idx, lm_set in enumerate(result.multi_hand_landmarks):
                    raw = [
                        (float(lm.x), float(lm.y), float(lm.z))
                        for lm in lm_set.landmark
                    ]
                    label = "Any"
                    score = 1.0
                    if idx < len(handedness_list):
                        cls = handedness_list[idx].classification[0]
                        label = str(cls.label or "Any")
                        score = float(cls.score)
                    sig = extract_pose_signature(raw, handedness=label)
                    gesture = classify_gesture(raw, aspect_ratio=aspect_ratio)
                    detections.append(
                        HandDetection(
                            raw_landmarks=raw,
                            signature=sig,
                            handedness=label,
                            score=score,
                            gesture=gesture,
                        )
                    )

        return detections

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        if self._legacy_hands is not None:
            try:
                self._legacy_hands.close()
            except Exception:
                pass
            self._legacy_hands = None


class HandCamera:
    """Context manager que garante abertura e encerramento limpo de /dev/videoN."""

    def __init__(
        self,
        camera_cfg: CameraConfig,
        matching_cfg: MatchingConfig,
        model_path: str = "",
        allow_download: bool = False,
    ) -> None:
        self.camera_cfg = camera_cfg
        self.matching_cfg = matching_cfg
        self.model_path = model_path
        self.allow_download = allow_download
        self._cap: cv2.VideoCapture | None = None
        self._detector: HandDetector | None = None

    def open(self) -> "HandCamera":
        # Tenta V4L2 primeiro no Linux para encerramento imediato do LED da webcam.
        cap = cv2.VideoCapture(self.camera_cfg.device_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_cfg.device_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Não foi possível abrir a câmera /dev/video{self.camera_cfg.device_index}."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self.camera_cfg.fps)
        # Mantém buffer mínimo para reduzir latência de reconhecimento.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        try:
            detector = HandDetector(
                matching_cfg=self.matching_cfg,
                model_path=self.model_path,
                allow_download=self.allow_download,
            )
        except Exception:
            cap.release()
            raise

        self._cap = cap
        self._detector = detector
        return self

    def read(self) -> tuple[np.ndarray | None, list[HandDetection]]:
        if self._cap is None or self._detector is None:
            raise RuntimeError("HandCamera não está aberta.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None, []
        if self.camera_cfg.mirror:
            frame = cv2.flip(frame, 1)
        detections = self._detector.detect(frame)
        return frame, detections

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def __enter__(self) -> "HandCamera":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
