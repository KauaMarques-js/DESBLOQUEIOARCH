"""Leitura e escrita de config.toml e gestos.json em ~/.config/desbloqueio-arch."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import tomllib

from .geometry import PoseSignature
from .gestures import GestureStep

APP_NAME = "desbloqueio-arch"

DEFAULT_CONFIG_TOML = """\
[camera]
device_index = 0
fps = 15
timeout_seconds = 30          # Desliga a câmera se ninguém aparecer em 30s (0 = sem limite)
width = 640
height = 480
mirror = true

[matching]
max_landmark_error = 0.14     # Tolerância dos 21 pontos normalizados (modo legado)
max_angle_error_deg = 18.0    # Tolerância média dos ângulos das juntas (modo legado)
hold_time_seconds = 0.3       # Tempo mantendo o gesto estável para confirmar
sequence_timeout_seconds = 8.0
check_handedness = false      # true exige a mesma mão (Left/Right) no modo legado
min_detection_confidence = 0.6
min_tracking_confidence = 0.6

[system]
unlock_command = "loginctl unlock-session"
model_path = ""               # Vazio = detecta automaticamente /usr/share/desbloqueio-arch/hand_landmarker.task
lockscreen_preview = true     # Atualiza preview em RAM (/dev/shm) para o overlay da tela de bloqueio do KDE
"""


@dataclass
class CameraConfig:
    device_index: int = 0
    fps: int = 15
    timeout_seconds: float = 30.0
    width: int = 640
    height: int = 480
    mirror: bool = True


@dataclass
class MatchingConfig:
    max_landmark_error: float = 0.14
    max_angle_error_deg: float = 18.0
    hold_time_seconds: float = 0.3
    sequence_timeout_seconds: float = 8.0
    check_handedness: bool = False
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.6


@dataclass
class SystemConfig:
    unlock_command: str = "loginctl unlock-session"
    model_path: str = ""
    lockscreen_preview: bool = True


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    system: SystemConfig = field(default_factory=SystemConfig)


def get_config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / APP_NAME


def get_data_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / APP_NAME


def get_config_path() -> Path:
    return get_config_dir() / "config.toml"


def get_gestures_path() -> Path:
    return get_config_dir() / "gestos.json"


def get_preview_dir() -> Path:
    """Diretório em RAM (/dev/shm) para preview efêmero na tela de bloqueio."""
    return Path("/dev/shm") / f"{APP_NAME}-{os.getuid()}"


def get_preview_image_path() -> Path:
    return get_preview_dir() / "preview.jpg"


def ensure_default_config(overwrite: bool = False) -> Path:
    """Cria ~/.config/desbloqueio-arch/config.toml caso ainda não exista."""
    cfg_dir = get_config_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = get_config_path()
    if overwrite or not cfg_path.exists():
        cfg_path.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
    return cfg_path


def load_config(path: Path | None = None) -> AppConfig:
    """Carrega config.toml com fallback para valores padrão."""
    cfg_path = path or get_config_path()
    config = AppConfig()
    if not cfg_path.exists():
        return config

    with cfg_path.open("rb") as fh:
        raw = tomllib.load(fh)

    cam = raw.get("camera", {})
    config.camera = CameraConfig(
        device_index=int(cam.get("device_index", config.camera.device_index)),
        fps=max(1, int(cam.get("fps", config.camera.fps))),
        timeout_seconds=float(cam.get("timeout_seconds", config.camera.timeout_seconds)),
        width=int(cam.get("width", config.camera.width)),
        height=int(cam.get("height", config.camera.height)),
        mirror=bool(cam.get("mirror", config.camera.mirror)),
    )

    match = raw.get("matching", {})
    config.matching = MatchingConfig(
        max_landmark_error=float(
            match.get("max_landmark_error", config.matching.max_landmark_error)
        ),
        max_angle_error_deg=float(
            match.get("max_angle_error_deg", config.matching.max_angle_error_deg)
        ),
        hold_time_seconds=float(
            match.get("hold_time_seconds", config.matching.hold_time_seconds)
        ),
        sequence_timeout_seconds=float(
            match.get(
                "sequence_timeout_seconds", config.matching.sequence_timeout_seconds
            )
        ),
        check_handedness=bool(
            match.get("check_handedness", config.matching.check_handedness)
        ),
        min_detection_confidence=float(
            match.get(
                "min_detection_confidence", config.matching.min_detection_confidence
            )
        ),
        min_tracking_confidence=float(
            match.get(
                "min_tracking_confidence", config.matching.min_tracking_confidence
            )
        ),
    )

    sys_cfg = raw.get("system", {})
    config.system = SystemConfig(
        unlock_command=str(sys_cfg.get("unlock_command", config.system.unlock_command)),
        model_path=str(sys_cfg.get("model_path", config.system.model_path)),
        lockscreen_preview=bool(
            sys_cfg.get("lockscreen_preview", config.system.lockscreen_preview)
        ),
    )
    return config


@dataclass(frozen=True)
class EnrolledProfile:
    """Perfil de desbloqueio carregado de gestos.json (gestos padronizados v2 ou landmarks v1)."""

    mode: str  # "gestures" ou "landmarks"
    gesture_steps: list[GestureStep] = field(default_factory=list)
    landmark_poses: list[PoseSignature] = field(default_factory=list)

    @property
    def step_count(self) -> int:
        return len(self.gesture_steps) if self.mode == "gestures" else len(self.landmark_poses)


def save_gesture_sequence(
    sequence: list[GestureStep],
    path: Path | None = None,
) -> Path:
    """Salva uma sequência de gestos padronizados em gestos.json (v2, permissão 0600)."""
    if not sequence:
        raise ValueError("Não é possível salvar uma sequência vazia.")

    target = path or get_gestures_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 2,
        "mode": "gestures",
        "sequence": [step.to_dict() for step in sequence],
    }
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def load_profile(path: Path | None = None) -> EnrolledProfile:
    """Carrega gestos.json detectando automaticamente modo padronizado (v2) ou landmarks (v1)."""
    target = path or get_gestures_path()
    if not target.exists():
        raise FileNotFoundError(
            f"Arquivo de gestos não encontrado em {target}. "
            "Execute 'desbloqueio-arch enroll' primeiro."
        )
    raw = json.loads(target.read_text(encoding="utf-8"))
    seq = raw.get("sequence", [])
    if not seq:
        raise ValueError(f"Nenhum gesto cadastrado em {target}.")

    if raw.get("mode") == "gestures" or (isinstance(seq[0], dict) and "gesture" in seq[0]):
        return EnrolledProfile(
            mode="gestures",
            gesture_steps=[GestureStep.from_dict(item) for item in seq],
        )

    return EnrolledProfile(
        mode="landmarks",
        landmark_poses=[PoseSignature.from_dict(item) for item in seq],
    )


def save_gestures(
    sequence: list[PoseSignature],
    path: Path | None = None,
) -> Path:
    """Salva a sequência de gestos em gestos.json (permissão 0600)."""
    if not sequence:
        raise ValueError("Não é possível salvar uma sequência vazia.")

    target = path or get_gestures_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "sequence": [pose.to_dict() for pose in sequence],
    }
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def load_gestures(path: Path | None = None) -> list[PoseSignature]:
    """Lê a sequência de gestos cadastrados em gestos.json."""
    target = path or get_gestures_path()
    if not target.exists():
        raise FileNotFoundError(
            f"Arquivo de gestos não encontrado em {target}. "
            "Execute 'desbloqueio-arch enroll' primeiro."
        )
    raw = json.loads(target.read_text(encoding="utf-8"))
    seq = raw.get("sequence", [])
    if not seq:
        raise ValueError(f"Nenhuma pose cadastrada em {target}.")
    return [PoseSignature.from_dict(item) for item in seq]


def resolve_model_path(configured_path: str = "") -> Path | None:
    """Localiza o arquivo hand_landmarker.task instalado no sistema ou no usuário."""
    candidates: list[Path] = []
    if configured_path:
        candidates.append(Path(configured_path).expanduser())
    env_model = os.environ.get("DESBLOQUEIO_ARCH_MODEL")
    if env_model:
        candidates.append(Path(env_model).expanduser())

    candidates.extend(
        [
            get_data_dir() / "hand_landmarker.task",
            Path("/usr/share/desbloqueio-arch/hand_landmarker.task"),
            Path("/usr/local/share/desbloqueio-arch/hand_landmarker.task"),
            Path.cwd() / "hand_landmarker.task",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None
