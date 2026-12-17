"""Overlay nativo de preview da câmera na tela de bloqueio do KDE Plasma 6 (Wayland).

No Wayland (ext-session-lock-v1), janelas externas não podem desenhar sobre o
kscreenlocker. Por isso:
1. O worker `_recognize` renderiza um preview compacto em RAM (/dev/shm) com o
   esqueleto dos 21 pontos, progresso dos passos e barra de hold_time.
2. Um override leve em ~/.local/share/plasma/shells/org.kde.plasma.desktop/
   (com symlinks para todos os arquivos originais do KDE, alterando apenas
   LockScreen.qml + DesbloqueioArchOverlay.qml) exibe esse preview em tempo real
   no canto da tela de bloqueio e some automaticamente quando a câmera desliga.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
from typing import TYPE_CHECKING

from .storage import AppConfig, get_preview_dir, get_preview_image_path

if TYPE_CHECKING:
    import numpy as np
    from .geometry import SequenceStatus
    from .gestures import GestureSequenceStatus
    from .vision import HandDetection

logger = logging.getLogger(__name__)

SYSTEM_PLASMA_SHELL_DIR = Path("/usr/share/plasma/shells/org.kde.plasma.desktop")
USER_PLASMA_SHELL_DIR = (
    Path.home() / ".local" / "share" / "plasma" / "shells" / "org.kde.plasma.desktop"
)
MARKER_FILE = ".desbloqueio-arch-overlay"


def _build_lockscreen_qml() -> str:
    return """\
/*
    Override gerado pelo DESBLOQUEIOARCH.
    Mantém o LockScreenUi oficial do KDE Plasma 6 intacto e adiciona apenas
    o card flutuante com preview da câmera em RAM enquanto o daemon estiver ativo.
*/

import QtQuick

Item {
    id: root
    property bool debug: false
    property string notification
    signal clearPassword()
    signal notificationRepeated()

    // Propriedade exigida pelo kscreenlocker
    property bool viewVisible: false

    LayoutMirroring.enabled: Application.layoutDirection === Qt.RightToLeft
    LayoutMirroring.childrenInherit: true

    implicitWidth: 800
    implicitHeight: 600

    LockScreenUi {
        anchors.fill: parent
    }

    DesbloqueioArchOverlay {
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 28
        z: 999
    }
}
"""


def _build_overlay_qml(preview_image_path: Path) -> str:
    preview_url = preview_image_path.as_uri()
    return f"""\
import QtQuick

Item {{
    id: overlay
    property int frameTick: 0
    readonly property string previewUrl: "{preview_url}"

    width: 384
    height: 288
    visible: previewImg.status === Image.Ready

    Rectangle {{
        anchors.fill: parent
        radius: 14
        color: "#D912151C"
        border.color: "#8040E0A0"
        border.width: 2
        clip: true

        Image {{
            id: previewImg
            anchors.fill: parent
            anchors.margins: 2
            fillMode: Image.PreserveAspectCrop
            cache: false
            asynchronous: false
            smooth: true
            source: overlay.previewUrl + "?t=" + overlay.frameTick
        }}
    }}

    Timer {{
        interval: previewImg.status === Image.Ready ? 75 : 250
        running: true
        repeat: true
        onTriggered: overlay.frameTick = (overlay.frameTick + 1) % 1000000
    }}
}}
"""


def render_lockscreen_preview(
    frame_bgr: "np.ndarray",
    detections: list["HandDetection"],
    status: "SequenceStatus | GestureSequenceStatus",
    cfg: AppConfig,
    size: tuple[int, int] = (384, 288),
    remaining_seconds: float | None = None,
) -> "np.ndarray":
    """Desenha esqueleto dos 21 pontos + HUD compacto de passos, hold_time e contagem regressiva."""
    import math
    import cv2

    from .vision import draw_hand_skeleton

    is_gesture_mode = hasattr(status, "expected_label")
    if is_gesture_mode:
        matched_now = bool(status.is_match)
    else:
        matched_now = bool(status.last_match and status.last_match.is_match)

    line_color = (0, 255, 130) if (matched_now or status.unlocked) else (0, 210, 255)
    vis = draw_hand_skeleton(frame_bgr, detections, line_color=line_color)
    vis = cv2.resize(vis, size, interpolation=cv2.INTER_AREA)

    h, w = vis.shape[:2]

    # Cabeçalho translúcido
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, 58), (16, 18, 24), -1)
    cv2.addWeighted(overlay, 0.80, vis, 0.20, 0, vis)

    if status.unlocked:
        title = "GESTO CONFIRMADO!"
        sub = "Desbloqueando sessao..."
        title_color = (0, 255, 130)
        sub_color = (210, 255, 220)
    elif remaining_seconds is not None and remaining_seconds <= 0.0:
        title = "DESBLOQUEIOARCH"
        sub = "Tempo esgotado - desligando camera..."
        title_color = (90, 110, 255)
        sub_color = (140, 160, 255)
    elif is_gesture_mode:
        title = f"Passo {status.step_index + 1}/{status.total_steps}: {status.expected_label}"
        title_color = (245, 248, 255)
        if status.waiting_release:
            sub = "Abaixe/troque a mao para repetir..."
            sub_color = (60, 215, 255)
        elif status.is_match:
            sub = f"OK: {status.detected_label}  |  Segure: {status.hold_progress * 100:3.0f}%"
            sub_color = (0, 255, 130)
        elif status.detected_gesture is not None:
            sub = f"Vendo: {status.detected_label}"
            sub_color = (110, 215, 255)
        else:
            sub = "Mostre o gesto para a camera..."
            sub_color = (195, 200, 210)
    else:
        title = f"DESBLOQUEIOARCH  |  Passo {status.step_index + 1}/{status.total_steps}"
        if status.last_match is not None:
            m = status.last_match
            sub = f"Match: {m.score_percent:4.0f}%  |  Segure: {status.hold_progress * 100:3.0f}%"
            sub_color = (0, 255, 130) if m.is_match else (110, 215, 255)
        else:
            sub = "Mostre a mao para a camera..."
            sub_color = (195, 200, 210)
        title_color = (245, 248, 255)

    cv2.putText(
        vis,
        title,
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        title_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        sub,
        (12, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        sub_color,
        1,
        cv2.LINE_AA,
    )

    # Bolinhas indicando progresso dos passos (ex: 1/5 .. 5/5) no canto superior direito
    total = max(1, status.total_steps)
    dot_spacing = 14
    start_x = w - 14 - (total - 1) * dot_spacing
    for i in range(total):
        cx = start_x + i * dot_spacing
        cy = 18
        if i < status.step_index or status.unlocked:
            cv2.circle(vis, (cx, cy), 5, (0, 240, 120), -1, cv2.LINE_AA)
        elif i == status.step_index:
            cv2.circle(vis, (cx, cy), 5, (0, 210, 255), 2, cv2.LINE_AA)
        else:
            cv2.circle(vis, (cx, cy), 4, (110, 115, 130), 1, cv2.LINE_AA)

    # Barra de hold_time na base do preview
    bar_h = 8
    cv2.rectangle(vis, (0, h - bar_h), (w, h), (30, 34, 42), -1)
    fill_w = int(w * max(0.0, min(1.0, status.hold_progress)))
    if fill_w > 0:
        bar_color = (0, 255, 130) if (matched_now or status.unlocked) else (0, 200, 255)
        cv2.rectangle(vis, (0, h - bar_h), (fill_w, h), bar_color, -1)

    # Contador regressivo para desligamento da câmera (canto inferior direito, acima da barra)
    if remaining_seconds is not None and not status.unlocked:
        secs_left = max(0, int(math.ceil(remaining_seconds)))
        if secs_left <= 5:
            countdown_text = f"Fechando em {secs_left}s!"
            text_color = (90, 105, 255)  # vermelho suave (BGR)
            bg_color = (22, 20, 48)
        elif secs_left <= 10:
            countdown_text = f"Fecha em {secs_left}s"
            text_color = (60, 215, 255)  # amarelo/âmbar (BGR)
            bg_color = (20, 28, 36)
        else:
            countdown_text = f"Fecha em {secs_left}s"
            text_color = (225, 230, 240)
            bg_color = (18, 20, 26)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48
        thickness = 1
        (tw, th), _ = cv2.getTextSize(countdown_text, font, font_scale, thickness)
        pad_x, pad_y = 9, 5
        x2 = w - 8
        y2 = h - bar_h - 6
        x1 = max(8, x2 - tw - 2 * pad_x)
        y1 = max(60, y2 - th - 2 * pad_y)

        badge_overlay = vis.copy()
        cv2.rectangle(badge_overlay, (x1, y1), (x2, y2), bg_color, -1)
        cv2.addWeighted(badge_overlay, 0.82, vis, 0.18, 0, vis)
        cv2.rectangle(vis, (x1, y1), (x2, y2), text_color, 1, cv2.LINE_AA)
        cv2.putText(
            vis,
            countdown_text,
            (x1 + pad_x, y2 - pad_y),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    return vis


def write_preview_frame(image_bgr: "np.ndarray", quality: int = 82) -> Path:
    """Grava preview.jpg atomicamente em /dev/shm (RAM)."""
    import cv2

    preview_dir = get_preview_dir()
    preview_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(preview_dir, 0o700)
    except OSError:
        pass

    target = get_preview_image_path()
    tmp = preview_dir / "preview.tmp.jpg"
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        tmp.write_bytes(buf.tobytes())
        os.replace(tmp, target)
    return target


def cleanup_preview() -> None:
    """Remove o preview em RAM imediatamente ao sair da tela de bloqueio."""
    preview_dir = get_preview_dir()
    for name in ("preview.jpg", "preview.tmp.jpg"):
        p = preview_dir / name
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        preview_dir.rmdir()
    except OSError:
        pass


def is_kde_overlay_installed() -> bool:
    return (USER_PLASMA_SHELL_DIR / MARKER_FILE).is_file()


def install_kde_overlay() -> Path:
    """Instala o overlay do KDE Plasma 6 em ~/.local/share/plasma/shells/org.kde.plasma.desktop."""
    if not SYSTEM_PLASMA_SHELL_DIR.is_dir():
        raise FileNotFoundError(
            f"Shell do KDE Plasma 6 não encontrado em {SYSTEM_PLASMA_SHELL_DIR}."
        )

    src_contents = SYSTEM_PLASMA_SHELL_DIR / "contents"
    src_lockscreen = src_contents / "lockscreen"
    if not src_lockscreen.is_dir():
        raise FileNotFoundError(
            f"Pasta lockscreen do KDE Plasma 6 não encontrada em {src_lockscreen}."
        )

    if USER_PLASMA_SHELL_DIR.exists():
        if not (USER_PLASMA_SHELL_DIR / MARKER_FILE).exists():
            raise RuntimeError(
                f"{USER_PLASMA_SHELL_DIR} já existe e não foi criado pelo DESBLOQUEIOARCH. "
                "Faça backup ou remova manualmente antes de instalar o overlay."
            )
        shutil.rmtree(USER_PLASMA_SHELL_DIR)

    dst_lockscreen = USER_PLASMA_SHELL_DIR / "contents" / "lockscreen"
    # Copia o shell (apenas ~500 KB) sem symlinks externos para evitar bloqueio
    # de path traversal do KPackage no KDE Plasma 6.
    shutil.copytree(SYSTEM_PLASMA_SHELL_DIR, USER_PLASMA_SHELL_DIR)

    # Escreve LockScreen.qml com o overlay e o componente DesbloqueioArchOverlay.qml
    (dst_lockscreen / "LockScreen.qml").write_text(
        _build_lockscreen_qml(), encoding="utf-8"
    )
    (dst_lockscreen / "DesbloqueioArchOverlay.qml").write_text(
        _build_overlay_qml(get_preview_image_path()), encoding="utf-8"
    )
    (USER_PLASMA_SHELL_DIR / MARKER_FILE).write_text("installed\n", encoding="utf-8")

    return USER_PLASMA_SHELL_DIR


def uninstall_kde_overlay() -> bool:
    """Remove o override do KDE Plasma 6 instalado pelo DESBLOQUEIOARCH."""
    if not USER_PLASMA_SHELL_DIR.exists():
        return False
    if not (USER_PLASMA_SHELL_DIR / MARKER_FILE).exists():
        raise RuntimeError(
            f"{USER_PLASMA_SHELL_DIR} não contém marcador do DESBLOQUEIOARCH; "
            "remoção abortada por segurança."
        )
    shutil.rmtree(USER_PLASMA_SHELL_DIR)
    return True
