"""Interface de linha de comando do DESBLOQUEIOARCH (enroll, test, gestos, daemon, status)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

from . import __version__
from .geometry import SequenceMatcher
from .gestures import (
    GESTURE_CATALOG,
    GestureSequenceMatcher,
    GestureStep,
    gesture_label,
    resolve_gesture_id,
)
from .storage import (
    ensure_default_config,
    get_config_path,
    get_gestures_path,
    load_config,
    load_profile,
    resolve_model_path,
    save_gesture_sequence,
)
from .unlocker import resolve_graphical_session_id


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _draw_hud_panel(frame, lines: list[tuple[str, tuple[int, int, int]]]) -> None:
    import cv2

    if not lines:
        return
    h, w = frame.shape[:2]
    panel_h = 18 + len(lines) * 26
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (w - 8, min(h - 8, panel_h)), (20, 20, 25), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0, frame)

    y = 32
    for text, color in lines:
        cv2.putText(
            frame,
            text,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 26


def build_clean_vision_env(gui: bool = True) -> dict[str, str]:
    """Constrói ambiente limpo para processos que carregam MediaPipe/OpenCV.

    No Arch Linux + KDE Plasma 6 Wayland, a presença de DBUS_SESSION_BUS_ADDRESS
    ou XDG_RUNTIME_DIR faz o MediaPipe LiteRT 1.4 receber SIGKILL ao inicializar.
    """
    keep_exact = (
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "DESBLOQUEIO_ARCH_MODEL",
        "PYTHONPATH",
        "PYTHONUNBUFFERED",
    )
    clean_env: dict[str, str] = {"_DESBLOQUEIO_ARCH_CLEAN_ENV": "1"}
    for key in keep_exact:
        val = os.environ.get(key)
        if val is not None:
            clean_env[key] = val
    for key, val in os.environ.items():
        if key.startswith("LC_"):
            clean_env[key] = val
    if gui:
        for key in ("DISPLAY", "XAUTHORITY"):
            val = os.environ.get(key)
            if val is not None:
                clean_env[key] = val
        clean_env["QT_QPA_PLATFORM"] = "xcb"
    return clean_env


def _reexec_with_clean_env(command: str) -> None:
    """Reinicia o processo com ambiente limpo antes de carregar MediaPipe/Qt6."""
    if os.environ.get("_DESBLOQUEIO_ARCH_CLEAN_ENV") == "1":
        return

    clean_env = build_clean_vision_env(gui=(command in ("enroll", "test")))
    os.execve(
        sys.executable,
        [sys.executable, "-m", "desbloqueio_arch.cli", *sys.argv[1:]],
        clean_env,
    )


def _prepare_opencv_gui_env() -> None:
    """Usa XWayland (xcb) no Qt6 HighGUI do OpenCV quando em Wayland para evitar travamentos/crashes."""
    if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")


def cmd_gestos(_args: argparse.Namespace) -> int:
    print("=== DESBLOQUEIOARCH — Gestos Padronizados Disponiveis ===\n")
    for info in GESTURE_CATALOG.values():
        print(f"  {info.id:<12} ({info.label:<10})  - {info.description}")
    print("\nExemplos de cadastro rapido sem abrir camera:")
    print("  desbloqueio-arch enroll --gestos joia ok")
    print("  desbloqueio-arch enroll --gestos joia paz ok punho")
    print("\nOu cadastre visualmente pela webcam:")
    print("  desbloqueio-arch enroll")
    return 0


def cmd_enroll(args: argparse.Namespace) -> int:
    cfg_path = ensure_default_config(overwrite=False)

    # Modo direto pelo terminal (--gestos joia ok paz): instantâneo, sem abrir câmera!
    if args.gestos:
        steps: list[GestureStep] = []
        for idx, raw_name in enumerate(args.gestos, start=1):
            try:
                gid = resolve_gesture_id(raw_name)
            except ValueError as exc:
                print(f"Erro: {exc}", file=sys.stderr)
                return 1
            steps.append(GestureStep(gesture=gid, name=f"passo_{idx}"))
        saved_path = save_gesture_sequence(steps)
        seq_str = " -> ".join(gesture_label(s.gesture) for s in steps)
        print(f"[SUCESSO] Sequencia salva em: {saved_path}")
        print(f"Passos ({len(steps)}): {seq_str}")
        print("Teste agora com: desbloqueio-arch test")
        return 0

    _prepare_opencv_gui_env()
    import cv2

    from .vision import HandCamera, draw_hand_skeleton

    cfg = load_config(cfg_path)
    if args.camera is not None:
        cfg.camera.device_index = args.camera

    recorded: list[GestureStep] = []
    status_msg = "Faca um gesto padronizado (joia, ok, paz...) e aperte ESPACO."
    status_color = (230, 230, 230)

    print("=== DESBLOQUEIOARCH — Cadastro de Gestos Padronizados ===")
    print(f"Camera: /dev/video{cfg.camera.device_index}")
    print("Gestos reconhecidos: " + ", ".join(GESTURE_CATALOG.keys()))
    print("Atalhos na janela:")
    print("  [ESPACO]    Adicionar o gesto detectado agora a sequencia")
    print("  [BACKSPACE] Remover ultimo gesto adicionado")
    print("  [ENTER]     Salvar sequencia e sair")
    print("  [R]         Limpar toda a sequencia")
    print("  [Q/ESC]     Cancelar")

    window_name = "DESBLOQUEIOARCH - Enroll"
    try:
        with HandCamera(
            camera_cfg=cfg.camera,
            matching_cfg=cfg.matching,
            model_path=cfg.system.model_path,
            allow_download=True,
        ) as cam:
            while True:
                frame, detections = cam.read()
                if frame is None:
                    time.sleep(0.02)
                    continue

                detected_ids = [
                    d.gesture.gesture_id
                    for d in detections
                    if d.gesture.gesture_id is not None
                ]
                current_gid = detected_ids[0] if detected_ids else None
                line_color = (0, 255, 130) if current_gid is not None else (0, 200, 255)
                vis = draw_hand_skeleton(frame, detections, line_color=line_color)

                if current_gid is not None:
                    live_text = f"Detectado agora: {gesture_label(current_gid)} ({current_gid})"
                    live_color = (0, 255, 130)
                elif detections:
                    live_text = "Mao visivel, mas pose nao reconhecida ainda..."
                    live_color = (80, 210, 255)
                else:
                    live_text = "Mostre a mao para a camera..."
                    live_color = (180, 185, 195)

                if recorded:
                    seq_preview = " -> ".join(gesture_label(s.gesture) for s in recorded)
                    seq_line = f"Sequencia ({len(recorded)}): {seq_preview}"
                else:
                    seq_line = "Sequencia (0): vazia"

                hud_lines = [
                    (live_text, live_color),
                    (seq_line, (255, 255, 255)),
                    (status_msg, status_color),
                    (
                        "[ESPACO] Add  [BACKSPACE] Desfazer  [ENTER] Salvar  [R] Limpar  [Q] Sair",
                        (175, 195, 215),
                    ),
                ]
                _draw_hud_panel(vis, hud_lines)
                cv2.imshow(window_name, vis)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # q ou ESC
                    print("Cadastro cancelado.")
                    recorded.clear()
                    break
                if key == ord(" "):
                    if current_gid is None:
                        status_msg = "Nenhum gesto reconhecido! Ajuste a mao (ex: joia, ok, paz)."
                        status_color = (70, 110, 255)
                    else:
                        step = GestureStep(
                            gesture=current_gid, name=f"passo_{len(recorded) + 1}"
                        )
                        recorded.append(step)
                        status_msg = (
                            f"+ {gesture_label(current_gid)} adicionado! "
                            "ESPACO p/ mais passos ou ENTER p/ salvar."
                        )
                        status_color = (0, 255, 130)
                        print(f"[OK] passo_{len(recorded)}: {gesture_label(current_gid)} ({current_gid})")
                        if args.steps and len(recorded) >= args.steps:
                            break
                elif key in (8, 127):  # BACKSPACE
                    if recorded:
                        removed = recorded.pop()
                        status_msg = f"Removido: {gesture_label(removed.gesture)}"
                        status_color = (60, 215, 255)
                elif key in (13, 10):  # ENTER
                    if recorded:
                        break
                    status_msg = "Adicione pelo menos 1 gesto com ESPACO antes de salvar."
                    status_color = (60, 180, 255)
                elif key in (ord("r"), ord("R")):
                    recorded.clear()
                    status_msg = "Sequencia limpa. Faca um gesto e pressione ESPACO."
                    status_color = (60, 215, 255)
    finally:
        cv2.destroyAllWindows()

    if not recorded:
        print("Nenhum gesto cadastrado.")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    saved_path = save_gesture_sequence(recorded)
    seq_str = " -> ".join(gesture_label(s.gesture) for s in recorded)
    print(f"\n[SUCESSO] {len(recorded)} gesto(s) salvo(s) em: {saved_path}")
    print(f"Sequencia: {seq_str}")
    print("Teste agora com: desbloqueio-arch test")
    sys.stdout.flush()
    sys.stderr.flush()
    # Evita segfault no destrutor estático do Qt6 HighGUI do OpenCV 5 ao encerrar.
    os._exit(0)


def cmd_test(args: argparse.Namespace) -> int:
    if not args.no_gui:
        _prepare_opencv_gui_env()
    import cv2

    from .vision import HandCamera, draw_hand_skeleton

    cfg = load_config()
    if args.camera is not None:
        cfg.camera.device_index = args.camera

    try:
        profile = load_profile()
    except Exception as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    if profile.mode == "gestures":
        matcher = GestureSequenceMatcher(
            sequence=profile.gesture_steps,
            hold_time_seconds=cfg.matching.hold_time_seconds,
            sequence_timeout_seconds=cfg.matching.sequence_timeout_seconds,
        )
        seq_desc = " -> ".join(gesture_label(s.gesture) for s in profile.gesture_steps)
        print(f"=== DESBLOQUEIOARCH — Teste em Tempo Real [{seq_desc}] ===")
    else:
        matcher = SequenceMatcher(
            sequence=profile.landmark_poses,
            max_landmark_error=cfg.matching.max_landmark_error,
            max_angle_error_deg=cfg.matching.max_angle_error_deg,
            hold_time_seconds=cfg.matching.hold_time_seconds,
            sequence_timeout_seconds=cfg.matching.sequence_timeout_seconds,
            check_handedness=cfg.matching.check_handedness,
        )
        print(
            f"=== DESBLOQUEIOARCH — Teste em Tempo Real ({profile.step_count} pose(s) legado) ==="
        )
    print("Pressione Q ou ESC para sair, R para resetar a sequencia.")

    window_name = "DESBLOQUEIOARCH - Test"
    unlocked_at: float | None = None

    try:
        with HandCamera(
            camera_cfg=cfg.camera,
            matching_cfg=cfg.matching,
            model_path=cfg.system.model_path,
            allow_download=True,
        ) as cam:
            while True:
                now = time.monotonic()
                frame, detections = cam.read()
                if frame is None:
                    time.sleep(0.02)
                    continue

                if profile.mode == "gestures":
                    detected_ids = [d.gesture.gesture_id for d in detections]
                    status = matcher.update(detected_ids, now=now)
                    is_match_now = status.is_match
                else:
                    poses = [d.signature for d in detections]
                    status = matcher.update(poses, now=now)
                    is_match_now = bool(status.last_match and status.last_match.is_match)

                if status.unlocked:
                    if unlocked_at is None:
                        unlocked_at = now
                        print("[MATCH!] Sequencia completa validada — DESBLOQUEIO ACIONADO!")
                    elif (now - unlocked_at) >= 2.0:
                        matcher.reset()
                        unlocked_at = None

                if args.no_gui:
                    if profile.mode == "gestures":
                        print(
                            f"\rPasso {status.step_index + 1}/{status.total_steps}: "
                            f"Esperado={status.expected_label:<10} "
                            f"| Vendo={status.detected_label:<10} "
                            f"| Hold={status.hold_progress * 100:4.0f}%   ",
                            end="",
                            flush=True,
                        )
                    elif status.last_match:
                        m = status.last_match
                        print(
                            f"\rPasso {status.step_index + 1}/{status.total_steps} "
                            f"| Match: {m.score_percent:5.1f}% "
                            f"| hold={status.hold_progress * 100:4.0f}%   ",
                            end="",
                            flush=True,
                        )
                    time.sleep(1.0 / max(1, cfg.camera.fps))
                    continue

                line_color = (0, 255, 120) if (is_match_now or status.unlocked) else (0, 200, 255)
                vis = draw_hand_skeleton(frame, detections, line_color=line_color)

                if status.unlocked:
                    hud = [
                        ("MATCH! SESSAO SERIA DESBLOQUEADA!", (0, 255, 120)),
                        ("Resetando em 2 segundos...", (220, 255, 220)),
                    ]
                elif profile.mode == "gestures":
                    step_line = (
                        f"Passo {status.step_index + 1}/{status.total_steps}: "
                        f"Faca [{status.expected_label}]  |  Hold: {status.hold_progress * 100:3.0f}%"
                    )
                    if status.waiting_release:
                        det_line = "Abaixe ou troque a mao brevemente para repetir..."
                        det_color = (60, 215, 255)
                    elif status.is_match:
                        det_line = f"Vendo: {status.detected_label}  (CONFIRMANDO!)"
                        det_color = (0, 255, 120)
                    elif status.detected_gesture is not None:
                        det_line = f"Vendo agora: {status.detected_label}"
                        det_color = (100, 215, 255)
                    else:
                        det_line = "Mostre o gesto para a camera..."
                        det_color = (185, 190, 200)
                    hud = [
                        (step_line, (255, 255, 255)),
                        (det_line, det_color),
                        ("[R] Resetar sequencia   [Q/ESC] Sair", (170, 190, 210)),
                    ]
                else:
                    m = status.last_match
                    if m is not None:
                        metric_line = (
                            f"Match: {m.score_percent:5.1f}% | "
                            f"lm_err: {m.landmark_error:.3f}/{cfg.matching.max_landmark_error:.2f} | "
                            f"ang_err: {m.angle_error_deg:.1f}/{cfg.matching.max_angle_error_deg:.0f}deg"
                        )
                        metric_color = (0, 255, 120) if m.is_match else (100, 210, 255)
                    else:
                        metric_line = "Mostre a mao cadastrada para a camera..."
                        metric_color = (180, 180, 180)
                    hud = [
                        (
                            f"Passo {status.step_index + 1}/{status.total_steps}: {status.step_name} "
                            f"| Hold: {status.hold_progress * 100:3.0f}%",
                            (255, 255, 255),
                        ),
                        (metric_line, metric_color),
                        ("[R] Resetar sequencia   [Q/ESC] Sair", (170, 190, 210)),
                    ]

                _draw_hud_panel(vis, hud)

                # Barra de progresso do hold_time na base da janela
                h, w = vis.shape[:2]
                bar_w = int((w - 32) * status.hold_progress)
                cv2.rectangle(vis, (16, h - 26), (w - 16, h - 12), (50, 50, 60), -1)
                if bar_w > 0:
                    cv2.rectangle(
                        vis, (16, h - 26), (16 + bar_w, h - 12), (0, 240, 120), -1
                    )

                cv2.imshow(window_name, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("r"), ord("R")):
                    matcher.reset()
                    unlocked_at = None
    except KeyboardInterrupt:
        pass
    finally:
        if not args.no_gui:
            cv2.destroyAllWindows()

    if not args.no_gui:
        sys.stdout.flush()
        sys.stderr.flush()
        # Evita segfault no destrutor estático do Qt6 HighGUI do OpenCV 5 ao encerrar.
        os._exit(0)

    return 0


def cmd_recognize(args: argparse.Namespace) -> int:
    """Worker interno headless executado pelo daemon enquanto a tela está bloqueada.

    Códigos de saída:
      0 = sequência validada (desbloquear sessão)
      2 = timeout ou cancelado (SIGTERM/SIGINT)
      1 = erro ao abrir câmera ou carregar gestos
    """
    import signal

    from .lockscreen_overlay import (
        cleanup_preview,
        render_lockscreen_preview,
        write_preview_frame,
    )
    from .vision import HandCamera

    _setup_logging(verbose=args.verbose)
    log = logging.getLogger("desbloqueio_arch.worker")

    stop = False

    def _on_stop(_signum, _frame) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)

    cfg = load_config()
    try:
        profile = load_profile()
    except Exception as exc:
        log.error("Não foi possível carregar gestos cadastrados: %s", exc)
        return 1

    if profile.mode == "gestures":
        matcher = GestureSequenceMatcher(
            sequence=profile.gesture_steps,
            hold_time_seconds=cfg.matching.hold_time_seconds,
            sequence_timeout_seconds=cfg.matching.sequence_timeout_seconds,
        )
    else:
        matcher = SequenceMatcher(
            sequence=profile.landmark_poses,
            max_landmark_error=cfg.matching.max_landmark_error,
            max_angle_error_deg=cfg.matching.max_angle_error_deg,
            hold_time_seconds=cfg.matching.hold_time_seconds,
            sequence_timeout_seconds=cfg.matching.sequence_timeout_seconds,
            check_handedness=cfg.matching.check_handedness,
        )

    frame_interval = 1.0 / max(1, cfg.camera.fps)
    started_at = time.monotonic()
    timeout = cfg.camera.timeout_seconds

    try:
        with HandCamera(
            camera_cfg=cfg.camera,
            matching_cfg=cfg.matching,
            model_path=cfg.system.model_path,
            allow_download=False,
        ) as cam:
            log.info("Webcam /dev/video%d aberta.", cfg.camera.device_index)
            last_frame = None
            last_detections = []
            last_status = None
            while not stop:
                loop_start = time.monotonic()
                remaining: float | None = None
                if timeout > 0:
                    remaining = max(0.0, timeout - (loop_start - started_at))
                    if remaining <= 0.0:
                        log.info(
                            "Timeout da câmera (%.0fs) atingido sem gesto válido. Desligando câmera.",
                            timeout,
                        )
                        if (
                            cfg.system.lockscreen_preview
                            and last_frame is not None
                            and last_status is not None
                        ):
                            try:
                                preview_img = render_lockscreen_preview(
                                    last_frame,
                                    last_detections,
                                    last_status,
                                    cfg,
                                    remaining_seconds=0.0,
                                )
                                write_preview_frame(preview_img)
                                time.sleep(0.35)
                            except Exception:
                                pass
                        return 2

                frame, detections = cam.read()
                if frame is None:
                    time.sleep(0.05)
                    continue

                if profile.mode == "gestures":
                    detected_ids = [d.gesture.gesture_id for d in detections]
                    status = matcher.update(detected_ids, now=loop_start)
                else:
                    poses = [d.signature for d in detections]
                    status = matcher.update(poses, now=loop_start)

                last_frame = frame
                last_detections = detections
                last_status = status

                if cfg.system.lockscreen_preview:
                    try:
                        preview_img = render_lockscreen_preview(
                            frame,
                            detections,
                            status,
                            cfg,
                            remaining_seconds=remaining,
                        )
                        write_preview_frame(preview_img)
                    except Exception as exc:
                        log.debug("Falha ao atualizar preview: %s", exc)

                if status.unlocked:
                    log.info(
                        "Sequência de %d gesto(s) validada! Solicitando desbloqueio.",
                        status.total_steps,
                    )
                    return 0

                elapsed = time.monotonic() - loop_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
    except Exception as exc:
        log.error("Falha ao operar webcam: %s", exc)
        return 1
    finally:
        cleanup_preview()
        log.info("Webcam /dev/video%d liberada.", cfg.camera.device_index)

    return 2


def cmd_daemon(args: argparse.Namespace) -> int:
    from .monitor import LockScreenMonitor

    _setup_logging(verbose=args.verbose)
    cfg = load_config()
    monitor = LockScreenMonitor(config=cfg)
    try:
        asyncio.run(monitor.run())
    except KeyboardInterrupt:
        pass
    return 0


def cmd_init_config(args: argparse.Namespace) -> int:
    path = ensure_default_config(overwrite=args.force)
    print(f"Configuracao gravada em: {path}")
    return 0


def cmd_lockscreen_overlay(args: argparse.Namespace) -> int:
    from .lockscreen_overlay import (
        install_kde_overlay,
        is_kde_overlay_installed,
        uninstall_kde_overlay,
    )

    if args.uninstall:
        removed = uninstall_kde_overlay()
        if removed:
            print("Overlay da tela de bloqueio do KDE removido com sucesso.")
        else:
            print("Overlay da tela de bloqueio nao estava instalado.")
        return 0

    if args.status:
        print(
            "Overlay KDE Plasma 6:",
            "instalado" if is_kde_overlay_installed() else "nao instalado",
        )
        return 0

    dest = install_kde_overlay()
    print(f"Overlay da tela de bloqueio do KDE instalado em: {dest}")
    print(
        "Na proxima vez que bloquear a tela (Meta+L), o preview da camera aparecera no canto inferior direito."
    )
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    cfg = load_config()
    cfg_path = get_config_path()
    gestures_path = get_gestures_path()
    model_path = resolve_model_path(cfg.system.model_path)
    video_dev = Path(f"/dev/video{cfg.camera.device_index}")
    sid = resolve_graphical_session_id()

    print(f"DESBLOQUEIOARCH v{__version__}")
    print(f"  Python:       {sys.version.split()[0]}")
    print(f"  Config:       {cfg_path} ({'OK' if cfg_path.exists() else 'usando padrao'})")
    if gestures_path.exists():
        try:
            profile = load_profile(gestures_path)
            if profile.mode == "gestures":
                seq_str = " -> ".join(
                    gesture_label(s.gesture) for s in profile.gesture_steps
                )
                print(
                    f"  Gestos:       {profile.step_count} passo(s) [{seq_str}]"
                )
            else:
                print(
                    f"  Gestos:       {profile.step_count} pose(s) (modo legado — rode 'desbloqueio-arch enroll' para gestos padronizados)"
                )
        except Exception as exc:
            print(f"  Gestos:       ERRO ({exc})")
    else:
        print("  Gestos:       NAO CADASTRADO (rode 'desbloqueio-arch enroll')")

    print(
        f"  Camera:       {video_dev} ({'disponivel' if video_dev.exists() else 'nao encontrada'})"
    )
    print(
        f"  Modelo MP:    {model_path if model_path else 'nao encontrado (sera baixado no enroll)'}"
    )
    print(f"  Sessao:       {sid or 'nao detectada'}")
    try:
        from .lockscreen_overlay import is_kde_overlay_installed

        ov_state = "instalado" if is_kde_overlay_installed() else "nao instalado"
    except Exception:
        ov_state = "indisponivel"
    print(f"  Overlay KDE:  {ov_state}")

    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-active", "desbloqueio-arch.service"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        svc_state = proc.stdout.strip() or proc.stderr.strip() or "desconhecido"
    except Exception:
        svc_state = "indisponivel"
    print(f"  Servico user: {svc_state}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="desbloqueio-arch",
        description="Desbloqueio de sessao no Arch Linux por gestos padronizados da mao.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gestos = sub.add_parser(
        "gestos", help="Lista todos os gestos padronizados suportados (joia, ok, paz, etc.)."
    )
    p_gestos.set_defaults(func=cmd_gestos)

    p_enroll = sub.add_parser(
        "enroll", help="Cadastra 1 ou mais gestos padronizados (via webcam ou --gestos)."
    )
    p_enroll.add_argument(
        "--gestos",
        nargs="+",
        metavar="GESTO",
        help="Define a sequencia direto pelo terminal (ex: --gestos joia ok paz).",
    )
    p_enroll.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Finaliza automaticamente apos N passos na webcam (0 = manual).",
    )
    p_enroll.add_argument(
        "--camera", type=int, default=None, help="Indice da camera (/dev/videoN)."
    )
    p_enroll.set_defaults(func=cmd_enroll)

    p_test = sub.add_parser(
        "test", help="Testa o reconhecimento da sequencia cadastrada em tempo real."
    )
    p_test.add_argument(
        "--camera", type=int, default=None, help="Indice da camera (/dev/videoN)."
    )
    p_test.add_argument(
        "--no-gui",
        action="store_true",
        help="Executa sem janela OpenCV (exibe metricas no terminal).",
    )
    p_test.set_defaults(func=cmd_test)

    p_daemon = sub.add_parser(
        "daemon", help="Executa o servico em 2o plano escutando eventos de bloqueio via D-Bus."
    )
    p_daemon.add_argument(
        "-v", "--verbose", action="store_true", help="Ativa logs detalhados (DEBUG)."
    )
    p_daemon.set_defaults(func=cmd_daemon)

    p_recognize = sub.add_parser("_recognize", help=argparse.SUPPRESS)
    p_recognize.add_argument("-v", "--verbose", action="store_true")
    p_recognize.set_defaults(func=cmd_recognize)

    p_status = sub.add_parser(
        "status", help="Mostra diagnostico do sistema, gestos, camera e servico."
    )
    p_status.set_defaults(func=cmd_status)

    p_init = sub.add_parser(
        "init-config", help="Cria o arquivo padrao ~/.config/desbloqueio-arch/config.toml."
    )
    p_init.add_argument(
        "--force", action="store_true", help="Sobrescreve config.toml existente."
    )
    p_init.set_defaults(func=cmd_init_config)

    p_overlay = sub.add_parser(
        "lockscreen-overlay",
        help="Instala ou remove o preview da camera na tela de bloqueio do KDE Plasma 6.",
    )
    p_overlay.add_argument(
        "--uninstall", action="store_true", help="Remove o overlay da tela de bloqueio."
    )
    p_overlay.add_argument(
        "--status", action="store_true", help="Verifica se o overlay esta instalado."
    )
    p_overlay.set_defaults(func=cmd_lockscreen_overlay)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    needs_vision_env = (
        argv is None
        and (
            args.command in ("test", "_recognize")
            or (args.command == "enroll" and not args.gestos)
        )
    )
    if needs_vision_env:
        _reexec_with_clean_env(args.command)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
