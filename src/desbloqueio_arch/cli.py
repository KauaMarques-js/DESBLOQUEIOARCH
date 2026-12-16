"""Interface de linha de comando do DESBLOQUEIOARCH (enroll, test, daemon, status)."""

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
from .geometry import PoseSignature, SequenceMatcher, average_poses
from .storage import (
    ensure_default_config,
    get_config_path,
    get_gestures_path,
    load_config,
    load_gestures,
    resolve_model_path,
    save_gestures,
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
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    y = 32
    for text, color in lines:
        cv2.putText(
            frame,
            text,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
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


def cmd_enroll(args: argparse.Namespace) -> int:
    _prepare_opencv_gui_env()
    import cv2

    from .vision import HandCamera, draw_hand_skeleton

    cfg_path = ensure_default_config(overwrite=False)
    cfg = load_config(cfg_path)
    if args.camera is not None:
        cfg.camera.device_index = args.camera

    samples_target = max(3, int(args.samples))
    handedness_mode = args.handedness  # "Auto", "Any", "Left", "Right"

    recorded: list[PoseSignature] = []
    capturing = False
    capture_buffer: list[PoseSignature] = []
    status_msg = "Faca a pose desejada e pressione ESPACO para capturar."
    status_color = (230, 230, 230)

    print("=== DESBLOQUEIOARCH — Cadastro de Gesto ===")
    print(f"Camera: /dev/video{cfg.camera.device_index} | Amostras/pose: {samples_target}")
    print("Atalhos na janela:")
    print("  [ESPACO] Capturar pose atual (pode repetir para criar sequencia)")
    print("  [ENTER]  Salvar e sair")
    print("  [R]      Limpar poses capturadas")
    print("  [H]      Alternar filtro de mao (Auto / Any)")
    print("  [Q/ESC]  Cancelar")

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

                vis = draw_hand_skeleton(frame, detections)

                if capturing:
                    if detections:
                        # Usa a mão com maior confiança no frame.
                        best_det = max(detections, key=lambda d: d.score)
                        capture_buffer.append(best_det.signature)
                        status_msg = (
                            f"Capturando passo_{len(recorded) + 1}: "
                            f"{len(capture_buffer)}/{samples_target} frames..."
                        )
                        status_color = (0, 220, 255)
                        if len(capture_buffer) >= samples_target:
                            step_name = f"passo_{len(recorded) + 1}"
                            forced_hand = None if handedness_mode == "Auto" else handedness_mode
                            avg = average_poses(
                                capture_buffer,
                                name=step_name,
                                handedness=forced_hand,
                            )
                            recorded.append(avg)
                            capturing = False
                            capture_buffer.clear()
                            status_msg = (
                                f"{step_name} salvo ({avg.handedness})! "
                                "ESPACO p/ outro passo ou ENTER p/ finalizar."
                            )
                            status_color = (0, 240, 120)
                            print(f"[OK] {step_name} capturado (mao: {avg.handedness}).")
                            if args.steps and len(recorded) >= args.steps:
                                break
                    else:
                        status_msg = "Mao perdida durante captura! Mantenha a mao visivel."
                        status_color = (0, 120, 255)

                hud_lines = [
                    (
                        f"Passos gravados: {len(recorded)} | Mao: {handedness_mode} | "
                        f"Maos na tela: {len(detections)}",
                        (255, 255, 255),
                    ),
                    (status_msg, status_color),
                    (
                        "[ESPACO] Capturar  [ENTER] Salvar  [R] Reset  [H] Mao  [Q] Sair",
                        (180, 200, 220),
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
                    if not capturing:
                        if not detections:
                            status_msg = "Nenhuma mao detectada! Posicione a mao na camera."
                            status_color = (0, 80, 255)
                        else:
                            capturing = True
                            capture_buffer.clear()
                elif key in (13, 10):  # ENTER
                    if recorded:
                        break
                    status_msg = "Capture pelo menos 1 pose com ESPACO antes de salvar."
                    status_color = (0, 140, 255)
                elif key in (ord("r"), ord("R")):
                    recorded.clear()
                    capture_buffer.clear()
                    capturing = False
                    status_msg = "Poses resetadas. Pressione ESPACO para capturar passo_1."
                    status_color = (0, 220, 255)
                elif key in (ord("h"), ord("H")):
                    handedness_mode = "Any" if handedness_mode != "Any" else "Auto"
                    status_msg = f"Modo de mao alterado para: {handedness_mode}"
                    status_color = (220, 220, 100)
    finally:
        cv2.destroyAllWindows()

    if not recorded:
        print("Nenhuma pose cadastrada.")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    saved_path = save_gestures(recorded)
    print(f"\n[SUCESSO] {len(recorded)} pose(s) salva(s) em: {saved_path}")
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
        sequence = load_gestures()
    except Exception as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    matcher = SequenceMatcher(
        sequence=sequence,
        max_landmark_error=cfg.matching.max_landmark_error,
        max_angle_error_deg=cfg.matching.max_angle_error_deg,
        hold_time_seconds=cfg.matching.hold_time_seconds,
        sequence_timeout_seconds=cfg.matching.sequence_timeout_seconds,
        check_handedness=cfg.matching.check_handedness,
    )

    print(f"=== DESBLOQUEIOARCH — Teste em Tempo Real ({len(sequence)} passo(s)) ===")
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

                poses = [d.signature for d in detections]
                status = matcher.update(poses, now=now)

                if status.unlocked:
                    if unlocked_at is None:
                        unlocked_at = now
                        print("[MATCH!] Sequencia completa validada — DESBLOQUEIO ACIONADO!")
                    elif (now - unlocked_at) >= 2.0:
                        matcher.reset()
                        unlocked_at = None

                if args.no_gui:
                    if status.last_match:
                        m = status.last_match
                        print(
                            f"\rPasso {status.step_index + 1}/{status.total_steps} "
                            f"| Match: {m.score_percent:5.1f}% "
                            f"| lm_err={m.landmark_error:.3f} "
                            f"| ang_err={m.angle_error_deg:5.1f}deg "
                            f"| hold={status.hold_progress * 100:4.0f}%   ",
                            end="",
                            flush=True,
                        )
                    time.sleep(1.0 / max(1, cfg.camera.fps))
                    continue

                line_color = (0, 255, 100) if (status.last_match and status.last_match.is_match) else (0, 200, 255)
                vis = draw_hand_skeleton(frame, detections, line_color=line_color)

                if status.unlocked:
                    hud = [
                        ("MATCH! SESSAO SERIA DESBLOQUEADA!", (0, 255, 120)),
                        ("Resetando em 2 segundos...", (220, 255, 220)),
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
        sequence = load_gestures()
    except Exception as exc:
        log.error("Não foi possível carregar gestos cadastrados: %s", exc)
        return 1

    matcher = SequenceMatcher(
        sequence=sequence,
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
    print("Na proxima vez que bloquear a tela (Meta+L), o preview da camera aparecera no canto inferior direito.")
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
            seq = load_gestures(gestures_path)
            print(f"  Gestos:       {gestures_path} ({len(seq)} passo(s))")
        except Exception as exc:
            print(f"  Gestos:       ERRO ({exc})")
    else:
        print(f"  Gestos:       NAO CADASTRADO (rode 'desbloqueio-arch enroll')")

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
        description="Desbloqueio de sessao no Arch Linux por gestos customizados da mao.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_enroll = sub.add_parser(
        "enroll", help="Abre a webcam para cadastrar 1 ou mais gestos em sequencia."
    )
    p_enroll.add_argument(
        "--samples", type=int, default=10, help="Frames para media por pose (padrao: 10)."
    )
    p_enroll.add_argument(
        "--steps", type=int, default=0, help="Finaliza automaticamente apos N passos (0 = manual)."
    )
    p_enroll.add_argument(
        "--camera", type=int, default=None, help="Indice da camera (/dev/videoN)."
    )
    p_enroll.add_argument(
        "--handedness",
        choices=["Auto", "Any", "Left", "Right"],
        default="Auto",
        help="Filtro de mao salvo na pose (padrao: Auto).",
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
    if argv is None and args.command in ("enroll", "test", "_recognize"):
        _reexec_with_clean_env(args.command)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
