"""Monitor de bloqueio de tela via D-Bus (KDE Plasma ScreenSaver + systemd-logind).

Mantém o daemon dormindo com 0% de CPU e memória mínima (~15 MB) enquanto a tela
está desbloqueada. Quando o bloqueio de tela inicia (ActiveChanged(True) ou
Lock/LockedHint=True), dispara o worker isolado `_recognize` com ambiente limpo
para ligar a webcam, validar a sequência de gestos e desbloquear a sessão.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys

from dbus_next import BusType, MessageType
from dbus_next.aio import MessageBus
from dbus_next.message import Message

from .cli import build_clean_vision_env
from .gestures import gesture_label
from .storage import AppConfig, load_config, load_profile
from .unlocker import resolve_graphical_session_id, unlock_session

logger = logging.getLogger(__name__)


class LockScreenMonitor:
    """Daemon assíncrono que conecta eventos D-Bus ao reconhecimento de gestos."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()
        self._locked = False
        self._worker_proc: asyncio.subprocess.Process | None = None
        self._worker_task: asyncio.Task | None = None
        self._shutdown_event = asyncio.Event()
        self._session_bus: MessageBus | None = None
        self._system_bus: MessageBus | None = None
        self._session_object_path: str | None = None

    async def run(self) -> None:
        """Inicia o monitoramento D-Bus até receber SIGINT/SIGTERM."""
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._request_shutdown)
            except NotImplementedError:
                pass

        try:
            profile = load_profile()
            if profile.mode == "gestures":
                seq_str = " -> ".join(gesture_label(s.gesture) for s in profile.gesture_steps)
                logger.info(
                    "Daemon pronto com %d gesto(s) padronizado(s): [%s].",
                    profile.step_count,
                    seq_str,
                )
            else:
                logger.info(
                    "Daemon pronto com %d pose(s) customizada(s).",
                    profile.step_count,
                )
        except Exception as exc:
            logger.warning(
                "Nenhum gesto válido carregado ainda (%s). "
                "Execute 'desbloqueio-arch enroll' para cadastrar.",
                exc,
            )

        await self._connect_session_bus()
        await self._connect_system_bus()

        logger.info(
            "Aguardando eventos de bloqueio de tela (KDE ScreenSaver / systemd-logind)..."
        )
        await self._shutdown_event.wait()

        logger.info("Encerrando daemon DESBLOQUEIOARCH...")
        await self._stop_recognition()
        if self._session_bus is not None:
            self._session_bus.disconnect()
        if self._system_bus is not None:
            self._system_bus.disconnect()

    def _request_shutdown(self) -> None:
        self._shutdown_event.set()

    async def _connect_session_bus(self) -> None:
        """Escuta org.freedesktop.ScreenSaver (KDE Plasma kscreenlocker)."""
        try:
            bus = await MessageBus(bus_type=BusType.SESSION).connect()
        except Exception as exc:
            logger.warning("Não foi possível conectar ao Session D-Bus: %s", exc)
            return

        self._session_bus = bus

        match_rules = [
            "type='signal',interface='org.freedesktop.ScreenSaver',member='ActiveChanged'",
            "type='signal',interface='org.kde.screensaver',member='ActiveChanged'",
        ]
        for rule in match_rules:
            await bus.call(
                Message(
                    destination="org.freedesktop.DBus",
                    path="/org/freedesktop/DBus",
                    interface="org.freedesktop.DBus",
                    member="AddMatch",
                    signature="s",
                    body=[rule],
                )
            )

        bus.add_message_handler(self._on_session_message)
        logger.info("Conectado ao Session D-Bus (org.freedesktop.ScreenSaver).")

        try:
            reply = await bus.call(
                Message(
                    destination="org.freedesktop.ScreenSaver",
                    path="/ScreenSaver",
                    interface="org.freedesktop.ScreenSaver",
                    member="GetActive",
                )
            )
            if (
                reply.message_type == MessageType.METHOD_RETURN
                and reply.body
                and bool(reply.body[0])
            ):
                logger.info("Tela já está bloqueada na inicialização; ativando câmera.")
                self._handle_lock_state(True, source="ScreenSaver.GetActive")
        except Exception as exc:
            logger.debug("GetActive inicial indisponível: %s", exc)

    async def _connect_system_bus(self) -> None:
        """Escuta org.freedesktop.login1 (systemd-logind: Hyprland, Sway, KDE)."""
        try:
            bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
        except Exception as exc:
            logger.warning("Não foi possível conectar ao System D-Bus: %s", exc)
            return

        self._system_bus = bus
        session_path = await self._find_logind_session_path(bus)

        rules = [
            "type='signal',interface='org.freedesktop.login1.Session',member='Lock'",
            "type='signal',interface='org.freedesktop.login1.Session',member='Unlock'",
        ]
        if session_path:
            rules.append(
                f"type='signal',interface='org.freedesktop.DBus.Properties',"
                f"member='PropertiesChanged',path='{session_path}'"
            )

        for rule in rules:
            await bus.call(
                Message(
                    destination="org.freedesktop.DBus",
                    path="/org/freedesktop/DBus",
                    interface="org.freedesktop.DBus",
                    member="AddMatch",
                    signature="s",
                    body=[rule],
                )
            )

        self._session_object_path = session_path
        bus.add_message_handler(self._on_system_message)
        logger.info(
            "Conectado ao System D-Bus (org.freedesktop.login1, sessão=%s).",
            session_path or "auto",
        )

    async def _find_logind_session_path(self, bus: MessageBus) -> str | None:
        sid = resolve_graphical_session_id()
        if not sid:
            return None
        try:
            reply = await bus.call(
                Message(
                    destination="org.freedesktop.login1",
                    path="/org/freedesktop/login1",
                    interface="org.freedesktop.login1.Manager",
                    member="GetSession",
                    signature="s",
                    body=[sid],
                )
            )
            if reply.message_type == MessageType.METHOD_RETURN and reply.body:
                return str(reply.body[0])
        except Exception as exc:
            logger.debug("GetSession(%s) falhou: %s", sid, exc)
        return None

    def _on_session_message(self, msg: Message) -> None:
        if msg.message_type != MessageType.SIGNAL:
            return
        if msg.member == "ActiveChanged" and msg.body:
            active = bool(msg.body[0])
            self._handle_lock_state(active, source=f"{msg.interface}.ActiveChanged")

    def _on_system_message(self, msg: Message) -> None:
        if msg.message_type != MessageType.SIGNAL:
            return
        if self._session_object_path and msg.path and msg.path != self._session_object_path:
            return

        if msg.interface == "org.freedesktop.login1.Session":
            if msg.member == "Lock":
                self._handle_lock_state(True, source="login1.Lock")
            elif msg.member == "Unlock":
                self._handle_lock_state(False, source="login1.Unlock")
        elif (
            msg.interface == "org.freedesktop.DBus.Properties"
            and msg.member == "PropertiesChanged"
            and len(msg.body) >= 2
            and msg.body[0] == "org.freedesktop.login1.Session"
        ):
            changed = msg.body[1]
            if isinstance(changed, dict) and "LockedHint" in changed:
                val = changed["LockedHint"]
                locked_hint = bool(val.value if hasattr(val, "value") else val)
                self._handle_lock_state(locked_hint, source="login1.LockedHint")

    def _handle_lock_state(self, locked: bool, source: str) -> None:
        if locked == self._locked:
            return
        self._locked = locked
        if locked:
            logger.info("Tela bloqueada (%s). Iniciando worker de reconhecimento.", source)
            self._start_recognition()
        else:
            logger.info("Tela desbloqueada (%s). Encerrando worker da webcam.", source)
            asyncio.create_task(self._stop_recognition())

    def _start_recognition(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._worker_task = asyncio.create_task(self._run_worker_subprocess())

    async def _stop_recognition(self) -> None:
        proc = self._worker_proc
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()

        if self._worker_task is not None:
            try:
                await asyncio.wait_for(self._worker_task, timeout=3.0)
            except Exception:
                pass
            self._worker_task = None

    async def _run_worker_subprocess(self) -> None:
        """Executa `_recognize` em subprocesso isolado sem DBUS/XDG_RUNTIME_DIR."""
        worker_env = build_clean_vision_env(gui=False)
        args = [sys.executable, "-m", "desbloqueio_arch.cli", "_recognize"]
        if logger.isEnabledFor(logging.DEBUG):
            args.append("-v")

        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                env=worker_env,
            )
            self._worker_proc = proc
            rc = await proc.wait()
        except Exception as exc:
            logger.exception("Erro ao iniciar worker de reconhecimento: %s", exc)
            return
        finally:
            self._worker_proc = None

        if rc == 0 and self._locked and not self._shutdown_event.is_set():
            cfg = load_config()
            unlock_session(cfg.system.unlock_command)
        elif rc not in (0, 2, -signal.SIGTERM, -signal.SIGINT):
            logger.warning("Worker de reconhecimento encerrou com código %d.", rc)
