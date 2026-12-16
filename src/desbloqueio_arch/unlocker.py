"""Desbloqueio seguro da sessão gráfica via systemd-logind (sem alterar PAM)."""

from __future__ import annotations

import logging
import os
import pwd
import shlex
import subprocess

logger = logging.getLogger(__name__)


def _current_username() -> str:
    return pwd.getpwuid(os.getuid()).pw_name


def resolve_graphical_session_id() -> str | None:
    """Descobre o ID da sessão gráfica ativa do usuário atual.

    Funciona mesmo dentro de serviços `systemd --user`, onde XDG_SESSION_ID
    frequentemente não está definido no ambiente.
    """
    env_sid = os.environ.get("XDG_SESSION_ID", "").strip()
    if env_sid:
        return env_sid

    username = _current_username()
    try:
        proc = subprocess.run(
            ["loginctl", "list-sessions", "--no-legend"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Falha ao listar sessões com loginctl: %s", exc)
        return None

    if proc.returncode != 0:
        return None

    candidates: list[tuple[int, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        sid, _uid, user = parts[0], parts[1], parts[2]
        if user != username:
            continue

        info = _show_session(sid)
        sess_type = info.get("Type", "")
        sess_class = info.get("Class", "")
        state = info.get("State", "")
        locked = info.get("LockedHint", "")

        # Prioriza sessões gráficas (wayland/x11) do tipo user e atualmente bloqueadas/ativas.
        score = 0
        if sess_type in ("wayland", "x11"):
            score += 10
        if sess_class == "user":
            score += 5
        if state == "active":
            score += 4
        if locked == "yes":
            score += 8
        candidates.append((score, sid))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _show_session(session_id: str) -> dict[str, str]:
    try:
        proc = subprocess.run(
            [
                "loginctl",
                "show-session",
                session_id,
                "-p",
                "Type",
                "-p",
                "Class",
                "-p",
                "State",
                "-p",
                "LockedHint",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return {}

    result: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            result[k.strip()] = v.strip()
    return result


def unlock_session(unlock_command: str = "loginctl unlock-session") -> bool:
    """Desbloqueia a sessão gráfica atual executando o comando configurado."""
    cmd = shlex.split(unlock_command)
    if not cmd:
        cmd = ["loginctl", "unlock-session"]

    # Se o comando for o padrão `loginctl unlock-session` sem session ID, resolve automaticamente.
    if (
        len(cmd) == 2
        and os.path.basename(cmd[0]) == "loginctl"
        and cmd[1] == "unlock-session"
    ):
        sid = resolve_graphical_session_id()
        if sid:
            cmd.append(sid)
        else:
            logger.warning(
                "Não foi possível resolver XDG_SESSION_ID; tentando 'loginctl unlock-session' sem argumento."
            )

    logger.info("Executando desbloqueio: %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("Erro ao executar comando de desbloqueio: %s", exc)
        return False

    if proc.returncode == 0:
        logger.info("Sessão desbloqueada com sucesso.")
        return True

    logger.error(
        "Comando de desbloqueio retornou código %d: %s",
        proc.returncode,
        (proc.stderr or proc.stdout).strip(),
    )
    return False
