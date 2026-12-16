"""DESBLOQUEIOARCH - Desbloqueio de sessão no Arch Linux por gestos da mão."""

from pathlib import Path
import sys

__version__ = "0.1.0"

_VENDOR_DIR = Path("/usr/lib/desbloqueio-arch/vendor")
if _VENDOR_DIR.is_dir():
    _vendor_str = str(_VENDOR_DIR)
    if _vendor_str not in sys.path:
        # Adiciona no final do sys.path para priorizar python-opencv/numpy/dbus-next nativos do Arch.
        sys.path.append(_vendor_str)
