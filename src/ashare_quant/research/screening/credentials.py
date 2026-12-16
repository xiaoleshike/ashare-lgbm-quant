"""One file, opened only by the authorized transport after reserving the request."""

import os
import stat
from pathlib import Path

from ashare_quant.data.exceptions import DataValidationError


def read_api_key(project_root: Path) -> str:
    """Never propagate an OS/decoder exception or include secret material in diagnostics."""
    try:
        fd = os.open(project_root / ".gpt_apikey", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            meta = os.fstat(fd)
            if (
                stat.S_ISREG(meta.st_mode)
                and meta.st_uid == os.geteuid()
                and not meta.st_mode & 0o077
                and meta.st_mode & 0o400
                and 0 < meta.st_size <= 4096
            ):
                raw = os.read(fd, 4097)
                value = raw.strip()
                if len(raw) == meta.st_size and value and all(33 <= char <= 126 for char in value):
                    return value.decode("ascii")
        finally:
            os.close(fd)
    except OSError:
        pass
    raise DataValidationError("SCREEN_CREDENTIAL_UNAVAILABLE")
