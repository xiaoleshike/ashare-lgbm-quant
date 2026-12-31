"""Point-in-time boundary for ranking research. Never authorizes a model input."""

from datetime import datetime
from zoneinfo import ZoneInfo

from ashare_quant.data.exceptions import DataValidationError

SHANGHAI = ZoneInfo("Asia/Shanghai")


def local_cutoff(day: str, cutoff: datetime) -> datetime:
    if cutoff.utcoffset() is None or cutoff.astimezone(SHANGHAI).strftime("%Y%m%d") != day:
        raise DataValidationError("require a timezone-aware cutoff on the Shanghai trade date")
    return cutoff.astimezone(SHANGHAI)


def time_exclusion(
    day: str, rank_time: object, received: datetime | None, cutoff: datetime
) -> str | None:
    """Receipt bounds actual availability; rank_time alone cannot establish it."""
    cutoff = local_cutoff(day, cutoff)
    fmt = "%Y-%m-%d %H:%M:%S"
    try:
        ranked = datetime.strptime(str(rank_time), fmt).replace(tzinfo=SHANGHAI)
    except ValueError:
        return "INVALID_RANK_TIME"
    if ranked.strftime(fmt) != str(rank_time):
        return "INVALID_RANK_TIME"
    if ranked.strftime("%Y%m%d") != day:
        return "CROSS_DAY"
    if ranked > cutoff:
        return "AFTER_CUTOFF"
    if received is None or received.utcoffset() is None:
        return "AVAILABILITY_UNVERIFIED"
    if received < ranked:
        return "CLOCK_CONFLICT"
    if received > cutoff:
        return "RECEIVED_AFTER_CUTOFF"
    return None
