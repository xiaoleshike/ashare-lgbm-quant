"""Optional human-only notes sealed by the production decision, never by a later lookup."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ashare_quant.data.exceptions import DataValidationError

from .announcements import collect_announcements
from .financial import collect_financial

type Note = Annotated[str, Field(min_length=1, max_length=4096, pattern=r"^[^<>\r\n]+$")]
_NOTES = TypeAdapter(dict[str, Note])


class LocalReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: Literal["local-cards-v1"]
    as_of: str
    financial: dict[str, Note]
    announcements: dict[str, Note]

    def verify(self, as_of: str, codes: tuple[str, ...]) -> None:
        if (
            self.as_of != as_of
            or self.financial.keys() != self.announcements.keys()
            or set(self.financial) != set(codes)
        ):
            raise DataValidationError("screening local review identity mismatch")


def freeze_review(
    raw_root: Path, reports_root: Path, as_of: str, codes: tuple[str, ...]
) -> LocalReview:
    """Keep one source's failure separate from other observations and from production."""

    def collect(
        reader: Callable[[Path, str, tuple[str, ...]], dict[str, str]], root: Path, label: str
    ) -> dict[str, str]:
        try:
            notes = _NOTES.validate_python(reader(root, as_of, codes), strict=True)
            if set(notes) != set(codes):
                raise DataValidationError("incomplete local review")
            return notes
        except Exception:
            logging.getLogger(__name__).warning("SCREENING_LOCAL_SOURCE_UNAVAILABLE %s", label)
            return dict.fromkeys(codes, f"{label}覆盖未知，来源未通过核验")

    return LocalReview(
        version="local-cards-v1",
        as_of=as_of,
        financial=collect(collect_financial, raw_root, "财报"),
        announcements=collect(collect_announcements, reports_root, "公告"),
    )
