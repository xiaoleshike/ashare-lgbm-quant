"""Reviewed v1 reader digest -> historical producer digests, not publication defaults.

Keep this data separate to avoid hashing the reader's own digest into itself.
All verification logic, including the compatibility check, is in the hashed reader.
"""

_ORIGINAL = "65def8c041b0beea48059fd4fda8964b86c0716c5abbe78c98a5958ca12707c7"  # cf501b1
_LOCKED = "37751525d048d342ae17b46de581e156e6fe54727e6b2363d83ed68c33feee35"  # a75f905
_FULL_UPDATE = "9783b30369848862e45c273935ca88e313ce1f4d29b5f75cc39af3e08244a15a"  # 7cd2b2b

# Same-version reads are implicit. Only the locked reader could additionally
# reconstruct original proposals before calendar_flags was isolated.
V1_READ_COMPATIBILITY: dict[str, tuple[str, ...]] = {
    _LOCKED: (_ORIGINAL,),
    "035ee4dfbe322d01fab1995bcaaa62cc899243184f4b68826030683201e772ed": (
        _ORIGINAL,
        _LOCKED,
        _FULL_UPDATE,
    ),
}
