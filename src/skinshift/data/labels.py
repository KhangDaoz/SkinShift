"""Shared label set and body-site groups for HAM10000 and PAD-UFES-20."""

CLASSES: tuple[str, ...] = ("AK/SCC", "BCC", "BKL/SEK", "MEL", "NEV")
"""The five classes both datasets share, in a fixed order used for every label index."""

HAM_TO_COMMON: dict[str, str] = {
    "akiec": "AK/SCC",
    "bcc": "BCC",
    "bkl": "BKL/SEK",
    "mel": "MEL",
    "nv": "NEV",
}
"""HAM10000 `dx` codes kept in the study. `df` and `vasc` have no PAD-UFES-20 counterpart."""

PAD_TO_COMMON: dict[str, str] = {
    "ACK": "AK/SCC",
    "SCC": "AK/SCC",
    "BCC": "BCC",
    "SEK": "BKL/SEK",
    "MEL": "MEL",
    "NEV": "NEV",
}

SITE_GROUPS: tuple[str, ...] = ("head_neck", "trunk", "upper_limb", "lower_limb", "other")

HAM_SITE_TO_GROUP: dict[str, str] = {
    "face": "head_neck",
    "scalp": "head_neck",
    "ear": "head_neck",
    "neck": "head_neck",
    "back": "trunk",
    "trunk": "trunk",
    "chest": "trunk",
    "abdomen": "trunk",
    "upper extremity": "upper_limb",
    "hand": "upper_limb",
    "lower extremity": "lower_limb",
    "foot": "lower_limb",
    "genital": "other",
    "acral": "other",
}
"""HAM10000 `localization` values. `unknown` maps to a missing site."""

PAD_SITE_TO_GROUP: dict[str, str] = {
    "FACE": "head_neck",
    "NOSE": "head_neck",
    "LIP": "head_neck",
    "EAR": "head_neck",
    "SCALP": "head_neck",
    "NECK": "head_neck",
    "CHEST": "trunk",
    "BACK": "trunk",
    "ABDOMEN": "trunk",
    "ARM": "upper_limb",
    "FOREARM": "upper_limb",
    "HAND": "upper_limb",
    "THIGH": "lower_limb",
    "FOOT": "lower_limb",
}


def class_index(label: str) -> int:
    """Position of a common label in CLASSES."""
    try:
        return CLASSES.index(label)
    except ValueError as error:
        raise ValueError(f"Unknown class label: {label!r}") from error
