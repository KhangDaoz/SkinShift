"""Shared label space, location groups and sample ids for both domains."""

CLASSES = ("AK/SCC", "BCC", "BKL/SEK", "MEL", "NEV")
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}

LOCATION_GROUPS = ("head_neck", "trunk", "upper_limb", "lower_limb", "other", "missing")
SYMPTOMS = ("itch", "grew", "hurt", "changed", "bleed", "elevation")

DOMAINS = ("ham10000", "pad_ufes20")
SPLITS = {"ham10000": ("train", "val", "test"), "pad_ufes20": ("train", "calib", "test")}


def sample_id(domain: str, image_id: str) -> str:
    return f"{domain}/{image_id}"
