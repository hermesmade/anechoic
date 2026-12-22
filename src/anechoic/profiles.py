"""Per-category targets. Loudness is a target, not a demand: see rule L01."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    target_lufs: float
    peak_ceiling_dbtp: float = -1.0
    lufs_tolerance: float = 1.5
    max_leading_ms: float | None = 2.0
    max_attack_ms: float | None = None  # see measure.attack_ms; None = slow attacks are fine
    max_hiss_ratio: float = 0.18  # share of tail energy above 14 kHz
    min_correlation: float = -0.2
    min_takes: int = 1  # takes needed because players hear it back to back
    loop: bool = False


PROFILES = {
    p.name: p
    for p in (
        Profile("ui", -20, peak_ceiling_dbtp=-6, max_leading_ms=1.5, max_attack_ms=6, min_takes=4),
        Profile("notify", -20, peak_ceiling_dbtp=-3, max_leading_ms=10),
        Profile("rhythm", -14, max_leading_ms=1.0, max_attack_ms=5, min_takes=4),
        Profile("slash", -15, max_attack_ms=30, min_takes=4),
        Profile("impact", -14, max_attack_ms=8, min_takes=4),
        Profile("footstep", -22, peak_ceiling_dbtp=-3, max_leading_ms=3.0, max_attack_ms=15, min_takes=4),
        Profile("elemental", -16, max_leading_ms=5.0),
        Profile("ambience", -26, peak_ceiling_dbtp=-3, max_leading_ms=None, loop=True),
        Profile("stem", -18, max_leading_ms=None, loop=True),
    )
}


def get_profile(category: str) -> Profile:
    try:
        return PROFILES[category.lower()]
    except KeyError:
        raise ValueError(f"unknown category {category!r}; choose from {', '.join(PROFILES)}") from None
