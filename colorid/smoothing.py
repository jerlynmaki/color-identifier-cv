"""EMASmoother: per-track exponential moving average of color shares (ai/CLAUDE.md §4.3).

Port of the midterm `color.ColorSmoother` (alpha = 0.25), keyed by a track id so
each detected object keeps steady color names across video frames.
"""

from __future__ import annotations

from colorid.types import ColorResult, ColorShare, rgb_to_hex

_DROP_PCT = 0.5  # midterm: smoothed entries below 0.5 % are forgotten


class EMASmoother:
    """Exponential moving average of family percentages and RGB, one state per key."""

    def __init__(self, alpha: float = 0.25, *, min_share: float = 0.05) -> None:
        """
        Args:
            alpha: weight of the newest frame, 0-1 (lower = steadier). Midterm default 0.25.
            min_share: smoothed families below this fraction (0-1) are hidden, the rest renormalized.
        """
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self.min_share = min_share
        self._state: dict[int, dict[str, dict]] = {}

    def reset(self, key: int | None = None) -> None:
        """Forget one key's history, or every key's when ``key`` is None."""
        if key is None:
            self._state.clear()
        else:
            self._state.pop(key, None)

    def update(self, key: int, result: ColorResult) -> ColorResult:
        """Blend ``result`` into the history of ``key`` and return the smoothed result.

        An "Unknown" result resets that key (as the midterm did for "no object") and is returned as is.
        """
        if result.is_unknown:
            self.reset(key)
            return result
        a = self.alpha
        state = self._state.setdefault(key, {})
        new = {s.family: s for s in result.shares}
        for fam in list(state):
            if fam not in new:
                state[fam]["pct"] *= 1 - a
        for fam, s in new.items():
            rgb = tuple(float(v) for v in s.rgb)
            if fam in state:
                st = state[fam]
                st["pct"] = a * s.percent + (1 - a) * st["pct"]
                st["rgb"] = tuple(a * n + (1 - a) * o for n, o in zip(rgb, st["rgb"], strict=True))
                st["shade"] = s.shade
            else:
                state[fam] = {"pct": a * s.percent, "rgb": rgb, "shade": s.shade}
        for fam in [f for f, st in state.items() if st["pct"] < _DROP_PCT]:
            del state[fam]

        total = sum(st["pct"] for st in state.values())
        rows = [(fam, st, 100.0 * st["pct"] / total) for fam, st in state.items()]
        rows.sort(key=lambda r: r[2], reverse=True)
        kept = [r for r in rows if r[2] >= 100.0 * self.min_share] or rows[:1]
        norm = sum(r[2] for r in kept)
        shares = []
        for fam, st, pct in kept:
            rgb_i = tuple(int(round(v)) for v in st["rgb"])
            shares.append(ColorShare(st["shade"], fam, 100.0 * pct / norm, rgb_i, rgb_to_hex(rgb_i)))
        return ColorResult(
            dominant=shares[0],
            secondary=shares[1:],
            k_used=result.k_used,
            white_balance=result.white_balance,
            roi_pixels=result.roi_pixels,
        )
