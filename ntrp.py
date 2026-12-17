"""Approximate local NTRP bands. Never use this display scale to update ratings."""
import math

# Refit to 25 representative players after the rolling replay. The high tail
# projects the last observed half-point interval up to the requested 6.0 cap.
KNOTS = (1272, 1438, 1593, 1659, 1709, 1830, 2072)
LEVELS = (2.5, 3., 3.5, 4., 4.5, 5., 6.)


def fit_knots(bands):
    """Return knots from six ascending non-overlapping groups of post-replay mu.

    Groups: 2.5, 2.5–3, 3–3.5, 3.5–4, 4–4.5, 4.5–5. The 6+ group checks
    the ceiling separately. Review overlapping groups before refitting.
    """
    if len(bands) != 6 or not all(bands):
        raise ValueError("Expected six nonempty calibration groups")
    if not all(math.isfinite(x) for band in bands for x in band):
        raise ValueError("Missing or non-finite calibration rating")
    if any(max(a) >= min(b) for a, b in zip(bands, bands[1:])):
        raise ValueError("Overlapping calibration bands")
    edges = [math.ceil(max(bands[0]))]
    for low, high in zip(bands[1:], bands[2:]):
        edges.append(round((max(low) + min(high)) / 2))
    edges.append(math.ceil(max(bands[-1])))
    edges.append(edges[-1] + 2 * (edges[-1] - edges[-2]))
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Insufficient separation between anchors")
    return tuple(edges)


def estimate(mu, knots=KNOTS):
    """Monotone interpolation. Format to two decimals only for display."""
    if not math.isfinite(mu):
        raise ValueError("Non-finite rating")
    if mu <= knots[0]:
        return LEVELS[0]
    for i, high in enumerate(knots[1:]):
        if mu <= high:
            share = (mu - knots[i]) / (high - knots[i])
            return LEVELS[i] + share * (LEVELS[i + 1] - LEVELS[i])
    return LEVELS[-1]
