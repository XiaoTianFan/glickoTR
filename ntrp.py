"""Approximate local NTRP bands. Never use this display scale to update ratings."""
import math

# Refit to 25 representative players after the rolling replay. The high tail
# projects the last observed half-point interval up to the requested 6.0 cap.
KNOTS = (1284, 1445, 1611, 1677, 1717, 1840, 2086)
LEVELS = (2.5, 3., 3.5, 4., 4.5, 5., 6.)


def fit_knots(bands, *, rounding_tolerance=0.):
    """Return knots from six ascending non-overlapping groups of post-replay mu.

    Groups: 2.5, 2.5–3, 3–3.5, 3.5–4, 4–4.5, 4.5–5. The 6+ group checks
    the ceiling separately. Reject overlaps by default. The chronological
    fit allows a sub-point overlap when both adjacent observations round to
    the shared boundary at two decimals.
    """
    if len(bands) != 6 or not all(bands):
        raise ValueError("Expected six nonempty calibration groups")
    if not all(math.isfinite(x) for band in bands for x in band):
        raise ValueError("Missing or non-finite calibration rating")
    if not 0 <= rounding_tolerance <= 1:
        raise ValueError("Use at most one point of overlap")
    if any(max(a) - min(b) >= rounding_tolerance for a, b in zip(bands, bands[1:])):
        raise ValueError("Overlapping calibration bands")
    edges = [math.ceil(max(bands[0]))]
    for low, high in zip(bands[1:], bands[2:]):
        edges.append(round((max(low) + min(high)) / 2))
    edges.append(math.ceil(max(bands[-1])))
    edges.append(edges[-1] + 2 * (edges[-1] - edges[-2]))
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Insufficient separation between anchors")
    if rounding_tolerance:
        for i, band in enumerate(bands):
            lo = LEVELS[max(i - 1, 0)]
            if any(not lo <= round(estimate(x, edges), 2) <= LEVELS[i] for x in band):
                raise ValueError("Calibration failed at display precision")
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
