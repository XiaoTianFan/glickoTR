"""Community NTRP approximation. Fit once from replayed reference bands.
Only a new account's explicit self-assessment supplies an initial mean.
"""
import math
from functools import lru_cache

KNOTS = (1287, 1455, 1568, 1646, 1720, 1815, 2005)
LEVELS = (2.5, 3., 3.5, 4., 4.5, 5., 6.)


def fit_knots(bands, *, rounding_tolerance=0., smoothing=1.):
    """Fit half-step boundaries to six ascending post-replay reference bands.

    Minimize squared distance to gap centers + smoothing times the sum of
    squared second differences. Project each coordinate into its admissible
    interval. The first and last empirical endpoints are fixed. 6+ is a
    separate ceiling check, never a target for stretching the high tail.
    """
    if len(bands) != 6 or not all(bands):
        raise ValueError("Expected six nonempty calibration groups")
    if not all(math.isfinite(x) for band in bands for x in band):
        raise ValueError("Missing or non-finite calibration rating")
    if not (0 <= rounding_tolerance <= 1 and math.isfinite(smoothing) and smoothing >= 0):
        raise ValueError("Invalid overlap or smoothing")
    if any(max(a) - min(b) >= rounding_tolerance for a, b in zip(bands, bands[1:])):
        raise ValueError("Overlapping calibration bands")
    gaps = [(max(a), min(b)) for a, b in zip(bands[1:], bands[2:])]
    targets = [math.ceil(max(bands[0])), *((a+b)/2 for a, b in gaps),
               math.ceil(max(bands[-1]))]
    x = targets.copy()
    for _ in range(500):
        step = 0.
        for i, (lo, hi) in enumerate(gaps, 1):
            num, den = targets[i], 1.
            for k in range(max(0, i-2), min(i+1, len(x)-2)):
                c = (1, -2, 1)[i-k]
                num -= smoothing*c*(x[k]-2*x[k+1]+x[k+2]-c*x[i])
                den += smoothing*c*c
            value = min(hi, max(lo, num/den)) if lo <= hi else targets[i]
            step = max(step, abs(x[i]-value))
            x[i] = value
        if step < 1e-10:
            break
    else:
        raise ValueError("Spline boundary fit did not converge")
    edges = [round(v) for v in x]
    for i, (lo, hi) in enumerate(gaps, 1):
        if math.ceil(lo) <= math.floor(hi):
            edges[i] = min(math.floor(hi), max(math.ceil(lo), edges[i]))
    edges.append(edges[-1] + 2 * (edges[-1] - edges[-2]))
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Insufficient separation between anchors")
    for i, band in enumerate(bands):
        lo = LEVELS[max(i - 1, 0)]
        if any(not lo <= round(estimate(v, edges), 2) <= LEVELS[i] for v in band):
            raise ValueError("Calibration failed at display precision")
    return tuple(edges)


@lru_cache(maxsize=32)
def spline(knots=KNOTS):
    """Minimum bending energy cubic Hermite spline, flat at both plateaus.

    Solve for the nodal derivatives with projected Gauss-Seidel. Limiting
    the two derivatives to [0, 1.5 * secant] makes all three quadratic
    Bernstein coefficients of each segment's derivative nonnegative.
    """
    if len(knots) != len(LEVELS) or any(a >= b for a,b in zip(knots,knots[1:])):
        raise ValueError("Expected strictly increasing boundaries")
    grid = (*knots[:-1], (knots[-1]+knots[-2])/2, knots[-1])
    h = [b-a for a,b in zip(grid,grid[1:])]
    secant = [.5/w for w in h]
    slopes = [0.] * len(grid)
    for _ in range(100):
        diff = 0.
        for i in range(1,len(grid)-1):
            u, v = secant[i-1], secant[i]
            a, b = 1/h[i-1], 1/h[i]
            target = (a*(3*u-slopes[i-1])+b*(3*v-slopes[i+1]))/(2*(a+b))
            d = min(1.5*min(u,v), max(0.,target))
            diff = max(diff,abs(d-slopes[i]))
            slopes[i] = d
        if diff < 1e-15:
            break
    return tuple((x, 2.5+i*.5, slopes[i]) for i,x in enumerate(grid))


def estimate(mu, knots=KNOTS):
    """Apply the frozen smooth scale at full precision before formatting."""
    if not math.isfinite(mu):
        raise ValueError("Non-finite rating")
    curve = spline(tuple(knots))
    if mu <= curve[0][0]:
        return 2.5
    for (lo, level, a), (hi, _, b) in zip(curve,curve[1:]):
        if mu <= hi:
            h = hi-lo
            t = (mu-lo)/h
            return level + .5*t*t*(3-2*t) + h*t*(1-t)*((1-t)*a-t*b)
    return 6.


def initial_rating(level):
    """Inverse at one of the eight supported self-assessment levels."""
    for x, y, _ in spline():
        if level == y:
            return round(x)
    raise ValueError("Select a half level from 2.5 to 6.0")
