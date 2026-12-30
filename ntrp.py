"""Community NTRP approximation. Pass custom knots to match a configured deployment.
Only a new account's explicit self-assessment supplies an initial mean.
"""
import math
from functools import lru_cache
from statistics import median

KNOTS_050 = (1025, 1241, 1451, 1559, 1636, 1713, 1809, 1905, 2004, 2102, 2200)
KNOTS = (1033, 1245, 1452, 1556, 1631, 1709, 1803, 1898, 1995, 2093, 2191)
LEVELS = tuple(i / 2 for i in range(4, 15))


def fit_knots(bands, *, rounding_tolerance=0., smoothing=1.):
    """Fit half-step boundaries to six ascending post-replay reference bands.

    Minimize squared distance to gap centers + smoothing times the sum of
    squared second differences. Project each coordinate into its admissible
    interval. Center the 2.5 group on its median and check it to the
    nearest half level. The other five bands span 2.5–3.0 through
    4.5–5.0. A 6+ reference gives only a lower bound on skill.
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
    # Fit the interior gaps against the outer observed edges as in 0.4.
    # Widening the tails should not pull the middle estimates apart.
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
    # The old lower plateau covered every 2.5 reference. Move that knot
    # to the group's center now that players can also rate below 2.5.
    edges[0] = round(median(bands[0]))
    # Extend the two observed edge spacings before solving the derivatives.
    step = edges[-1] - edges[-2]
    edges = [2*edges[0]-edges[1], *edges, *(edges[-1]+i*step for i in range(1,5))]
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Insufficient separation between anchors")
    for i, band in enumerate(bands):
        lo, hi = (LEVELS[i], LEVELS[i+1]) if i else (2.25, 2.75)
        if any(not lo <= round(estimate(v, edges), 2) <= hi for v in band):
            raise ValueError("Calibration failed at display precision")
    return tuple(edges)


@lru_cache(maxsize=32)
def spline(knots=KNOTS):
    """Minimum bending energy cubic Hermite spline, flat at both plateaus.

    Solve for the nodal derivatives with projected Gauss-Seidel. Limiting
    the two derivatives to [0, 1.5 * secant] makes all three quadratic
    Bernstein coefficients of each segment's derivative nonnegative.
    """
    if any(not math.isfinite(x) for x in knots) or any(a >= b for a,b in zip(knots,knots[1:])):
        raise ValueError("Expected strictly increasing finite boundaries")
    if len(knots) == len(LEVELS):
        grid, start = knots, LEVELS[0]
    elif len(knots) == 7:
        # Reproduce a saved 0.4 calibration, including the 5.5 midpoint.
        grid = (*knots[:-1], (knots[-1]+knots[-2])/2, knots[-1])
        start = 2.5
    else:
        raise ValueError("Expected eleven half levels or a legacy seven-knot fit")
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
    return tuple((x, start+i*.5, slopes[i]) for i,x in enumerate(grid))


def estimate(mu, knots=KNOTS):
    """Apply the frozen smooth scale at full precision before formatting."""
    if not math.isfinite(mu):
        raise ValueError("Non-finite rating")
    curve = spline(tuple(knots))
    if mu <= curve[0][0]:
        return curve[0][1]
    for (lo, level, a), (hi, _, b) in zip(curve,curve[1:]):
        if mu <= hi:
            h = hi-lo
            t = (mu-lo)/h
            return level + .5*t*t*(3-2*t) + h*t*(1-t)*((1-t)*a-t*b)
    return curve[-1][1]


def initial_rating(level, knots=KNOTS):
    """Inverse at one of the eleven supported self-assessment levels."""
    for x, y, _ in spline(tuple(knots)):
        if level == y:
            return round(x)
    raise ValueError("Select a half level from 2.0 to 7.0")
