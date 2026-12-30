"""GlickoTR 0.5.1 singles. Daily joint information filter with a bounded seven-day graph.

The match ID is a uniqueness key. Always replace a corrected record in the
source ledger and replay from a clean checkpoint before the affected date.
The previous release's one-pair engine remains available for comparisons.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date
from math import exp, isfinite, sqrt
from typing import Tuple

from glickoTR import (
    DEFAULT,
    KERNEL,
    SCALE,
    State,
    _age,
    _volatility,
    impact,
    weight_for,
)


DEFAULT_LIMIT = 25.0


@dataclass(frozen=True)
class DayState(State):
    """recent contains newest-first (date, tuple of frozen observations) groups."""

    recent: Tuple = ()


def release(size, newer, count):
    """Mean kernel budget now due per member of an unordered group.

    newer is the number of intervening matches before today's count.
    size matches in the original group have 0..size-1 successors on their day.
    """
    return (
        sum(
            sum(KERNEL[1 + newer + i : 1 + newer + i + count])
            for i in range(min(size, 4))
        )
        / size
    )


def basic(mu, opponent, rd, y, w):
    g = impact(rd)
    p = min(0.999, max(0.001, 1 / (1 + exp(-g * (mu - opponent) / SCALE))))
    return w * g * (y - p), w * g * g * p * (1 - p)


def unit(p, day, today):
    """Assemble own delayed terms, direct-only estimate and prior for the joint fit."""
    n = len(today)
    if not n:
        return p, 0.0, 0.0, (p.phi / SCALE) ** 2
    cohort = tuple(today)
    saved = [(day, cohort)]
    x = info = mass = 0.0
    # Within-day deferred fractions and earlier deferred observations.
    newer = 0
    for when, items in [(day, cohort), *p.recent]:
        if when == day:
            share = sum((n - j) * KERNEL[j] for j in range(1, min(5, n))) / n
        else:
            share = release(len(items), newer, n)
            if newer + n < 4:
                saved.append((when, items))
            newer += len(items)
        if share:
            fraction = share * 2 ** (-(day - when).days / 120)
            for other, rd, y, w in items:
                u, v = basic(p.mu, other, rd, y, fraction * w)
                x += u
                info += v
                mass += fraction * w
    d, h = x, info
    for other, rd, y, w in today:
        u, v = basic(p.mu, other, sqrt((rd**2 + p.phi**2) / 2), y, KERNEL[0] * w)
        d += u
        h += v
        mass += KERNEL[0] * w
    var = (p.phi / SCALE) ** 2
    sigma = _volatility(var, p.sigma, d, min(1e6, mass / h))
    var += n * sigma * sigma
    direct = 1 / (1 / var + h)
    state = DayState(
        p.mu + SCALE * direct * d, SCALE * sqrt(direct), sigma, tuple(saved), day
    )
    return state, x, info, var


class DailySingles:
    """Apply one day's confirmed slate from the immutable start of that date.

    Use apply() once per new result for immediate readout. For final standings
    only, use settle() once per calendar date with the complete slate.
    """

    def __init__(self, seeds=None, *, limit=DEFAULT_LIMIT, rematch=1.0):
        self.states = {}
        for key, v in (seeds or {}).items():
            if (
                v.recent
                or v.last_played is not None
                or not 0 <= v.mu <= 5000
                or not 0 < v.phi <= 5000
                or not 0 < v.sigma <= 1
            ):
                raise ValueError("Use original seeds")
            self.states[key] = DayState(v.mu, v.phi, v.sigma)
        if not 0 <= limit <= 5000 or not isfinite(rematch) or rematch < 0:
            raise ValueError("Invalid safeguards")
        self.limit, self.rematch = limit, rematch
        self.day = None
        self.ids = set()
        self.cov = {}
        self.pairs = []
        self.slate = []
        self.direct = {}

    def apply(self, key, day, a, b, x, y, **options):
        return self.settle(day, [(key, a, b, x, y, options)])

    def settle(self, day, results):
        """Rows are (match key, first player, second player, games A, games B, options)."""
        if type(day) is not date or (self.day and day < self.day):
            raise ValueError("Require ascending playing dates")
        incoming, keys = [], set()
        for key, a, b, x, y, options in results:
            if key in self.ids or key in keys or a == b:
                raise ValueError("Duplicate match or player")
            w = weight_for(x, y, **options)
            keys.add(key)
            if w:
                incoming.append((a, b, x / (x + y), w))
        self.ids.update(keys)
        if not incoming:
            return {}
        if day != self.day:
            dt = (day - self.day).days if self.day else 0
            self.opening = {
                i: v
                for i, v in self.states.items()
                if v.last_played and (day - v.last_played).days <= 7
            }
            self.links = {
                k: v * 2 ** (-dt / 7)
                for k, v in self.cov.items()
                if all(p in self.opening for p in k)
            }
            self.previous = [(d, k) for d, k in self.pairs if (day - d).days <= 7]
            self.slate = []
            self.day = day
        self.slate.extend(incoming)
        for a, b, *_ in incoming:
            for p in (a, b):
                if p not in self.opening:
                    self.opening[p] = _age(self.states.get(p, DayState()), day, DEFAULT)
        prior = self.opening
        players = list(prior)
        ix = {p: i for i, p in enumerate(players)}
        n = len(players)
        slate = sorted(self.slate, key=lambda x: (str(x[0]), str(x[1]), x[2], x[3]))
        pairs = [frozenset((a, b)) for a, b, *_ in slate]
        old, now = Counter(k for d, k in self.previous), Counter(pairs)
        self.pairs = self.previous + [(day, k) for k in pairs]
        today = defaultdict(list)
        linear = []
        for (a, b, y, w), k in zip(slate, pairs):
            w /= sqrt(1 + self.rematch * (old[k] + (now[k] - 1) / 2))
            u, v = prior[a], prior[b]
            today[a].append((v.mu, v.phi, y, w))
            today[b].append((u.mu, u.phi, 1 - y, w))
            d, h = basic(u.mu, v.mu, sqrt((u.phi**2 + v.phi**2) / 2), y, KERNEL[0] * w)
            linear.append((ix[a], ix[b], d, h))
        # The univariate release is private to its owner. Preserve correlations
        # by congruence scaling. Off-diagonals are in normalized units.
        t = [[0.0] * n for _ in players]
        shift, scale = [0.0] * n, [0.0] * n
        self.direct = {}
        for i, p in enumerate(players):
            base, d, h, var = unit(prior[p], day, today[p])
            self.direct[p] = base
            t[i][i] = 1 / (1 / var + h)
            shift[i] = t[i][i] * d
            scale[i] = sqrt(t[i][i] / var)
        for k, v in self.links.items():
            i, j = map(ix.get, k)
            t[i][j] = t[j][i] = v * scale[i] * scale[j]
        # Solve the single day-opening quadratic via rank-one updates.
        # Each match enters exactly once, even on a same-day rebuild.
        for a, b, d, h in linear:
            col = [row[a] - row[b] for row in t]
            denom = 1 + h * (col[a] - col[b])
            u = (d - h * (shift[a] - shift[b])) / denom
            for i, z in enumerate(col):
                if z:
                    shift[i] += z * u
                    factor = h * z / denom
                    for j in range(i + 1):
                        t[j][i] = t[i][j] = t[i][j] - factor * col[j]
        changed = {}
        self.cov = {}
        for i, p in enumerate(players):
            anchor = self.direct[p]
            diff = prior[p].mu + SCALE * shift[i] - anchor.mu
            lam = min(1.0, self.limit / abs(diff)) if diff else 1.0
            scale[i] = sqrt(lam)
            v = lam * t[i][i] + (1 - lam) * (anchor.phi / SCALE) ** 2
            state = replace(
                anchor,
                mu=min(5000.0, max(0.0, anchor.mu + lam * diff)),
                phi=SCALE * sqrt(v),
            )
            for j in range(i):
                if t[i][j]:
                    self.cov[frozenset((p, players[j]))] = t[i][j] * scale[i] * scale[j]
            previous = self.states.get(p)
            if (
                not today[p]
                and previous
                and abs(state.mu - previous.mu) < 1e-10
                and abs(state.phi - previous.phi) < 1e-10
            ):
                state = previous
            if state != previous:
                changed[p] = state
            self.states[p] = state
        return changed


def replay_singles(results, seeds=None, *, limit=DEFAULT_LIMIT):
    """Yield (result, prior, posterior) including any third-party changes.

    Use the same row format as glickoTR.replay for dated singles results.
    Confirmation sequence orders snapshots, never the closing fit.
    Pass the configured limit for this replay (e.g., 10 for a 0.5.0 ledger).
    """
    model = DailySingles(seeds, limit=limit)
    for row in sorted(results, key=lambda m: (m["date"], m["sequence"])):
        (a,), (b,) = row["left"], row["right"]
        before = model.states.copy()
        changed = model.apply(
            row["sequence"],
            date.fromisoformat(row["date"]),
            a,
            b,
            *row["games"],
            **row.get("options", {}),
        )
        yield row, {i: before.get(i, DayState()) for i in changed}, changed
