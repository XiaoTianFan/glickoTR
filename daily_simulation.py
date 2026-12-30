"""Deterministic clustered schedules. Only synthetic player identities and outcomes."""

import math
import random
from datetime import date, timedelta

from daily import DailySingles
from glickoTR import RollingGlickoTR, State, expected_fraction


def simulate(groups=250, seed=717):
    r = random.Random(seed)
    scores = [0.0, 0.0]
    total = 0
    for group in range(groups):
        people = list(range(8))
        truth = [r.gauss(1500, 185) for _ in people]
        m = DailySingles()
        legacy = RollingGlickoTR()
        base = {p: State() for p in people}
        for j in range(40):
            day = date(2025, 1, 1) + timedelta(days=2 * (j // 5))
            if j % 5 != 1:
                a, b = r.sample(people, 2)
            y = 1 / (1 + math.exp((truth[b] - truth[a]) / 173.7178))
            x = sum(r.random() < y for _ in range(9))
            for k, d in enumerate([base, m.states]):
                left, right = [d.get(p, State()) for p in [a, b]]
                f = (
                    expected_fraction(left, right, played_on=day)
                    + 1
                    - expected_fraction(right, left, played_on=day)
                ) / 2
                scores[k] += (f - x / 9) ** 2
            base[a], base[b] = legacy.match(base[a], base[b], x, 9 - x, played_on=day)
            m.apply(j, day, a, b, x, 9 - x)
            assert all(
                abs(m.states[p].mu - u.mu) <= m.limit + 1e-6 for p, u in m.direct.items()
            )
            total += 1
    return total, [100 * math.sqrt(e / total) for e in scores]


if __name__ == "__main__":
    print("Matches, RMSE percentage points (legacy, daily)", simulate())
