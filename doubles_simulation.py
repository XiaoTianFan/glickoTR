"""Paired synthetic seasons. No user records are needed to run this experiment."""
import argparse
import json
import math
from multiprocessing import Pool
import random
from statistics import mean, stdev

from glickoTR import (V3, DoublesGlickoTR, DoublesState, RollingGlickoTR, State,
                      expected_fraction)


class Trial(DoublesGlickoTR):
    """Alternate gains for the separate development sample."""
    def __init__(self, initial, decay=None):
        super().__init__(policy=V3)
        self.initial = initial
        self.decay = decay

    def _gain(self, appearances, diverse):
        if diverse:
            return .8
        if self.decay is None:
            return self.initial
        return max(.4, self.initial / math.sqrt(1 + appearances / self.decay))


def tour(work):
    scenario, seed, count, develop = work
    rng = random.Random(seed)
    n = 40
    individual = [rng.gauss(1500, 165) for _ in range(n)]
    by_skill = sorted(range(n), key=individual.__getitem__)
    pair_bonus = {(i, j): rng.gauss(0, 48) for i in range(n) for j in range(i + 1, n)}
    models = {
        'constant': Trial(.65),
        'slow': Trial(.8, 24),
        'fast': Trial(.8, 6),
        'higher': Trial(.9, 12),
        'complete': DoublesGlickoTR(policy=V3),
    } if develop else {
        'legacy': RollingGlickoTR(policy=V3),
        'mean': DoublesGlickoTR(policy=V3, imbalance=0, synergy=False),
        'gap': DoublesGlickoTR(policy=V3, synergy=False),
        'complete': DoublesGlickoTR(policy=V3),
    }
    table = {k: [State() if k == 'legacy' else DoublesState(i)
                 for i in range(n)] for k in models}
    stats = {k: {'prediction': 0., 'skill': 0., 'movement': 0.} for k in models}

    def true_strength(i, j):
        gap = 0 if scenario == 'additive' else .09
        bonus = pair_bonus[min(i, j), max(i, j)] if scenario in ('clubs', 'fixed', 'mixed') else 0
        return (individual[i] + individual[j]) / 2 - gap * abs(individual[i] - individual[j]) + bonus

    def old_prediction(a, b):
        def one_way(x, y):
            opp = State(mean(p.mu for p in y), mean(p.phi for p in y))
            return mean(expected_fraction(p, opp, policy=V3) for p in x)
        return (one_way(a, b) + 1 - one_way(b, a)) / 2

    for _ in range(count):
        if scenario == 'mixed':
            # Two strong-weak pairs with changing partners.
            low = rng.sample(by_skill[:n // 2], 2)
            high = rng.sample(by_skill[n // 2:], 2)
            ids = [low[0], high[0], low[1], high[1]]
        elif scenario == 'fixed' or (scenario == 'clubs' and rng.random() < .65):
            i, j = rng.sample(range(0, n, 2), 2)
            ids = [i, i + 1, j, j + 1]
        else:
            ids = rng.sample(range(n), 4)
        gap = true_strength(*ids[:2]) - true_strength(*ids[2:])
        prob = 1 / (1 + math.exp(-(gap + rng.gauss(0, 55)) / 200))
        goal = rng.choice([4, 6])
        a = b = 0
        while max(a, b) < goal:
            if rng.random() < prob:
                a += 1
            else:
                b += 1
        public = rng.random() < .2
        for k, model in models.items():
            left, right = [table[k][i] for i in ids[:2]], [table[k][i] for i in ids[2:]]
            if k == 'legacy':
                forecast = old_prediction(left, right)
                l, r = model.legacy_teams(left, right, a, b, public=public)
            else:
                forecast = model.expected_fraction(left, right)
                l, r = model.teams(left, right, a, b, public=public)
            stats[k]['prediction'] += (forecast - a / (a + b))**2
            for i, p in zip(ids, l + r):
                stats[k]['skill'] += (individual[i] - p.mu)**2 / 4
                stats[k]['movement'] += (p.mu - table[k][i].mu)**2 / 4
                table[k][i] = p
    return {k: {name: math.sqrt(v / count) for name, v in metrics.items()}
            for k, metrics in stats.items()}


def summarize(tours):
    output = {}
    for name in tours[0]['complete']:
        values = {k: [row[k][name] for row in tours] for k in tours[0]}
        summary = {k: round(mean(v), 7) for k, v in values.items()}
        for k in sorted(values.keys() - {'complete'}):
            diff = [x - y for x, y in zip(values['complete'], values[k])]
            avg, radius = mean(diff), 1.96 * stdev(diff) / math.sqrt(len(tours))
            summary['complete_minus_' + k] = [round(x, 7) for x in (avg, avg - radius, avg + radius)]
        output[name] = summary
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=128)
    parser.add_argument('--matches', type=int, default=600)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--develop', action='store_true',
                        help='Compare gains on separate development seasons')
    args = parser.parse_args()
    if args.seeds < 2 or args.matches < 1 or args.jobs < 1:
        parser.error("Use at least two seeds, one match and one worker")
    start = 21_000_000 if args.develop else 70_000_000
    scenarios = (['fixed', 'clubs', 'imbalance', 'additive'] if args.develop else
                 ['additive', 'imbalance', 'clubs', 'fixed', 'mixed'])
    stride = 10_000 if args.develop else 1_000_000
    output = dict(tours_per_scenario=args.seeds, matches_per_tour=args.matches,
                  first_seed=start, stride=stride)
    with Pool(args.jobs) as pool:
        for index, scenario in enumerate(scenarios):
            output[scenario] = summarize(pool.map(tour, [
                (scenario, start + index * stride + s, args.matches, args.develop)
                for s in range(args.seeds)]))
    print(json.dumps(output, indent=2))
