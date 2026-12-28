"""Reproducible paired calibration and independent validation on synthetic tours.

Only the standard library is required. Scores are generated once per tour,
then reused by all candidates. Each independent tour is one statistical unit.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import exp, sqrt
from random import Random
from statistics import mean, stdev

from glickoTR import V3, KERNEL, Observation, RollingGlickoTR, State, expected_fraction

CANDIDATES = {
    'legacy': (1.,),
    'responsive': KERNEL,
    'medium-fast': (.70, .15, .08, .045, .025),
    'fast': (.65, .16, .10, .06, .03),
    'moderate': (.50, .20, .15, .10, .05),
    'taper': (.40, .25, .17, .11, .07),
    'flat': (.20,) * 5,
}
SCENARIOS = ('steady', 'sparse', 'drift', 'upsets')


def tour(rng, scenario, players, matches):
    skills = [rng.gauss(1500., 160.) for _ in range(players)]
    for i in range(matches):
        if scenario == 'sparse':
            a, b = rng.randrange(players // 4), rng.randrange(players)
            while b == a:
                b = rng.randrange(players)
        else:
            a, b = rng.sample(range(players), 2)
        if scenario == 'drift':
            for p in (a, b):
                skills[p] += rng.gauss(0., 15.)
            if i == matches // 2:
                for p in rng.sample(range(players), players // 4):
                    skills[p] += rng.choice((-180, 180))
        gap = skills[a] - skills[b] + rng.gauss(0., 65.)
        if scenario == 'upsets' and rng.random() < .12:
            gap += rng.choice((-480, 480))
        # Best of one short or long set, deciding game at target - 1 all.
        # Standalone super tiebreaks have a lower base weight.
        tiebreak = rng.random() < .11
        target = 10 if tiebreak else rng.choice((4, 6))
        prob = 1 / (1 + exp(-gap / (300 if tiebreak else 190)))
        x = y = 0
        while max(x, y) < target or (tiebreak and abs(x - y) < 2):
            if rng.random() < prob:
                x += 1
            else:
                y += 1
        weight = (1.5 if rng.random() < .2 else 1.) * (.6 if tiebreak else 1.)
        yield a, b, x / (x + y), weight, skills[a], skills[b]


def evaluate(series, players, kernel):
    model = RollingGlickoTR(kernel, policy=V3)
    states = [State()] * players
    counts = [0] * players
    latest_skill = {}
    skill2 = forecast2 = cold2 = mature2 = 0.
    nc = nm = 0
    for a, b, share, weight, sa, sb in series:
        left, right = states[a], states[b]
        prediction = (expected_fraction(left, right, policy=V3) + 1 - expected_fraction(right, left, policy=V3)) / 2
        forecast2 += (prediction - share)**2
        for p, player, opp, fraction, skill in (
            (a, left, right, share, sa), (b, right, left, 1 - share, sb)
        ):
            result = model.update(player, Observation(opp.mu, opp.phi, fraction, weight))
            states[p] = result
            latest_skill[p] = skill
            skill2 += (result.mu - skill)**2
            if counts[p] < 5:
                cold2 += (result.mu - skill)**2
                nc += 1
            else:
                mature2 += (result.mu - player.mu)**2
                nm += 1
            counts[p] += 1
    # Ordering audit at tour end. Unseen players have no ranking. Charge half
    # an error for tied ratings and skip any pairs with equal latent skill.
    errors = total = 0
    order = sorted(latest_skill, key=latest_skill.get)
    for i, p in enumerate(order):
        for q in order[:i]:
            if latest_skill[p] != latest_skill[q]:
                errors += (states[p].mu < states[q].mu) + .5 * (states[p].mu == states[q].mu)
                total += 1
    return dict(skill_rmse=sqrt(skill2 / (2 * len(series))),
                cold_rmse=sqrt(cold2 / nc), step_rms=sqrt(mature2 / nm),
                prediction_rmse=sqrt(forecast2 / len(series)),
                misordered_pairs=errors / total)


def trial(job):
    scenario, seed, candidates = job
    series = list(tour(Random(seed), scenario, 48, 600))
    return scenario, {name: evaluate(series, 48, k) for name, k in candidates.items()}


def summarize(tours):
    result = {}
    for name in tours[0]:
        result[name] = {}
        for metric in tours[0][name]:
            values = [x[name][metric] for x in tours]
            losses = [x[name][metric] - x['legacy'][metric] for x in tours]
            # Paired 95% normal approximation across independent tours.
            delta = mean(losses)
            half = 1.96 * stdev(losses) / sqrt(len(losses))
            result[name][metric] = {
                'mean': mean(values), 'delta': delta,
                'ci95': [delta - half, delta + half],
            }
    return result


def run(seeds=128, jobs=1, tune=False):
    if not 2 <= seeds <= 100000 or jobs < 1:
        raise ValueError("Use 2 to 100000 paired tours per scenario and at least one worker")
    candidates = CANDIDATES if tune else {'legacy': (1.,), 'rolling': KERNEL}
    offset = 0 if tune else 10000000
    inputs = [(scenario, offset + i * 100000 + j, candidates)
              for i, scenario in enumerate(SCENARIOS) for j in range(seeds)]
    tours = {scenario: [] for scenario in SCENARIOS}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for scenario, scores in pool.map(trial, inputs, chunksize=4):
            tours[scenario].append(scores)
    return {'seeds_per_scenario': seeds, 'matches': 600 * len(inputs),
            'offset': offset, 'kernels': candidates,
            'results': {s: summarize(tours[s]) for s in SCENARIOS}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tune', action='store_true')
    parser.add_argument('--seeds', type=int, default=128)
    parser.add_argument('--jobs', type=int, default=1)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
