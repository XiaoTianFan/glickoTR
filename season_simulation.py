"""Paired simulation of short formats, BO3/5, season breaks and mixed doubles.

No database, account data or third-party packages. One statistical unit = an
independent simulated tour. All variants see the exact same match sequence.
"""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from random import Random
from statistics import mean, stdev

from glickoTR import (DEFAULT, V3, Policy, State, DoublesState, RollingGlickoTR,
                      DoublesGlickoTR, expected_fraction)


def variants(selection):
    cases = {'v3': V3, 'limits': replace(V3, epsilon=.001), 'candidate': DEFAULT}
    if selection:
        start = DEFAULT
        cases.update({
            'initial': Policy(.001, 120, 65, .5, .12), 'no_age': replace(start, annual_rd=0),
            'no_fade': replace(start, half_life=math.inf),
            'no_length': replace(start, power=0, set_bonus=0),
            'gentle': Policy(.001, 180, 40, .30, .08),
            'no_set_bonus': replace(DEFAULT, set_bonus=0),
            'long_memory': replace(DEFAULT, half_life=240),
            'quick': Policy(.001, 60, 90, .65, .16),
            'short_memory': replace(DEFAULT, half_life=60),
            'fast_rd': replace(DEFAULT, annual_rd=115),
            'steady': Policy(.001, 90, 35, .5, .08),
            'short': Policy(.001, 45, 50, .4, .1),
        })
    return cases


def generate(mode, rng, count, paired):
    # Synthetic latent strengths evolve independently of all rating policies.
    n = 32
    scale = 285 if mode == 'wide' else 155
    truth = [rng.gauss(1500, scale) for _ in range(n)]
    if mode == 'wide':
        truth[0], truth[1] = 2880, 800
    guesses = [1500 if rng.random() < .6 else v + rng.gauss(0, 80) for v in truth]
    if mode == 'wide':
        guesses[0] = 3000
    yield guesses
    links = {(i, j): rng.gauss(0, 38) for i in range(n) for j in range(i+1, n)}
    day = date(2021, 1, 1)
    for k in range(count):
        if k and k % 180 == 0 and mode in ('return', 'wide'):
            day += timedelta(days=rng.randrange(120, 430))
            for i in range(n):
                truth[i] += rng.gauss(0, 90 if mode == 'return' else 36)
        if rng.random() < .45:
            day += timedelta(days=1)
        if paired and rng.random() < .35:
            i, j = rng.sample(range(0, n, 2), 2)
            seats = (i, i+1, j, j+1)
        else:
            seats = tuple(rng.sample(range(n), 4 if paired else 2))
        if mode in ('drift', 'return'):
            for i in seats:
                truth[i] += rng.gauss(0, 14)
                if rng.random() < .015:
                    truth[i] += rng.choice([-110, 110])

        def team(i, j):
            return ((truth[i]+truth[j])/2 - .08*abs(truth[i]-truth[j])
                    + links[min(i,j), max(i,j)])

        gap = (team(*seats[:2]) - team(*seats[2:]) if paired
               else truth[seats[0]] - truth[seats[1]])
        gap += rng.gauss(0, 60)
        if mode == 'upsets' and rng.random() < .1:
            gap += rng.choice([-430, 430])
        # Random service advantage and day form. Simulate actual stopping
        # rules, including short deciding games. No unplayed sets counted.
        tb = rng.random() < .10
        target = 10 if tb else rng.choice((4, 6, 6))
        needed = 1 if tb else rng.choice((1, 1, 1, 2, 2, 3))
        x = y = sa = sb = 0
        serve = rng.choice([-1, 1])
        while max(sa, sb) < needed:
            a = b = 0
            set_gap = gap + rng.gauss(0, 30)
            while max(a,b) < target or (tb and abs(a-b) < 2):
                prob = 1 / (1 + math.exp(-(set_gap + 87*serve) / (315 if tb else 184)))
                serve *= -1
                if rng.random() < prob:
                    a += 1
                else:
                    b += 1
            sa += a > b
            sb += a < b
            x += a
            y += b
        yield seats, day, x, y, dict(tiebreak=tb, public=rng.random() < .15, sets=sa+sb), tuple(truth[p] for p in seats)


def evaluate(series, policy, paired):
    model = DoublesGlickoTR(policy=policy) if paired else RollingGlickoTR(policy=policy)
    states = [DoublesState(i, mu) if paired else State(mu) for i, mu in enumerate(series[0])]
    forecast = skill = multiset = returning = 0.
    nm = nr = 0
    for seats, day, x, y, options, truth in series[1:]:
        mid = len(seats)//2
        old = [states[i] for i in seats]
        left, right = old[:mid], old[mid:]
        if paired:
            pred = model.expected_fraction(left, right, played_on=day)
        else:
            a, b = old
            pred = (expected_fraction(a,b,played_on=day,policy=policy)
                    + 1 - expected_fraction(b,a,played_on=day,policy=policy)) / 2
        err = (pred - x/(x+y))**2
        forecast += err
        if options['sets'] > 1:
            multiset += err
            nm += 1
        if any(p.last_played and (day-p.last_played).days >= 90 for p in old):
            returning += err
            nr += 1
        l, r = model.teams(left, right, x, y, played_on=day, **options)
        for i, state, target in zip(seats, l+r, truth):
            skill += (state.mu-target)**2 / len(seats)
            states[i] = state
    n = len(series)-1
    result = dict(forecast=math.sqrt(forecast/n), skill=math.sqrt(skill/n),
                  multiset=math.sqrt(multiset/nm))
    if nr:
        result['return'] = math.sqrt(returning/nr)
    return result


def trial(args):
    seed, n, paired, selection, mode = args
    series = list(generate(mode, Random(seed), n, paired))
    return {key: evaluate(series, policy, paired) for key, policy in variants(selection).items()}


def summarize(rows):
    output = {}
    for metric in ('forecast', 'skill', 'multiset', 'return'):
        subset = [r for r in rows if metric in r['v3']]
        if not subset:
            continue
        data = {}
        for key in subset[0]:
            values = [r[key][metric] for r in subset]
            delta = [r[key][metric] - r['v3'][metric] for r in subset]
            avg = mean(delta)
            radius = 1.96*stdev(delta)/math.sqrt(len(delta)) if len(delta)>1 else 0
            data[key] = [round(v, 8) for v in (mean(values), avg, avg-radius, avg+radius)]
        output[metric] = data
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--select', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    repeats, n, offset = (8, 720, 401000) if args.select else (44, 900, 540000)
    scenarios = ['steady','drift','return','upsets','wide']
    output = {'repeats': repeats, 'matches_per_tour': n, 'seed': offset,
              'total_matches': 2*len(scenarios)*repeats*n}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for paired in [False, True]:
            results, pooled = {}, []
            for j, mode in enumerate(scenarios):
                jobs = [(offset+10000*paired+1000*j+i, n, paired, args.select, mode)
                        for i in range(repeats)]
                rows = list(pool.map(trial, jobs))
                results[mode] = summarize(rows)
                pooled.extend(rows)
            results['overall'] = summarize(pooled)
            output['doubles' if paired else 'singles'] = results
    print(json.dumps(output, indent=2, allow_nan=False))
