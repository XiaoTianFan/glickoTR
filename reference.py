"""Regenerate the cross-language replay fixtures. Synthetic players only."""
import json
from pathlib import Path

from glickoTR import replay


def generate():
    games = [
        ([0], [1], [6, 2], {}),
        ([0], [2], [4, 3], {'public': True}),
        ([2], [3], [10, 5], {'tiebreak': True}),
        ([3], [0], [3, 6], {'status': 'retired'}),
        ([0], [4], [7, 5], {}),
        ([1], [0], [4, 6], {}),
        ([0], [1], [8, 10], {'public': True, 'tiebreak': True}),
        ([5], [0], [6, 3], {'public': True}),
        ([0, 5], [1, 2], [6, 4], {'public': True}),
        ([0], [2], [0, 6], {}),
        ([3, 4], [0, 5], [4, 3], {'public': True}),
        ([2], [0], [7, 6], {}),
        ([0, 1], [2, 5], [4, 0], {}),
        ([4, 3], [1, 0], [6, 2], {}),
        ([2, 1], [3, 5], [2, 6], {}),
        ([0, 5], [1, 2], [6, 2], {'public': True}),
        ([5, 0], [2, 1], [2, 4], {}),
        ([1, 2], [5, 0], [6, 5], {'public': True}),
        ([4, 3], [0, 5], [3, 4], {}),
        ([2, 1], [0, 5], [10, 8], {'tiebreak': True}),
        ([0], [2], [6, 0], {}),
        ([0], [1], [3, 3], {'status': 'tie'}),
        ([0, 1], [2, 5], [3, 2], {'status': 'dnf', 'public': True}),
        ([1], [2], [2, 2], {'status': 'dnf'}),
        ([0, 5], [3, 4], [5, 5], {'status': 'tie'}),
    ]
    records = [dict(sequence=i, date='2026-04-11', left=a, right=b, games=g, options=o)
               for i, (a, b, g, o) in enumerate(games)]
    # Include season gaps, real multi-set lengths and both ladders. Match
    # totals are paired with set scores for the database integration test.
    for day, left, right, scores, public in [
        ('2026-04-12', [0], [4], [[6,3],[4,6],[6,1]], True),
        ('2026-04-12', [0,5], [1,2], [[6,2],[6,4]], False),
        ('2026-08-10', [1], [0], [[4,3],[4,2]], False),
        ('2027-03-20', [0,1], [2,5], [[7,5],[6,7],[6,2],[5,7],[7,6]], True),
        ('2027-03-20', [2], [3], [[6,0]], False),
    ]:
        records.append(dict(sequence=len(records),date=day,left=left,right=right,
                            games=list(map(sum,zip(*scores))),scores=scores,
                            options=dict(sets=len(scores),public=public)))
    for record, _, states in replay(records):
        record['after'] = [[p.mu, p.phi, p.sigma] for p in states]
        yield json.dumps(record, separators=(',', ':'))


if __name__ == '__main__':
    output = Path(__file__).parent / 'benchmarks' / 'reference.json'
    output.write_text('[\n  ' + ',\n  '.join(generate()) + '\n]\n')
