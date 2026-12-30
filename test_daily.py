import random
import unittest
from datetime import date, timedelta
from itertools import permutations

from daily import DailySingles, release, replay_singles
from glickoTR import State


class JointTests(unittest.TestCase):
    first = date(2025, 2, 1)
    games = [
        (1, "A", "B", 6, 1, {}),
        (2, "B", "C", 3, 3, dict(status="tie")),
        (3, "A", "C", 6, 4, {}),
        (4, "B", "A", 2, 6, dict(public=True)),
    ]

    def test_permutation_and_retry(self):
        ref = DailySingles()
        ref.settle(self.first, self.games)
        for order in permutations(self.games):
            m = DailySingles()
            for k, a, b, x, y, o in order:
                m.apply(k, self.first, a, b, x, y, **o)
            for p, s in m.states.items():
                self.assertAlmostEqual(ref.states[p].mu, s.mu, 9)
                self.assertAlmostEqual(ref.states[p].phi, s.phi, 9)
            before = m.states.copy()
            with self.assertRaises(ValueError):
                m.settle(self.first, order)
            self.assertEqual(m.states, before)
            m.apply(5, self.first, "A", "D", 0, 0, status="walkover")
            self.assertEqual(m.states, before)

    def test_return_and_frozen_age(self):
        for age in (1, 7, 8, 120):
            m = DailySingles()
            m.apply(1, self.first, "B", "C", 6, 4)
            s = m.states["C"]
            m.apply(2, self.first + timedelta(days=age), "B", "A", 6, 0)
            n = m.states["C"]
            if age <= 7:
                self.assertGreater(n.mu, s.mu)
                self.assertLessEqual(n.mu - s.mu, m.limit)
            else:
                self.assertEqual(n, s)
            self.assertEqual((s.last_played, s.recent), (n.last_played, n.recent))

    def test_configured_joint_bound_and_legacy_replay(self):
        # A dominant public performance moves a recent nonparticipant
        # by over 25 points before blending. Check both directions.
        for direction in (1, -1):
            rows = [
                dict(sequence=1, date=self.first.isoformat(), left=["B"], right=["C"],
                     games=[6, 4], options=dict(public=True)),
                dict(sequence=2, date=(self.first + timedelta(1)).isoformat(),
                     left=["B"], right=["A"], games=[18, 0][::direction],
                     options=dict(sets=3, public=True)),
            ]
            for expected, config in [(25, {}), (10, {"limit": 10}), (4, {"limit": 4})]:
                _, before, after = list(replay_singles(rows, **config))[-1]
                self.assertAlmostEqual(after["C"].mu - before["C"].mu, direction * expected)
                self.assertEqual(after["C"].last_played, self.first)
                self.assertEqual(after["C"].recent, before["C"].recent)
        for invalid in (-1, 5001, float("nan"), float("inf")):
            self.assertRaises(ValueError, DailySingles, limit=invalid)

    def test_release(self):
        for k, v in enumerate((0.15, 0.06, 0.03, 0.01, 0, 0)):
            self.assertAlmostEqual(release(1, k, 1), v)
        for n in range(1, 15):
            budget = 0.75 + sum(
                max(0, n - k) * f / n for k, f in enumerate([0, 0.15, 0.06, 0.03, 0.01])
            )
            self.assertAlmostEqual(budget + release(n, 0, 5), 1.0)
            self.assertAlmostEqual(
                release(n, 0, 3), release(n, 0, 1) + release(n, 1, 2)
            )

    def test_repeats(self):
        m = DailySingles()
        m.apply(1, self.first, "A", "B", 6, 3)
        m.apply(2, self.first + timedelta(1), "B", "A", 6, 3)
        self.assertAlmostEqual(m.states["A"].recent[0][1][0][-1], 1 / 2**0.5)
        m.apply(3, self.first + timedelta(9), "A", "B", 6, 3)
        self.assertAlmostEqual(m.states["A"].recent[0][1][0][-1], 1)

    def test_chronology(self):
        g = [
            dict(
                sequence=k,
                date=self.first.isoformat(),
                left=[a],
                right=[b],
                games=[x, y],
                options=o,
            )
            for k, a, b, x, y, o in self.games
        ]
        self.assertEqual(list(replay_singles(g)), list(replay_singles(reversed(g))))
        m = DailySingles({"A": State(2100, 100)})
        m.settle(self.first, self.games)
        self.assertRaises(
            ValueError, m.apply, 7, self.first - timedelta(1), "A", "B", 6, 3
        )

    def test_stress(self):
        r = random.Random(425)
        m = DailySingles()
        for i in range(300):
            a, b = r.sample(range(10), 2)
            d = self.first + timedelta(days=i // 6)
            m.apply(i, d, a, b, 6, r.randrange(6), public=i % 3 == 0)
            for p, u in m.direct.items():
                state = m.states[p]
                self.assertLessEqual(abs(u.mu - state.mu), m.limit + 1e-6)
                self.assertTrue(0 < state.phi <= 351)
                self.assertLessEqual(len(state.recent), 4)
