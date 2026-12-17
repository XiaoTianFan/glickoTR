import math
import random
import unittest
from dataclasses import replace

from glickoTR import (DoublesGlickoTR, DoublesState, RollingGlickoTR,
                      State, WALKOVER, replay)


class DoublesTests(unittest.TestCase):
    def setUp(self):
        self.model = DoublesGlickoTR()
        self.a, self.b, self.c, self.d = [DoublesState(i) for i in range(4)]

    def test_fixed_partner_evidence(self):
        self.assertEqual(self.model._gain(0, False), .8)
        self.assertAlmostEqual(self.model._gain(12, False), .8 / math.sqrt(2))
        self.assertEqual(self.model._gain(60, False), .4)
        self.assertEqual(self.model._gain(60, True), .8)

    def test_balanced_and_mismatched(self):
        a, b = replace(self.a, mu=1800), replace(self.b, mu=1200)
        c, d = replace(self.c, mu=1200), replace(self.d, mu=1800)
        self.assertEqual(self.model.expected_fraction((a, b), (c, d)), .5)
        self.assertLess(self.model.expected_fraction((a, b), (self.c, self.d)), .5)
        (aa, bb), (cc, dd) = self.model.teams((a, b), (c, d), 6, 3)
        self.assertAlmostEqual(aa.mu - a.mu, bb.mu - b.mu)
        self.assertGreater(aa.mu, a.mu)
        self.assertAlmostEqual(aa.mu + cc.mu, 3000)
        self.assertAlmostEqual(bb.mu + dd.mu, 3000)
        self.assertEqual(len(aa.recent), 1)
        self.assertEqual(a.recent, ())

    def test_allocation_and_weight(self):
        a = replace(self.a, phi=40)
        b = self.b
        left, right = (a, b), (self.c, self.d)
        (aa, bb), _ = self.model.teams(left, right, 6, 1)
        (aaa, bbb), _ = self.model.teams(left, right, 6, 1, public=True)
        self.assertAlmostEqual((bb.mu - b.mu)/(aa.mu - a.mu), 4.)
        self.assertGreater(aaa.mu, aa.mu)
        self.assertGreater(bbb.mu, bb.mu)
        self.assertLess(aa.phi, bb.phi)
        unchanged = self.model.teams(left, right, 0, 0, status=WALKOVER)
        self.assertEqual(unchanged, (left, right))

    def test_diversity_gate_shrinkage_and_mirroring(self):
        a, b, c, d = self.a, self.b, self.c, self.d
        for _ in range(15):
            (a, b), (c, d) = self.model.teams((a, b), (c, d), 6, 1)
        self.assertEqual(a.partnership(b).effect, 0)
        (a, c), (b, d) = self.model.teams((a, c), (b, d), 6, 4)
        for i in range(20):
            (a, c), (b, d) = self.model.teams((a, c), (b, d), 6, 0)
            link = a.partnership(c)
            self.assertEqual(link, c.partnership(a))
            if i == 0:
                self.assertEqual(link.effect, 0)
            else:
                self.assertGreater(link.effect, 0)
            self.assertLessEqual(link.effect, 50)
        self.assertEqual(len(a.recent), 4)
        self.assertRaises(ValueError, self.model.teams, (self.a, c), (b, d), 4, 1)

    def test_order_and_numerical_stability(self):
        rng = random.Random(125)
        players = [DoublesState(i) for i in range(12)]
        for _ in range(1500):
            a, b, c, d = rng.sample(players, 4)
            actual = self.model.expected_fraction((a, b), (c, d))
            reverse = self.model.expected_fraction((d, c), (b, a))
            self.assertAlmostEqual(actual + reverse, 1)
            x, y = rng.randrange(9), rng.randrange(1, 9)
            l, r = self.model.teams((a, b), (c, d), x, y)
            rr, ll = self.model.teams((d, c), (b, a), y, x)
            for p, mirror in zip(l + r, ll[::-1] + rr[::-1]):
                self.assertAlmostEqual(p.mu, mirror.mu, places=9)
                self.assertTrue(math.isfinite(p.sigma) and 0 < p.phi <= 350)
                players[p.player] = p

    def test_replay_order_and_isolation(self):
        first = dict(date='2026-05-01', sequence=4, left=[1], right=[2], games=[6, 0])
        last = dict(date='2026-05-02', sequence=2, left=[2], right=[3], games=[6, 4])
        team = dict(date='2026-05-02', sequence=1, left=[1, 3], right=[2, 4], games=[4, 3])
        ordered = list(replay([last, team, first]))
        self.assertEqual([r['sequence'] for r, _, _ in ordered], [4, 1, 2])
        self.assertEqual(ordered[1], next(replay([team])))
        self.assertEqual(ordered[2], list(replay([first, last]))[-1])
        self.assertNotEqual(ordered[2][2][1], next(replay([last]))[2][1])
        with self.assertRaises(ValueError):
            list(replay([first, first]))
        for values in ({'date': '2026-02-30'}, {'date': '12/31/2025'}, {'sequence': '2'}):
            with self.assertRaises(ValueError):
                list(replay([{**first, **values}]))
        with self.assertRaises(ValueError):
            list(replay([{**team, 'left': [1, 2]}]))
        self.assertRaises(ValueError, self.model.teams, (self.a, self.b), (State(), State()), 4, 3)
        self.assertRaises(ValueError, RollingGlickoTR().match, self.a, self.b, 4, 3)


if __name__ == '__main__':
    unittest.main()
