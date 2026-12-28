import json
import math
import random
import unittest
from pathlib import Path

from glickoTR import V3, TIE, DNF, replay, RETIRED, WALKOVER, Observation, RollingGlickoTR, State, KERNEL, weight_for
from ntrp import estimate, fit_knots, KNOTS, LEVELS


class RollingTests(unittest.TestCase):
    def setUp(self):
        self.model = RollingGlickoTR()

    def test_immediate_and_simultaneous(self):
        a = b = State()
        first, second = self.model.match(a, b, 6, 0)
        self.assertGreater(first.mu, 1500)
        self.assertLess(second.mu, 1500)
        self.assertAlmostEqual(first.mu + second.mu, 3000)
        self.assertEqual(first.recent[0].opponent_mu, 1500)
        self.assertEqual(second.recent[0].opponent_mu, 1500)
        self.assertEqual(a, State())
        self.assertEqual((first, second), self.model.match(a, b, 6, 0))

    def test_winnerless_games(self):
        a, b = State(mu=1700), State(mu=1300)
        x, y = self.model.match(a, b, 3, 3, status=TIE)
        self.assertEqual((x.recent[0].fraction, y.recent[0].fraction), (.5, .5))
        self.assertLess(x.mu, a.mu)
        self.assertGreater(y.mu, b.mu)
        self.assertEqual((x, y), self.model.match(a, b, 3, 3, status=DNF))
        result = self.model.match(a, b, 3, 2, status=DNF, public=True)
        self.assertEqual(result[0].recent[0].fraction, .6)
        self.assertAlmostEqual(result[0].recent[0].weight, 1.5 * math.sqrt(5 / 9))
        with self.assertRaises(ValueError):
            weight_for(0, 0, status=TIE)
        with self.assertRaises(ValueError):
            weight_for(7, 7, status=DNF, tiebreak=True)

    def test_shared_sql_vectors(self):
        vectors = Path(__file__).parent / 'benchmarks' / 'reference.json'
        rows = json.loads(vectors.read_text())
        for game, before, after in replay(rows):
            a, b = game['left'], game['right']
            left, right = after[:len(a)], after[len(a):]
            self.assertEqual(len(game['after']), len(a + b))
            for i, player, values in zip(a + b, left + right, game['after']):
                for actual, expected in zip((player.mu, player.phi, player.sigma), values):
                    self.assertAlmostEqual(actual, expected, delta=1e-10)


    def test_asynchronous_windows_and_reference_vector(self):
        a = b = c = State()
        for i in range(7):
            a, b = self.model.match(a, b, 4, i % 4)
            self.assertEqual(len(a.recent), min(4, i + 1))
            self.assertEqual(a.recent[0].fraction, 4 / (4 + i % 4))
        anew, cnew = self.model.match(a, c, 6, 7)
        self.assertEqual(len(cnew.recent), 1)
        self.assertEqual(len(anew.recent), 4)
        self.assertEqual(cnew.recent[0].opponent_mu, a.mu)
        self.assertEqual(anew.recent[0].opponent_mu, c.mu)
        self.assertAlmostEqual(sum(KERNEL), 1)
        baseline = RollingGlickoTR((1.,), policy=V3)
        self.assertAlmostEqual(baseline.match(State(), State(), 5, 7)[0].mu, 1472.94818474, places=5)

    def test_weights_and_walkovers(self):
        self.assertAlmostEqual(weight_for(7, 5, tiebreak=True, public=True), .9)
        self.assertAlmostEqual(weight_for(12, 5, public=True), 1.5 * math.sqrt(17/9))
        self.assertEqual(weight_for(5, 4, status=RETIRED), .4)
        a, b = self.model.match(State(), State(), 4, 3)
        self.assertEqual(self.model.match(a, b, 0, 0, status=WALKOVER), (a, b))
        self.assertRaises(ValueError, self.model.match, a, b, -1, 0)
        self.assertRaises(ValueError, self.model.match, a, b, 0, 0)
        self.assertRaises(ValueError, self.model.update, a, Observation(1500, 350, 2., 1))
        for weights in ((), (1, 1), (.5, -.5, 1), (.1,) * 10):
            self.assertRaises(ValueError, RollingGlickoTR, weights)

    def test_legacy_doubles(self):
        a, b = self.model.match(State(), State(), 6, 2)
        l, r = self.model.legacy_teams((a, State()), (State(), b), 7, 5, public=True)
        self.assertEqual(l[0].recent[0].opponent_mu, (1500 + b.mu) / 2)
        self.assertEqual(r[1].recent[0].opponent_phi, (350 + a.phi) / 2)
        self.assertEqual([len(p.recent) for p in l + r], [2, 1, 1, 2])
        reverse_r, reverse_l = self.model.legacy_teams((State(), b), (a, State()), 5, 7, public=True)
        for original, reverse in zip(l + r, reverse_l + reverse_r):
            self.assertAlmostEqual(original.mu, reverse.mu, places=10)
            self.assertAlmostEqual(original.phi, reverse.phi, places=10)

    def test_replay_and_numerical_stability(self):
        rng = random.Random(135)
        a, b = State(3000, 100), State(500, 100)
        for _ in range(5000):
            x, y = rng.randrange(30), rng.randrange(1, 20)
            aa, bb = self.model.match(a, b, x, y)
            r, l = self.model.match(b, a, y, x)
            for p, mirror in ((aa, l), (bb, r)):
                self.assertAlmostEqual(p.mu, mirror.mu, places=8)
                self.assertTrue(0 <= p.mu <= 5000 and p.phi > 0 and p.sigma > 0)
                self.assertTrue(all(math.isfinite(v) for v in (p.mu, p.phi, p.sigma)))
            a, b = aa, bb

    def test_scale(self):
        self.assertEqual([estimate(x) for x in KNOTS], list(LEVELS))
        self.assertEqual(estimate(5000), 7.)
        self.assertEqual(estimate(0), 2.)
        seq = [estimate(i) for i in range(5001)]
        self.assertEqual(seq, sorted(seq))
        anchors = [[900], [950, 990], [1010, 1090], [1110, 1190], [1210, 1290], [1310, 1400]]
        self.assertEqual(fit_knots(anchors), tuple(range(800, 1801, 100)))
        self.assertRaises(ValueError, fit_knots, [[900]] * 6)

    def test_anchor_overlap_at_display_precision(self):
        bands = [[900], [950, 1000.2], [999.8, 1090], [1110, 1190],
                 [1210, 1290], [1310, 1400]]
        with self.assertRaises(ValueError):
            fit_knots(bands)
        self.assertEqual(fit_knots(bands, rounding_tolerance=1),
                         tuple(range(800, 1801, 100)))
        # Rounding must keep both players inside their supplied bands.
        bands[1] = [950, 1001]
        with self.assertRaises(ValueError):
            fit_knots(bands, rounding_tolerance=1)
        with self.assertRaises(ValueError):
            fit_knots(bands, rounding_tolerance=10)
