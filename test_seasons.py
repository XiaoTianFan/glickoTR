import math
from dataclasses import replace
from datetime import date, timedelta
import unittest

from glickoTR import (DEFAULT, State, DoublesState, DoublesGlickoTR, RollingGlickoTR,
                      _age, _decay, expected_fraction, volume, weight_for, replay)
from ntrp import KNOTS_050, estimate, fit_knots, initial_rating, spline

DAY = date(2024, 2, 29)


class SeasonTests(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(expected_fraction(State(4000), State(500)), .999)
        self.assertEqual(expected_fraction(State(500), State(4000)), .001)
        model = DoublesGlickoTR()
        a,b,c,d = [DoublesState(i, 4000 if i<2 else 500) for i in range(4)]
        self.assertEqual(model.expected_fraction([a,b],[c,d]), .999)
        self.assertEqual(model.expected_fraction([c,d],[a,b]), .001)

    def test_decay_and_absence(self):
        p = State(1700, 100, last_played=DAY)
        self.assertEqual(_age(p, DAY+timedelta(14), DEFAULT), p)
        for days in (15, 120, 240, 365, 8000):
            q = _age(p, DAY+timedelta(days), DEFAULT)
            self.assertEqual(q.mu, p.mu)
            self.assertAlmostEqual(q.phi**2, min(350**2, 100**2+90**2*(days-14)/365.25))
            self.assertAlmostEqual(_decay(DAY+timedelta(days), DAY, DEFAULT), 2**(-days/120))
        # Frozen information in a late result is not re-aged on each replay.
        ladder = RollingGlickoTR()
        q, r = ladder.match(p, State(), 4, 1, played_on=DAY+timedelta(240))
        self.assertEqual(r.recent[0].opponent_phi, _age(p,DAY+timedelta(240),DEFAULT).phi)
        self.assertEqual(q.recent[0].played_on, DAY+timedelta(240))
        for day in (DAY, None):
            with self.assertRaises(ValueError):
                ladder.match(q,r,6,1,played_on=day)

    def test_length(self):
        self.assertEqual(volume(9),1)
        self.assertAlmostEqual(volume(18,2), math.sqrt(2)*1.06)
        self.assertGreater(volume(18,3),volume(18,2))
        self.assertGreater(volume(18,2),volume(18,1))
        self.assertEqual(volume(60,5),2)
        self.assertEqual(weight_for(25,22,public=True,sets=5),3)
        self.assertEqual(weight_for(25,22,tiebreak=True),.6)
        with self.assertRaises(ValueError):
            volume(1,2)

    def test_clock_per_ladder_and_custom_seeds(self):
        team = dict(date='2024-02-29',sequence=-1,left=[1,2],right=[3,4],games=[6,4])
        solo = dict(date='2024-03-01',sequence=1,left=[1],right=[4],games=[6,0])
        other = dict(team,date='2025-03-01',sequence=2)
        seed = {1: DoublesState(1,1700,110)}
        series = list(replay([other,solo,team],doubles_seeds=seed))
        self.assertEqual(series[0][1][0],seed[1])
        self.assertEqual(series[1][1][0],State())
        self.assertEqual(series[-1],list(replay([team,other],doubles_seeds=seed))[-1])
        self.assertEqual(series[-1][2][0].recent[1][1],DAY)

    def test_expanded_tails_and_legacy_calibration(self):
        bands = [[870, 890, 900], [950, 990], [1010, 1090],
                 [1110, 1190], [1210, 1290], [1310, 1400]]
        self.assertEqual(fit_knots(bands), (780, 890, *range(1000, 1801, 100)))
        self.assertRaises(ValueError, fit_knots, [[830, 890, 900], *bands[1:]])
        legacy = (1287, 1455, 1568, 1646, 1720, 1815, 2005)
        self.assertEqual(estimate(1000, legacy), 2.5)
        self.assertEqual(estimate(2200, legacy), 6.)
        self.assertEqual(estimate(1910, legacy), 5.5)
        self.assertLess(estimate(1150), 2.5)
        self.assertGreater(estimate(2050), 6.)
        for level in (1.5, 7.5, float('nan')):
            self.assertRaises(ValueError, initial_rating, level)
        self.assertRaises(ValueError, spline, (1, 2))
        self.assertRaises(ValueError, spline, (*legacy[:-1], float('inf')))

    def test_calibration_continuity_and_configured_signup(self):
        for lo, hi in ((1100, 1400), (1800, 2100)):
            ratio = (estimate(hi) - estimate(lo)) / (
                estimate(hi, KNOTS_050) - estimate(lo, KNOTS_050)
            )
            self.assertTrue(1.0 < ratio < 1.03)
        self.assertEqual(round(estimate(1500), 2), 3.20)
        self.assertEqual(round(estimate(1500, KNOTS_050), 2), 3.19)
        custom = [1030 + i * 105 for i in range(11)]
        for i, mu in enumerate(custom):
            level = 2.0 + i / 2
            self.assertEqual(initial_rating(level, custom), mu)
            self.assertEqual(estimate(mu, custom), level)
        self.assertRaises(ValueError, initial_rating, 3.5, [1000] * 11)

    def test_spline(self):
        self.assertEqual([initial_rating(i/2) for i in range(4,15)],
                         [1033,1245,1452,1556,1631,1709,1803,1898,1995,2093,2191])
        for x,y,d in spline():
            self.assertEqual(estimate(x), y)
            self.assertAlmostEqual((estimate(x+.001)-estimate(x-.001))/.002,d,places=6)
        # Verify extrema of each quadratic derivative, including between nodes.
        for (x,y,a),(xx,yy,b) in zip(spline(),spline()[1:]):
            c = 3*(yy-y)/(xx-x) - a - b
            t = (a-c)/(a+b-2*c) if a+b != 2*c else 0
            for v in (0,1,max(0,min(1,t))):
                derivative = a*(1-v)**2 + 2*c*v*(1-v)+b*v**2
                self.assertGreaterEqual(derivative,0)
                self.assertLess(derivative,.00712)
        self.assertRaises(ValueError,initial_rating,3.01)
