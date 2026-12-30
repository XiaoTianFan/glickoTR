# -*- coding: utf-8 -*-
"""
    glickoTR (Tennis Rating)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~

    A modified Glicko2 rating system tailored for tennis, incorporating
    game score margins and weighting for match completeness.

    RollingGlickoTR uses independent State and DoublesState histories.
    Glicko2 and Rating preserve the original API for fixed rating periods.

    Based on the original glicko2 implementation:
    :copyright: (c) 2012 by Heungsub Lee
    :license: BSD, see LICENSE for more details.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date
from typing import Hashable, Tuple

__version__ = '0.5.1'

# Constants for match status
COMPLETED = 'completed'
TIE = 'tie'
DNF = 'dnf'
RETIRED = 'retired'
WALKOVER = 'walkover'

# Default Glicko-2 parameters
MU = 1500
PHI = 350
SIGMA = 0.06
TAU = 1  # System constant (recommend 0.3 to 1.2) - controls volatility change speed
EPSILON = 0.000001 # Convergence tolerance


class Rating(object):
    """Stores a player's rating details: mu (rating), phi (rating deviation),
    and sigma (rating volatility)."""
    def __init__(self, mu=MU, phi=PHI, sigma=SIGMA):
        self.mu = mu
        self.phi = phi
        self.sigma = sigma

    def __repr__(self):
        c = type(self)
        args = (c.__module__, c.__name__, self.mu, self.phi, self.sigma)
        return '%s.%s(mu=%.3f, phi=%.3f, sigma=%.3f)' % args


class Glicko2(object):
    """
    The Glicko2 calculation engine, modified for tennis results.

    Takes into account game scores and match completeness.
    """
    def __init__(self, mu=MU, phi=PHI, sigma=SIGMA, tau=TAU, epsilon=EPSILON):
        self.mu = mu
        self.phi = phi
        self.sigma = sigma
        self.tau = tau
        self.epsilon = epsilon

    def create_rating(self, mu=None, phi=None, sigma=None):
        """Creates a Rating object, using system defaults if not provided."""
        if mu is None:
            mu = self.mu
        if phi is None:
            phi = self.phi
        if sigma is None:
            sigma = self.sigma
        return Rating(mu, phi, sigma)

    def scale_down(self, rating, ratio=173.7178):
        """Converts a Rating object to the internal Glicko-2 scale."""
        mu = (rating.mu - self.mu) / ratio
        phi = rating.phi / ratio
        return self.create_rating(mu, phi, rating.sigma)

    def scale_up(self, rating, ratio=173.7178):
        """Converts a Rating object from the internal Glicko-2 scale back
        to the original scale."""
        mu = rating.mu * ratio + self.mu
        phi = rating.phi * ratio
        # Clamp the final rating (mu) to a reasonable range
        min_rating = 0
        max_rating = 10000
        mu = max(min_rating, min(mu, max_rating))
        return self.create_rating(mu, phi, rating.sigma)

    def reduce_impact(self, rating):
        """The original Glicko `g(RD)` function. Reduces the impact of games
        as a function of an opponent's RD (phi). High opponent RD = lower impact."""
        # This uses the rating deviation (phi) on the Glicko-2 scale
        return 1. / math.sqrt(1 + (3 * rating.phi ** 2) / (math.pi ** 2))

    def expect_score(self, rating, other_rating, impact):
        """The original Glicko `E` function. Calculates the expected probability
        of the player winning against the opponent."""
        # ratings are on the Glicko-2 scale
        score = 1. / (1 + math.exp(-impact * (rating.mu - other_rating.mu)))
        # Clamp score to prevent it from being exactly 0 or 1, which causes variance_inv issues
        # Use a slightly larger epsilon than the main convergence one if needed
        clamp_epsilon = 1e-1 #####
        return max(clamp_epsilon, min(score, 1.0 - clamp_epsilon))

    def _calculate_match_weight(self, status, player_games, opponent_games):
        """Determines the weight of a match based on its status and completeness.
        - Completed matches, ties and unfinished results have full weight (1.0).
        - Walkovers have zero weight (0.0).
        - Retirements have partial weight, increasing with games played, capped.
        """
        if status == WALKOVER:
            return 0.0
        elif status in (COMPLETED, TIE, DNF):
            return 1.0
        elif status == RETIRED:
            total_games = player_games + opponent_games
            if total_games <= 0: # Avoid division by zero / nonsensical input
                return 0.0
            # Linear ramp up to 18 games (approx 2 sets), capped at 0.8 weight
            # This ensures completed matches always have higher weight.
            threshold_games = 18.0
            max_retirement_weight = 0.8
            weight = min(1.0, total_games / threshold_games) * max_retirement_weight
            return weight
        else:
            # Unknown status, treat as zero weight for safety
            return 0.0

    def determine_sigma(self, rating, difference, variance):
        """The iterative procedure to determine the new volatility (sigma').
        This is unchanged from the standard Glicko-2 algorithm.
        Rating object should be on the Glicko-2 scale."""
        phi = rating.phi
        difference_squared = difference ** 2
        # 1. Let a = ln(sigma^2), and define f(x)
        alpha = math.log(rating.sigma ** 2)

        def f(x):
            """This function is derived from the Glicko-2 paper, used to find
            the new sigma."""
            exp_x = math.exp(x)
            tmp = phi ** 2 + variance + exp_x
            if tmp < 1e-15: # Avoid division by zero or near-zero
                # This case should be rare but could happen if variance is extremely small
                # and exp(x) is also very small. Returning a large negative value
                # should push the search away from this region.
                return -1.0 / (self.tau**2) # Or some other robust handling

            a = exp_x * (difference_squared - phi**2 - variance - exp_x) / (2 * tmp ** 2)
            b = (x - alpha) / (self.tau ** 2)
            return a - b

        # 2. Set the initial values of the iterative algorithm.
        a = alpha
        if difference_squared > phi ** 2 + variance:
            b = math.log(difference_squared - phi ** 2 - variance)
        else:
            k = 1
            # Check bounds to prevent infinite loop if f never goes negative
            max_k = 100 # Safety break
            while k < max_k and f(alpha - k * math.sqrt(self.tau ** 2)) >= 0:
                k += 1
            b = alpha - k * math.sqrt(self.tau ** 2)
        # 3. Let fA = f(A) and f(B) = f(B)
        f_a, f_b = f(a), f(b)

        # Ensure f_a and f_b have opposite signs for the algorithm to work
        # Add a safety check/adjustment if they don't initially
        if f_a * f_b >= 0:
            # This indicates an issue, potentially numerical instability or unusual inputs.
            # Fallback strategy: Return current sigma or a slightly adjusted value.
            # For now, let's return current sigma; a more robust solution might be needed.
            # Warning: This might happen if variance is extremely high relative to diff^2
            # print(f"Warning: determine_sigma convergence issue (f_a={f_a}, f_b={f_b}). Returning current sigma.")
            return rating.sigma # Fallback

        # 4. While |B-A| > epsilon, carry out the iterative steps (Illinois method variant)
        while abs(b - a) > self.epsilon:
            c = a + (a - b) * f_a / (f_b - f_a)
            f_c = f(c)
            if f_c * f_b < 0:
                a, f_a = b, f_b
            else:
                # Modified update (Illinois method)
                f_a *= f_b / (f_b + f_c) # Prevents division by zero if f_b = -f_c
            b, f_b = c, f_c

            # Safety break for potential infinite loops
            if abs(f_b - f_a) < self.epsilon:
                 break

        # 5. Once |B-A| <= epsilon, set new sigma' = exp(A/2) or exp(B/2)
        # Using b as it's the last calculated point
        return math.exp(b / 2)

    def rate(self, rating, series):
        """Calculates the new rating for a player based on a series of match results
        within a rating period.

        Args:
            rating (Rating): The player's Rating object at the start of the period.
            series (list): A list of tuples representing matches played by the player
                           during the period. Each tuple should be in the format:
                           (player_games_won, opponent_games_won, opponent_rating, match_status)
                           Where opponent_rating is the opponent's Rating object at the
                           start of the period, and match_status is one of
                           COMPLETED, TIE, DNF, RETIRED, or WALKOVER.

        Returns:
            Rating: The player's new Rating object for the next period.
        """
        # Step 2. Convert rating to Glicko-2 scale
        rating_g2 = self.scale_down(rating)

        # Calculate intermediate values: variance_inv (1/v) and difference (Delta)
        variance_inv = 0
        difference = 0

        if not series:
            # No games played in the period, only update RD based on volatility (Step 6 logic)
            phi_star = math.sqrt(rating_g2.phi ** 2 + rating_g2.sigma ** 2)
            # No change to mu or sigma if no games played
            return self.scale_up(self.create_rating(rating_g2.mu, phi_star, rating_g2.sigma))

        for player_games, opp_games, other_rating_orig, status in series:
            # Calculate weight for this match
            match_weight = self._calculate_match_weight(status, player_games, opp_games)

            if match_weight <= 0:
                continue # Skip walkovers or zero-weight matches

            # Convert opponent rating to Glicko-2 scale
            other_rating_g2 = self.scale_down(other_rating_orig)
            # Calculate opponent impact g(phi)
            impact = self.reduce_impact(other_rating_g2)
            # Calculate expected score E (probability player wins match)
            expected_score = self.expect_score(rating_g2, other_rating_g2, impact)

            # Calculate actual score (game win percentage)
            total_games = player_games + opp_games
            if total_games <= 0:
                 actual_score = 0.5 # Avoid division by zero; treat as draw if 0 games (should be caught by weight)
            else:
                 actual_score = float(player_games) / total_games

            # Accumulate variance_inv and difference, scaled by match_weight
            variance_inv += match_weight * (impact ** 2 * expected_score * (1 - expected_score))
            difference += match_weight * (impact * (actual_score - expected_score))

        # If variance_inv is zero or very close to zero (e.g., only played walkovers),
        # handle similarly to no games played.
        if variance_inv < self.epsilon:
            phi_star = math.sqrt(rating_g2.phi ** 2 + rating_g2.sigma ** 2)
            return self.scale_up(self.create_rating(rating_g2.mu, phi_star, rating_g2.sigma))

        '''
        # Fix 1: Add a threshold check for minimum variance_inv to ensure stability
        practical_min_variance_inv = 1.5e-4 # Threshold for meaningful update #####
        if variance_inv < practical_min_variance_inv:
            # If variance is too small, indicates near-certain outcomes provided little info.
            # Only update RD based on volatility, similar to no games played.
            # print(f"Debug: variance_inv ({variance_inv:.2e}) below threshold. Skipping mu/sigma update.") # Optional debug log
            phi_star = math.sqrt(rating_g2.phi ** 2 + rating_g2.sigma ** 2)
            return self.scale_up(self.create_rating(rating_g2.mu, phi_star, rating_g2.sigma))
        '''

        # Calculate final v and Delta
        variance = 1. / variance_inv
        difference /= variance_inv # This is Delta in the paper

        # Step 5. Determine the new value of sigma
        new_sigma = self.determine_sigma(rating_g2, difference, variance)

        # Step 6. Update the rating deviation to the new pre-rating period value, phi*
        phi_star = math.sqrt(rating_g2.phi ** 2 + new_sigma ** 2)

        # Step 7. Update the rating and RD to the new values, mu' and phi'
        new_phi = 1. / math.sqrt(1. / phi_star ** 2 + 1. / variance)
        new_mu = rating_g2.mu + new_phi ** 2 * difference # difference already includes 1/v^2 factor

        # Step 8. Convert new rating and RD back to original scale
        return self.scale_up(self.create_rating(new_mu, new_phi, new_sigma))

    def rate_tennis_match(self, rating1, rating2, games1, games2, status):
        """Convenience function to calculate updated ratings for both players
        after a single tennis match.

        Args:
            rating1 (Rating): Player 1's rating before the match.
            rating2 (Rating): Player 2's rating before the match.
            games1 (int): Games won by Player 1.
            games2 (int): Games won by Player 2.
            status (str): Match status (COMPLETED, TIE, DNF, RETIRED, WALKOVER).

        Returns:
            tuple(Rating, Rating): The updated ratings for (Player 1, Player 2).
        """
        # Create the series input for each player's perspective
        series1 = [(games1, games2, rating2, status)]
        series2 = [(games2, games1, rating1, status)] # Note swapped games

        # Calculate new ratings
        new_rating1 = self.rate(rating1, series1)
        new_rating2 = self.rate(rating2, series2)

        return new_rating1, new_rating2

    def quality_1vs1(self, rating1, rating2):
        """Estimates the quality of a match-up (how competitive it is expected to be).
        Lower values mean one player is a heavy favorite. Value near 1 means
        it's expected to be very close. Uses original scale ratings."""
        # Convert to Glicko-2 scale for calculations
        r1_g2 = self.scale_down(rating1)
        r2_g2 = self.scale_down(rating2)
        impact1 = self.reduce_impact(r1_g2)
        impact2 = self.reduce_impact(r2_g2)
        expected_score1 = self.expect_score(r1_g2, r2_g2, impact2) # P1 vs P2 (uses P2 impact)
        expected_score2 = self.expect_score(r2_g2, r1_g2, impact1) # P2 vs P1 (uses P1 impact)

        # Average expected score (how close to 0.5 is the average prediction)
        # A simpler measure might just be based on one player's expected score:
        # quality = 1 - abs(expected_score1 - 0.5) * 2
        # Let's stick to the original implementation's averaging approach:
        expected_score_avg = (expected_score1 + (1.0 - expected_score2)) / 2.0
        # The closer expected_score_avg is to 0.5, the higher the quality.
        quality = 2 * (0.5 - abs(0.5 - expected_score_avg))
        return quality


# ---- Rolling GlickoTR ----------------------------------------------------
# Pre-match opponent snapshots are frozen. Each match releases one fraction
# of its weight now and the rest over a player's next four results. Never
# recompute an opponent using later outcomes when advancing a player's window.
SCALE = 173.7178
KERNEL = (0.75, 0.15, 0.06, 0.03, 0.01)


@dataclass(frozen=True)
class Policy:
    """Frozen at the start of a replay. Time is measured in court days."""
    epsilon: float = .001
    half_life: float = 120.
    annual_rd: float = 90.
    power: float = .5
    set_bonus: float = .12

    def __post_init__(self):
        if not (0 < self.epsilon < .5 and self.half_life > 0
                and 0 <= self.annual_rd <= 350 and 0 <= self.power <= 1
                and 0 <= self.set_bonus <= 1):
            raise ValueError("Invalid policy")


DEFAULT = Policy()
V3 = Policy(.1, math.inf, 0, 0, 0)


def _days(played_on, previous):
    if played_on is None or previous is None:
        return 0
    days = (played_on - previous).days
    if days < 0:
        raise ValueError("Replay in chronological order")
    return days


def _age(player, played_on, policy):
    if played_on is None and player.last_played is not None:
        raise ValueError("A dated history requires a court date")
    days = max(0, _days(played_on, player.last_played) - 14)
    if not days or not policy.annual_rd or player.phi >= 350:
        return player
    variance = player.phi**2 + policy.annual_rd**2 * days / 365.25
    return replace(player, phi=min(350., math.sqrt(variance)))


def _decay(played_on, previous, policy):
    return 2. ** (-_days(played_on, previous) / policy.half_life)


def volume(games, sets=1, policy=DEFAULT):
    """Use actual games and nonempty sets, never scheduled best-of length."""
    if type(sets) is not int or not 1 <= sets <= games:
        raise ValueError("Invalid number of played sets")
    return min(2., (games / 9.)**policy.power * (1 + policy.set_bonus * (1 - 1 / min(5, sets))))


@dataclass(frozen=True)
class Observation:
    opponent_mu: float
    opponent_phi: float
    fraction: float
    weight: float
    played_on: date | None = None


@dataclass(frozen=True)
class State:
    mu: float = 1500.0
    phi: float = 350.0
    sigma: float = 0.06
    recent: Tuple[Observation, ...] = ()  # most recent first
    last_played: date | None = None


def weight_for(games_a, games_b, *, status=COMPLETED, tiebreak=False, public=False,
               sets=1, policy=DEFAULT):
    """Standard sets use games. A standalone points-only contest has its own weight."""
    if any(type(g) is not int or g < 0 for g in (games_a, games_b)):
        raise ValueError("Games must be nonnegative integers")
    if status == WALKOVER:
        return 0.0
    if status not in (COMPLETED, TIE, DNF, RETIRED):
        raise ValueError("Unknown match status")
    if tiebreak and status in (TIE, DNF):
        raise ValueError("Neutral sets require game scores")
    if games_a + games_b == 0:
        raise ValueError("A scored match needs at least one game")
    base = 0.6 if tiebreak else (
        0.8 * min(1.0, (games_a + games_b) / 18.0) if status == RETIRED else
        volume(games_a + games_b, sets, policy)
    )
    return base * (1.5 if public else 1.0)


def impact(phi):
    return 1.0 / math.sqrt(1.0 + 3.0 * (phi / SCALE) ** 2 / math.pi**2)


def _expected(g, gap, policy=DEFAULT):
    return max(policy.epsilon, min(1 - policy.epsilon, 1.0 / (1.0 + math.exp(-g * gap / SCALE))))


def expected_fraction(player, opponent, *, played_on=None, policy=DEFAULT):
    opp = _age(opponent, played_on, policy)
    return _expected(impact(opp.phi), player.mu - opp.mu, policy)


def _volatility(phi2, sigma, diff, variance):
    # Match the production GlickoTR volatility equation (tau = 0.5).
    # Bounded observations put the root close to log(sigma^2).
    alpha = math.log(sigma**2)
    base = phi2 + variance
    x = alpha
    for _ in range(10):
        exp_x = math.exp(x)
        step = 0.125 * exp_x * (diff**2 - base - exp_x) / (base + exp_x)**2
        if abs(alpha + step - x) < 1e-14:
            break
        x = alpha + step
    return math.exp(x / 2)


class RollingGlickoTR:
    """Process one result at a time, retaining up to four prior observations.

    Carry each returned State into that person's next match. In a window
    of size k, use the first k weights without renormalizing. A result can
    therefore contribute at most its base weight over the player's career.
    """

    def __init__(self, kernel=KERNEL, *, policy=DEFAULT):
        self.policy = policy
        self.kernel = tuple(kernel)
        if (not 1 <= len(self.kernel) <= 5
                or not all(math.isfinite(k) and k > 0 for k in self.kernel)
                or not math.isclose(sum(self.kernel), 1.0, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Supply one to five positive weights summing to one")

    def update(self, player, observation):
        if observation.weight == 0:
            return player
        if not (0 <= player.mu <= 5000 and 0 < player.phi <= 5000 and 0 < player.sigma <= 1):
            raise ValueError("Invalid player state")
        played_on = observation.played_on
        player = _age(player, played_on, self.policy)
        window = (observation,) + player.recent[:len(self.kernel) - 1]
        diff = info = mass = 0.0
        for k, obs in zip(self.kernel, window):
            if not (0 <= obs.opponent_mu <= 5000 and 0 < obs.opponent_phi <= 5000
                    and 0 < obs.weight <= 3.0 and 0 <= obs.fraction <= 1):
                raise ValueError("Invalid observation")
            g = impact(obs.opponent_phi)
            expected = _expected(g, player.mu - obs.opponent_mu, self.policy)
            weight = k * obs.weight * _decay(played_on, obs.played_on, self.policy)
            diff += weight * g * (obs.fraction - expected)
            info += weight * g * g * expected * (1 - expected)
            mass += weight
        phi2 = (player.phi / SCALE)**2
        sigma = _volatility(phi2, player.sigma, diff, min(1e6, mass / info))
        posterior = 1 / (1 / (phi2 + sigma**2) + info)
        mu = max(0.0, min(5000.0, player.mu + SCALE * posterior * diff))
        return State(mu, SCALE * math.sqrt(posterior), sigma, window[:len(self.kernel) - 1], played_on)

    def match(self, a, b, games_a, games_b, **options):
        """Return two new states, always using both original pre-match ratings."""
        left, right = self.teams((a,), (b,), games_a, games_b, **options)
        return left[0], right[0]

    def teams(self, left, right, games_a, games_b, **options):
        """Singles use State, doubles require four independent DoublesStates."""
        if len(left) == len(right) == 2:
            return DoublesGlickoTR(self.kernel, policy=self.policy).teams(left, right, games_a, games_b, **options)
        if len(left) != 1 or len(right) != 1 or not all(
                isinstance(p, State) for p in (*left, *right)):
            raise ValueError("Use singles states for singles and doubles states for doubles")
        return self.legacy_teams(left, right, games_a, games_b, **options)

    def legacy_teams(self, left, right, games_a, games_b, *, played_on=None, **options):
        """v0.2 opponent averaging, retained for reproducible comparisons."""
        if len(left) != len(right) or len(left) not in (1, 2):
            raise ValueError("Expected two sides of one or two players")
        weight = weight_for(games_a, games_b, policy=self.policy, **options)
        if weight == 0:
            return tuple(left), tuple(right)
        fraction = games_a / (games_a + games_b)

        def side(players, opponents, share):
            obs = Observation(
                sum(p.mu for p in opponents) / len(opponents),
                sum(_age(p, played_on, self.policy).phi for p in opponents) / len(opponents),
                share, weight, played_on,
            )
            return tuple(self.update(p, obs) for p in players)

        return side(left, right, fraction), side(right, left, 1 - fraction)


# ---- Independent doubles ladder ----------------------------------------
@dataclass(frozen=True)
class Partnership:
    matches: int = 0
    mass: float = 0.
    signal: float = 0.

    @property
    def effect(self):
        if self.matches < 3:
            return 0.
        return max(-50., min(50., self.signal / (32. + self.mass)))


@dataclass(frozen=True)
class DoublesState:
    player: Hashable
    mu: float = 1500.
    phi: float = 350.
    sigma: float = .06
    recent: Tuple[Tuple[float, date | None], ...] = ()  # (allocation, court date)
    partners: Tuple[Tuple[Hashable, Partnership], ...] = ()
    last_played: date | None = None

    def partnership(self, partner):
        return dict(self.partners).get(partner.player, Partnership())


class DoublesGlickoTR:
    """Two teams with a common game-share forecast, separate individual updates.

    Both partners carry the same copy of their partnership. A replay must load
    all four pre-match states together. Never initialize from singles results.
    """

    def __init__(self, kernel=KERNEL, imbalance=.06, synergy=True, *, policy=DEFAULT):
        self.policy = policy
        self.kernel = RollingGlickoTR(kernel).kernel
        if not 0 <= imbalance <= .5:
            raise ValueError("Invalid imbalance penalty")
        self.imbalance = imbalance
        self.synergy = synergy

    def strength(self, a, b):
        link = a.partnership(b)
        if link != b.partnership(a):
            raise ValueError("Inconsistent partnership snapshots")
        return ((a.mu + b.mu) / 2 - self.imbalance * abs(a.mu - b.mu)
                + (link.effect if self.synergy else 0.))

    def _forecast(self, left, right):
        if len(left) != 2 or len(right) != 2:
            raise ValueError("Doubles requires two players per side")
        players = (*left, *right)
        if not all(isinstance(p, DoublesState) and p.player is not None
                   and 0 <= p.mu <= 5000 and 0 < p.phi <= 5000 and 0 < p.sigma <= 1
                   for p in players) or len({p.player for p in players}) != 4:
            raise ValueError("Doubles requires four distinct doubles states")
        g = impact(math.sqrt(sum(p.phi**2 for p in players) / 4))
        return g, _expected(g, self.strength(*left) - self.strength(*right), self.policy)

    def _dated(self, left, right, played_on):
        return tuple(tuple(_age(p, played_on, self.policy) for p in side) for side in (left, right))

    def expected_fraction(self, left, right, *, played_on=None):
        return self._forecast(*self._dated(left, right, played_on))[1]

    @staticmethod
    def _gain(appearances, diverse):
        # Repeated results with the same partner reveal less about the
        # individual. Resume the full gain when both have other partners.
        return .8 if diverse else max(.4, .8 / math.sqrt(1 + appearances / 12))

    def teams(self, left, right, games_a, games_b, *, played_on=None, **options):
        weight = weight_for(games_a, games_b, policy=self.policy, **options)
        if weight == 0:
            return tuple(left), tuple(right)
        left, right = self._dated(left, right, played_on)
        g, expected = self._forecast(left, right)
        error = games_a / (games_a + games_b) - expected
        # A team mean has derivative 1/2 for each member.
        info = .25 * g**2 * expected * (1 - expected)
        gradient = .5 * weight * g * error

        def side(a, b, sign):
            old = a.partnership(b)
            # Without alternative partners, a persistent pair advantage is
            # indistinguishable from individual ability. Exclude that evidence.
            diverse = (any(k != b.player for k, _ in a.partners)
                       and any(k != a.player for k, _ in b.partners))
            mass = weight if diverse and self.synergy else 0.
            sample = max(-300., min(300., old.effect + sign * error * 4 * SCALE / g))
            link = Partnership(old.matches + 1, old.mass + mass, old.signal + mass * sample)

            def posterior(p):
                phi2 = (p.phi / SCALE)**2
                sigma = _volatility(phi2, p.sigma, gradient, min(1e6, 1 / info))
                return 1 / (1 / (phi2 + sigma**2) + weight * info), sigma

            va, sa = posterior(a)
            vb, sb = posterior(b)
            gain = self._gain(old.matches, diverse)
            budget = gain * sign * SCALE * (va + vb) * gradient
            share = max(.2, min(.8, va / (va + vb)))

            def update(p, partner, part, variance, sigma):
                window = ((budget * part, played_on),) + p.recent[:len(self.kernel) - 1]
                movement = sum(k * delta * _decay(played_on, day, self.policy)
                               for k, (delta, day) in zip(self.kernel, window))
                mu = max(0., min(5000., p.mu + movement))
                links = dict(p.partners)
                links[partner.player] = link
                return DoublesState(p.player, mu, SCALE * math.sqrt(variance), sigma,
                                    window[:len(self.kernel) - 1], tuple(links.items()), played_on)

            return update(a, b, share, va, sa), update(b, a, 1 - share, vb, sb)

        return side(*left, 1), side(*right, -1)


def replay(results, seeds=None, *, doubles_seeds=None, policy=DEFAULT):
    """Replay confirmed results ordered by court date, then immutable sequence.

    Each result has date (ISO YYYY-MM-DD), sequence, left, right, games and
    optionally options for weight_for. Seeds are separate per discipline. Each yield
    is (result, before, after), with both tuples ordered as left then right.
    Replaying a corrected list is also a reference for incremental cascades.
    """
    singles, doubles = dict(seeds or {}), dict(doubles_seeds or {})
    rating = RollingGlickoTR(policy=policy)
    seen = set()

    def order_key(row):
        day, seq = row['date'], row['sequence']
        if (not isinstance(day, str) or day != date.fromisoformat(day).isoformat()
                or type(seq) is not int):
            raise ValueError("Use YYYY-MM-DD dates and integer sequences")
        return day, seq

    for row in sorted(results, key=order_key):
        if row['sequence'] in seen:
            raise ValueError("Duplicate journal sequence")
        seen.add(row['sequence'])
        left, right = row['left'], row['right']
        players = (*left, *right)
        if len(set(players)) != len(players):
            raise ValueError("Duplicate player")
        paired = len(left) == 2
        states = doubles if paired else singles
        before = tuple(states.get(i) or (DoublesState(i) if paired else State()) for i in players)
        a, b = rating.teams(before[:len(left)], before[len(left):], *row['games'],
                            played_on=date.fromisoformat(row['date']), **row.get('options', {}))
        after = a + b
        states.update(zip(players, after))
        yield row, before, after
