# GlickoTR for tennis

[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)

GlickoTR 0.5.1 estimates playing strength from game shares. Use `daily.DailySingles` for singles and the independent `DoublesGlickoTR` for doubles. Both accept results from a player's first match. Python 3.9+, standard library only.

## Joint singles ratings

```python
from datetime import date
from daily import DailySingles

model = DailySingles()
model.apply(1, date(2026, 4, 1), "B", "C", 6, 4)
changed = model.apply(2, date(2026, 4, 4), "B", "A", 6, 2)
print({p: round(s.mu, 2) for p, s in changed.items()})
```

Save every changed player. Only the two participants receive a match and update their last-played dates. Each court date starts with a frozen joint distribution. Every new score refits that date from its opening. Use unique keys. To edit or delete, replace or remove the observation, then use `daily.replay_singles` on the corrected ledger starting with the original seeds. Never feed a fitted day back into itself. Persist full daily state or rebuild from the original results. The old per-player window is incompatible with this model.

- Keep shared uncertainty only for players who played in the preceding seven days. Discount off-diagonal covariance by 2^(-days/7). Keep the accumulated mean. A returning player retains individual uncertainty with the existing 14-day inactivity grace and aging.
- Discount each match's volume by dividing by sqrt(1 + prior meetings within seven days + (meetings today − 1)/2). Count meetings symmetrically regardless of side. The last term averages over possible orders on the same date.
- Use the 75/15/6/3/1 kernel below. For each player separately, average the deferred shares over all possible within-day positions. A day's group of n releases an additional sum of (n−j) K[j]/n for j=1 through min(n−1,4) per result on that day. Later, use `release` to consume fractions for each newly played position. Frozen opponent observations retain the opening mean and aged RD. Keep tied groups together until every member's deferred budget is spent. The 120-day evidence decay still applies.
- For a row with effective weight w, predict E as below. Use score gradient d=w g (f−E) and information h=w g² E (1−E). Use RMS of both RDs for fresh rows, opponent RD for the reserved fractions. Apply the existing volatility function once per player-day with all terms and add one volatility variance per played match. The own-only anchor uses these terms against fixed opponents.
- Work in units of 173.7178. Apply deferred information locally, with variance v=1/(1/v0+sum h) and shift v sum d. Scale corresponding covariance rows and columns by sqrt(v/v0). For every fresh 75% term with signed incidence vector a, let b=V a and q=1+h aᵀb. Update x by b(d−h aᵀx)/q and subtract h bbᵀ/q from V. This solves a single day-opening quadratic. Each result supplies one shared factor. Solving it requires no repeated message propagation.
- The daily joint mean J may differ from the direct anchor D by at most **25 points** after blending by default. Set l=min(1,limit/|J−D|), using 1 at zero. Publish D+l(J−D), clipped to [0,5000]. Retain sqrt(lᵢ lⱼ) Vᵢⱼ off-diagonal and lᵢ Vᵢᵢ+(1−lᵢ) Vdirectᵢ on the diagonal. This preserves positive definiteness. A player with no game today has yesterday's mean as anchor. Two successive live estimates can differ by up to 50 points on other people's matches under this default.
- Run `python -m unittest discover` and `python daily_simulation.py`. The latter compares forecast error on seeded synthetic clustered schedules. Joint closing estimates are order independent to floating-point precision. Intermediate changes depend on which results are already available.

Set `DailySingles(limit=...)` or `replay_singles(..., limit=...)` to match the configured singles limit. Changing this bound changes both the estimated means and retained covariance. Replay from original seeds, discarding older daily checkpoints. Use `limit=10` to reproduce 0.5.0.

## Legacy pairwise example and doubles API


```python
from datetime import date
from glickoTR import DoublesState, RollingGlickoTR, State, replay
from ntrp import estimate

ladder = RollingGlickoTR()
a, b, c = State(), State(), State()

# A wins 6–3, 6–4. Pass game totals, including each set tiebreak as one game.
a, b = ladder.match(a, b, 12, 7, sets=2, played_on=date(2026, 4, 1))
print(f"{a.mu:.2f}  Estimated NTRP {estimate(a.mu):.2f}")

# A now has two observations and C has one. This match consists only of points.
a, c = ladder.match(a, c, 8, 10, tiebreak=True, played_on=date(2026, 5, 1))

# Use persistent player IDs and fresh doubles states, even for experienced singles players.
ad, bd, cd, dd = [DoublesState(key) for key in 'ABCD']
(ad, dd), (bd, cd) = ladder.teams((ad, dd), (bd, cd), 6, 4, public=True)
```

Save **all** returned states in the same transaction. Preview a match by discarding those return values. Keep each player's singles state, doubles state and partnership data separate. The engine rejects singles states passed to doubles. The old four-player calculation is available explicitly as `legacy_teams` for comparison.

## Tied and unfinished results

Use `status=TIE` for a timed tie or `status=DNF` for an unfinished fixed-game match. Both use the games actually played, with the usual length and event multipliers. A 3–3 score contributes 50% to each side. An interrupted 3–2 contributes 60% and 40%. The rating change depends on the forecast and previous observations. A 50% share can lower a favorite's rating.

For a best-of-three or best-of-five match, add the games from every recorded set. Tied and unfinished sets give neither side a set win. If a player reaches the required set wins, use `COMPLETED`. Otherwise record the match as tied or unfinished and leave both win/loss counters unchanged. A knockout advancement choice belongs to the draw and creates no rating observation. A walkover without play uses `WALKOVER`.

## Legacy chronological replay

Sort confirmed matches by local court date, then immutable confirmation sequence. A late entry gets the last position on its date. A correction retains its sequence, even when its date changes. Pass the original singles starting states as the optional `seeds` mapping. Pass independent doubles starting states via `doubles_seeds`. Signed sequences support imported records.

```python
from glickoTR import replay

results = [
    dict(sequence=1, date='2026-06-12', left=['B'], right=['C'], games=[4, 6]),
    dict(sequence=2, date='2026-06-12', left=['C', 'D'], right=['A', 'B'], games=[6, 4]),
    dict(sequence=3, date='2026-06-10', left=['A'], right=['B'], games=[6, 2]),
]
for game, before, after in replay(results):
    print(game['sequence'], [round(p.mu, 2) for p in after])  # 3, 1, 2
```

The first singles match changes B's state going into the second. C's subsequent singles opponents can also be affected. The doubles result is independent. Use `replay` on the entire corrected list as a reference. A database can optimize this by starting at the earlier of the old and new positions, restoring each participant's first affected pre-match snapshot, and replaying every later match that touches a changed player. Add each new opponent and partner to the set as you go. Preserve dates, IDs and audit timestamps of the other matches.

## Version 0.4.0

Use a fresh replay from original seeds when upgrading. Singles observations now include their court date. Doubles allocations are pairs of movement and date. Never mix v3 snapshots with dated states. Callers without dates can still process an undated series without time effects. For dated observations pass a Python `date` to `played_on` in every forecast and update. The replay API handles ISO dates automatically.

- Limit game-share predictions to 0.1%–99.9% in both disciplines.
- Before each match, age **each** participant’s deviation from their previous court date in this discipline. After a 14-day grace period, add `90² × (days − 14) / 365.25` to variance. Stop at RD 350 and leave any larger custom RD alone. Only the pre-match uncertainty changes. The saved prior is still the actual state after the preceding result.
- For a match with G total games and S sets containing play, use `min(2, sqrt(G / 9) × (1 + 0.12 × (1 − 1 / min(S, 5))))`. Pass the number of nonempty sets via `sets` (default 1). A 6–3, 6–3 result has weight about 1.499. An event multiplier of 1.5 applies after capping. Standalone tiebreak and retirement rules already adjust for evidence and retain their own weights.
- Multiply each window share by `2 ** (−age_days / 120)` using the original observation date. The same decay applies to frozen doubles movements. Do not redistribute expired evidence or decay the player's mean during inactivity. Existing partner terms stay separate.

## Legacy singles and the rolling window

1. Freeze each opponent's pre-match rating and deviation. The immutable `State` holds the current rating, deviation, volatility and at most four prior observations, newest first.
2. Record the share of games won. A nine-game single set has weight 1. Apply the length factor below to standard matches. A points-only contest uses point share at 0.6. A retirement uses `0.8 × min(1, games / 18)`. Public events multiply the weight by 1.5. A walkover contributes zero and leaves the window intact. A tiebreak **within a set** contributes one game. Optional point details are never added to that total.
3. Use the current match and up to four prior observations for that player. Assign the following fractions of each match's own weight, from newest to oldest.

| Results available | Current | Previous | Two back | Three back | Four back |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 75% | | | | |
| 2 | 75% | 15% | | | |
| 3 | 75% | 15% | 6% | | |
| 4 | 75% | 15% | 6% | 3% | |
| 5 or more | 75% | 15% | 6% | 3% | 1% |

The first result moves the rating immediately. The remaining fractions of that result enter as the player returns. No renormalization is applied to short windows. The fractions below are upper bounds before time decay. Each observation contributes at most its full base weight over its lifetime. A player with one match and a player with 50 matches use different amounts of history in the same encounter.

For each observation, the expected game share is evaluated at the player's current mean against the **frozen** opponent. Let `s = 173.7178`, `g = 1 / sqrt(1 + 3 (opponent_phi / s)² / π²)` and `E = clamp(logistic(g (mu − opponent_mu) / s), 0.001, 0.999)`. With effective weight `w` and observed share `f` the update uses

```text
D = sum(w × g × (f − E))
I = sum(w × g² × E × (1 − E))
V = min(1e6, sum(w) / I)
P = 1 / (1 / ((phi / s)² + sigma_new²) + I)
mu_new  = clamp(mu + s × P × D, 0, 5000)
phi_new = s × sqrt(P)
```

Volatility uses the site's GlickoTR equation with per-unit variance `V`, movement term `D` and `tau = 0.5`. The full expression is in `_volatility`. The one-match v3 reference is `RollingGlickoTR((1.0,), policy=V3)`. The older `Glicko2` API below retains its original defaults and batch equations for compatibility. Choose one engine for a history and replay from its initial ratings when changing engines.

## Doubles

Each `DoublesState` has an ID, mean μ, deviation φ, volatility σ, up to four earlier movement allocations and one mirrored record per partner. Initial values are 1500, 350 and 0.06. A match never reads or changes the singles window.

### Team prediction

Let `s = 173.7178`. For each side, average the two means and subtract 6% of the absolute difference. A small partnership effect can enter after three prior appearances together. Let `r` be the root mean square of the four pre-match deviations.

```text
strength(A, B) = (μA + μB) / 2 − 0.06 × |μA − μB| + pair_effect(A, B)
g = 1 / sqrt(1 + 3 × (r / s)² / π²)
E = clamp(logistic(g × (strength(A, B) − strength(C, D)) / s), 0.001, 0.999)
```

The sides expect complementary game shares `E` and `1 − E`. These numbers predict shares of games won. A match win probability would require a separate scoring model. Swapping partners within a side leaves predictions unchanged.

### Individual changes

Let `f` be the observed game share on the left and `w` the match weight. Use half the team gradient and one quarter of its information as a symmetric approximation for each participant. The gap adjustment changes the prediction. It does not assign extra blame to the lower-rated partner.

```text
D = 0.5 × w × g × (f − E)
I = 0.25 × g² × E × (1 − E)
σᵢ' = _volatility((φᵢ / s)², σᵢ, D, min(1e6, 1 / I))
Vᵢ = 1 / (1 / ((φᵢ / s)² + σᵢ'²) + w × I)
φᵢ' = s × sqrt(Vᵢ)
```

Use `+D` on the left and `−D` on the right. A pair receives a total movement of `gain × s × (V₁ + V₂) × signed_D`. Allocate `clamp(V₁ / (V₁ + V₂), 0.2, 0.8)` to the first partner and the remainder to the second. Less certain players usually move more. Each team has its own uncertainty budget, so the update need not sum to zero across the four players.

- The gain is 0.8 once both players have appeared with other partners. Until then, use `max(0.4, 0.8 / sqrt(1 + n / 12))` with `n` prior matches together. Repeated exclusive partnerships provide limited individual evidence.
- Update uncertainty once. Freeze each player's movement allocation. Release it over that player's next five doubles updates including the current one, in the same time-discounted 75/15/6/3/1 proportions as singles. Unreleased changes stay with the individual across partner changes. Clamp the resulting μ to [0, 5000].
- Both partners store identical counts, weighted mass and residual sum for this pairing. Only add mass after **both** have played with another partner. Each eligible result adds weight `w` and weighted sample `w × clamp(previous_effect + signed(f − E) × 4s / g, −300, 300)`. The forecast uses zero before the fourth appearance together and then clamps `residual_sum / (32 + mass)` to ±50. This dampens small samples. Fixed partners never earn a separate effect from their shared results alone.

### Worked example

With no earlier allocations, deviations of 150 and volatility 0.06, an 1800/1200 pair has effective strength 1464. Against another 1800/1200 pair the prediction is 50% per side. A 6–3 win at ordinary weight moves both winners up 5.66 and both losers down 5.66. Against two players at 1500 the first pair expects 45.34% of games. The same win moves each winner up 7.25. Different deviations, past allocations or prior partnerships change the amounts.

## Estimated NTRP

Version 0.5.1 retains the 2.00–7.00 scale. Use `ntrp.estimate(mu)` with the unrounded rating and display two decimals after the first result.

| GlickoTR | ≤1033 | 1245 | 1452 | 1556 | 1631 | 1709 | 1803 | 1898 | 1995 | 2093 | ≥2191 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Estimate | 2.00 | 2.50 | 3.00 | 3.50 | 4.00 | 4.50 | 5.00 | 5.50 | 6.00 | 6.50 | 7.00 |

Use the same eleven increasing rating values for both `estimate(mu, knots)` and `initial_rating(level, knots)` on a configured deployment. The table contains release defaults. For historical comparisons, use `ntrp.KNOTS_050` with the 10-point replay limit.

The calibration aims to keep the center stable and slightly increase separation at the tails. For an old estimate y, its target is `clamp(y + 0.025 min(0,y−3) + 0.02 max(0,y−3.5), 2, 7)`. Fit to the same players after replay, using unrounded estimates. Also apply the target to the previous curve at 25-point intervals from 1025 to 2200 to stabilize sparsely observed levels.

For knot offsets u from 0.5.0, minimize the sum of squared residuals from these groups. Coefficients multiply residuals before squaring.

- Individual errors against target, plus 0.60 times the active players' errors.
- 0.65 times the differences between sorted estimates and sorted targets.
- Errors at the fixed rating intervals above.
- 0.003 times u and 0.004 times the second differences of u.

Bound each offset to ±25 rating points, then round the fitted knots to integers. This once-per-release fit is separate from the older band-based fitter.

`spline` minimizes integrated squared curvature subject to monotonicity constraints. The derivative is continuous, vanishes at both plateaus and peaks below 0.00712 per rating point for the release defaults. `initial_rating` inverts the eleven signup levels. Keep existing initial means when updating calibration. Explicit seven-knot inputs from 0.4.0 retain their original 2.50–6.00 scale.

These are community estimates with in-sample calibration. Two decimals express display precision. Doubles shares the same scale pending independent anchors. The display never enters a match update or breaks ranking ties.

## Verification

See [the season study](benchmarks/SEASONS.md) for the 0.4.0 release.

Run `python3 -m unittest -v`. See [the simulation report](benchmarks/README.md) for singles and doubles experiments, reproducible seeds, confidence intervals and tradeoffs. The [website](https://github.com/XiaoTianFan/YWD-deployment) uses the same equations in PostgreSQL. [Reference match vectors](benchmarks/reference.json) cover asynchronous player histories, the fifth and sixth matches, a retirement, a points-only contest and doubles.

## Original fixed-period API

The original API uses `Glicko2` and `Rating` for discrete rating periods. The examples below remain available for previous clients.

### 1. Initialize the Environment and Ratings

```python
from glickoTR import Glicko2, Rating, COMPLETED, RETIRED, WALKOVER

# Initialize the Glicko2 engine (can customize parameters)
env = Glicko2(tau=0.5) # Example: Lower tau for slower volatility changes

# Create initial ratings for players
player1_rating = env.create_rating(mu=1500, phi=200, sigma=0.06)
player2_rating = env.create_rating(mu=1400, phi=150, sigma=0.05)
player3_rating = env.create_rating(mu=1600, phi=300, sigma=0.07)
```

### 2. Update Ratings After a Single Match

Use `rate_tennis_match` for simplicity.

```python
# Example: Player 1 beats Player 2, 6-3, 6-4 (Completed match)
games1 = 12
games2 = 7
status = COMPLETED

new_player1_rating, new_player2_rating = env.rate_tennis_match(
    player1_rating, player2_rating, games1, games2, status
)

print(f"Old P1 Rating: {player1_rating}")
print(f"New P1 Rating: {new_player1_rating}")
print(f"Old P2 Rating: {player2_rating}")
print(f"New P2 Rating: {new_player2_rating}")

# Example: Player 3 leads Player 1, 6-2, 3-0, then Player 1 retires
games3 = 9 # 6 + 3
games1_retired = 2 # 2 + 0
status_retired = RETIRED

# Ratings used should be from the start of the rating period
# Assuming this match happened *after* the P1 vs P2 match above,
# we might use new_player1_rating here if starting a new period,
# or the original player1_rating if part of the same period.
# For this example, let's assume it's in the same period:
new_player3_rating, updated_player1_rating_after_ret = env.rate_tennis_match(
    player3_rating, player1_rating, games3, games1_retired, status_retired
)

print(f"Old P3 Rating: {player3_rating}")
print(f"New P3 Rating: {new_player3_rating}")
print(f"P1 Rating after retirement loss: {updated_player1_rating_after_ret}")
```

### 3. Update Ratings Over a Period (Multiple Matches)

Use the `rate` method with a list of match results for a specific player.

```python
# Assume player1 played two matches in this period:
# 1. Lost to Player 3 (6-2, 3-0 RET - as above)
# 2. Beat Player 2 (12-7 COMPLETED - as above)

# Ratings used for opponents must be *their* rating at the *start* of the period
player1_series = [
    # (player_games, opp_games, opp_rating_start_period, status)
    (games1_retired, games3, player3_rating, status_retired), # Loss vs P3
    (games1, games2, player2_rating, COMPLETED)             # Win vs P2
]

# Calculate Player 1's rating after the entire period
final_player1_rating_period = env.rate(player1_rating, player1_series)

print(f"Player 1 rating after period: {final_player1_rating_period}")

# You would perform similar calculations for Player 2 and Player 3 based on their matches.
# For Player 3's series, the match against Player 1 would look like:
# (games3, games1_retired, player1_rating, status_retired)
```

### 4. Check Match Quality

```python
quality = env.quality_1vs1(player1_rating, player2_rating)
print(f"Estimated quality of P1 vs P2 matchup: {quality:.3f}") # Closer to 1.0 means more competitive
```

**Note:** For more detailed examples and simulations, please refer to the `glickoTR_simulation_test.ipynb` notebook included in this repository.

### Fixed-period parameters

The Glicko-2 system uses several parameters:

*   `mu` (Default: 1500): The initial average rating.
*   `phi` (Default: 350): The initial rating deviation (uncertainty). Higher means more uncertainty.
*   `sigma` (Default: 0.06): The initial rating volatility. Higher means the rating is expected to fluctuate more.
*   `tau` (Default: 1.0): System constant controlling how quickly volatility changes. Recommended range 0.3 to 1.2. Lower values slow down volatility updates.
*   `epsilon` (Default: 0.000001): Convergence tolerance for iterative calculations.

These can be set when creating the `Glicko2` environment instance or overridden when creating individual `Rating` objects.

## License

This project includes code derived from Heungsub Lee's `glicko2` implementation, which is licensed under the BSD 3-Clause license.

The modifications and additional code specific to `glickoTR` (Copyright (c) 2024, Xiaotian Fan, As33) are also released under the **BSD 3-Clause License**.

See the `LICENSE` file for the full license text.

## Acknowledgments

*   Thanks to **Heungsub Lee** for the original Python `glicko2` implementation.
*   Based on the Glicko-2 rating system developed by **Mark Glickman**.
