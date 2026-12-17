# GlickoTR for tennis

[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)

GlickoTR estimates playing strength from the fraction of games a player wins against a given opponent. `RollingGlickoTR` updates everyone involved as soon as a match is confirmed, including a player's first match. The most recent five results for **each player** can influence an update. Singles and doubles share the same player state.

Use Python 3.9 or newer. Copy `glickoTR.py` into your project or import it from this checkout. The engine, tests and simulations use only the Python standard library. `ntrp.py` provides the optional display conversion for the YWD ladder.

## Record a result

```python
from glickoTR import RollingGlickoTR, State
from ntrp import estimate

ladder = RollingGlickoTR()
a, b, c, d = State(), State(), State(), State()

# A wins 6–3, 6–4. Pass game totals, including each set tiebreak as one game.
a, b = ladder.match(a, b, 12, 7)
print(f"{a.mu:.2f}  Estimated NTRP {estimate(a.mu):.2f}")

# A now has two observations and C has one. This match consists only of points.
a, c = ladder.match(a, c, 8, 10, tiebreak=True)

# Doubles on a public event card. All four updates use the same snapshot.
(a, d), (b, c) = ladder.teams((a, d), (b, c), 6, 4, public=True)
```

Each call returns new, immutable states. Save **all** returned states together. A state contains `mu`, `phi`, `sigma` and `recent`, a tuple of up to four `Observation` objects, newest first. Saving only the mean loses the window. For a preview, calculate with the same inputs and discard the return value. For a correction, start at the original pre-match states and replay subsequent matches that involve any changed player, adding their opponents and partners as you go. Keep the original confirmation order.

## How the rolling update works

1. Freeze the opponents' pre-match rating and deviation for both sides. In doubles use the two opponents' arithmetic means. A player's own uncertainty, history and update remain individual.
2. Record the share of games won. Standard matches have weight 1. A points-only contest uses point share at 0.6. A retirement uses `0.8 × min(1, games / 18)`. Public events multiply the weight by 1.5. A walkover contributes zero and leaves the window intact. A tiebreak **within a set** contributes one game. Optional point details are never added to that total.
3. Use the current match and up to four prior observations for that player. Assign the following fractions of each match's own weight, from newest to oldest.

| Results available | Current | Previous | Two back | Three back | Four back |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 75% | | | | |
| 2 | 75% | 15% | | | |
| 3 | 75% | 15% | 6% | | |
| 4 | 75% | 15% | 6% | 3% | |
| 5 or more | 75% | 15% | 6% | 3% | 1% |

The first result moves the rating immediately. The remaining fractions of that result enter as the player returns. No renormalization is applied to short windows. Each observation contributes at most its full base weight over its lifetime. A player with one match and a player with 50 matches use different amounts of history in the same encounter.

For each observation, the expected game share is evaluated at the player's current mean against the **frozen** opponent. Let `s = 173.7178`, `g = 1 / sqrt(1 + 3 (opponent_phi / s)² / π²)` and `E = clamp(logistic(g (mu − opponent_mu) / s), 0.1, 0.9)`. With effective weight `w` and observed share `f` the update uses

```text
D = sum(w × g × (f − E))
I = sum(w × g² × E × (1 − E))
V = min(1e6, sum(w) / I)
P = 1 / (1 / ((phi / s)² + sigma_new²) + I)
mu_new  = clamp(mu + s × P × D, 0, 5000)
phi_new = s × sqrt(P)
```

Volatility uses the site's GlickoTR equation with per-unit variance `V`, movement term `D` and `tau = 0.5`. The full expression is in `_volatility`. The one-match site reference is `RollingGlickoTR((1.0,))`. The older `Glicko2` API below retains its original defaults and batch equations for compatibility. Choose one engine for a history and replay from its initial ratings when changing engines.

## Estimated NTRP

`ntrp.estimate(mu)` interpolates linearly between these local reference points using the unrounded rating. Display two decimal places after the first result and a dash for unrated players.

| GlickoTR | ≤1272 | 1438 | 1593 | 1659 | 1709 | 1830 | ≥2072 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Estimate | 2.50 | 3.00 | 3.50 | 4.00 | 4.50 | 5.00 | 6.00 |

These values are calibrated for one community. After replaying the history, 25 supplied reference players fell inside their intended bands. The four anchors at 2.50 set the lower plateau. Interior breakpoints use the midpoint of the gap between adjacent groups. The top of the 4.50–5.00 group sets 5.00. Two more equal half-point intervals reach the 6.00 ceiling, checked against the 6+ anchor. `fit_knots` reproduces the fit from six ascending sets of **post-replay** means. It rejects overlapping groups for review.

This is an unofficial display scale. Two decimal places are a display convention and do not establish measured accuracy. The calibration group is also the fit sample. The estimate never enters the rating update or breaks ranking ties.

## Verification

Run `python3 -m unittest -v`. See [the simulation report](benchmarks/README.md) for the paired experiments, reproducible seeds, confidence intervals and tradeoffs. The [website](https://github.com/XiaoTianFan/YWD-deployment) uses the same equations in PostgreSQL. [Reference match vectors](benchmarks/reference.json) cover asynchronous player histories, the fifth and sixth matches, a retirement, a points-only contest and doubles.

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
