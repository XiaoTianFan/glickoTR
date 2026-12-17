# Rolling window evaluation

The question was whether gradual updates could reduce large swings while giving both players a useful rating from their first result. We compared the one-match site model with six positive, normalized five-match weight schedules. All models shared the same initial states, match sequence, expected game-share bounds and volatility equation.

## Reproduce the experiment

Run these commands from the repository root with Python 3.12. Worker count only changes parallelism.

```sh
python3 -m unittest -v
python3 simulation.py --tune --seeds 64 --jobs 4 > benchmarks/selection.json
python3 simulation.py --seeds 256 --jobs 4 > benchmarks/validation.json
```

- [Selection](selection.json) uses 64 tours per scenario, or 153,600 matches for each candidate. Among the rolling candidates, 75/15/6/3/1 gave the lowest skill error for steady, sparse and changing players. The 65/16/10/6/3 candidate did slightly better during upsets. Flatter schedules reduced movement further and adapted more slowly. We selected the responsive schedule to balance those effects.
- [Validation](validation.json) uses separate seeds starting at 10,000,000. It compares the frozen choice to the one-match baseline on 1,024 tours, totaling 614,400 new matches. Each tour starts 48 players with independent latent skills drawn from a normal distribution centered on 1500 with standard deviation 160. The model starts all players at 1500 with deviation 350 and volatility 0.06.
- Each tour contains 600 singles results. The generator draws short or long sets and points-only contests, with 20% public weighting. Match-day form noise has standard deviation 65. The generator uses logistic game probabilities with a different scale from the rating engine. Predictions are made before seeing the match result.
- Steady tours use random pairings. In sparse tours, one side is drawn from a quarter of the player pool. In drift tours, skills change at each appearance and a quarter of the players shift by ±180 halfway through. In upset tours, 12% of matches get a one-off shift of ±480.
- Confidence intervals use the tour as the independent unit. Calculate each metric for each tour, then the rolling-minus-baseline difference within each tour. Report the mean difference ± 1.96 times its standard error across the 256 independent tours per scenario. The intervals are descriptive and unadjusted for multiple comparisons. Consecutive player updates are correlated.

## Held-out results

Lower is better in these tables. Skill error is root mean squared error against known latent skill after each update. The first five results for each player form the early sample. Movement is the root mean square of changes in μ after those five results.

| Scenario | Skill error, baseline → rolling | Paired difference, 95% interval | First five, baseline → rolling | Movement, baseline → rolling |
| --- | ---: | ---: | ---: | ---: |
| Steady | 73.61 → 73.41 | −0.21 [−0.28, −0.14] | 110.76 → 110.00 | 18.04 → 14.45 |
| Sparse | 69.59 → 69.48 | −0.11 [−0.18, −0.04] | 107.42 → 107.06 | 15.84 → 12.66 |
| Drift | 91.65 → 92.12 | +0.47 [+0.41, +0.54] | 111.51 → 110.87 | 18.67 → 15.09 |
| Upsets | 84.57 → 83.70 | −0.86 [−0.94, −0.79] | 123.60 → 121.14 | 21.68 → 17.24 |

Movement fell **19.2–20.5%**. Early skill error declined in every scenario. The tradeoff is slower adaptation to large changes in true skill.

Game-share error is the RMSE of the symmetric pre-match forecast. Ordering error is the fraction of pairs ranked in the wrong order by final μ relative to their latest latent skill. Tied estimates count as half an error. Unseen players are excluded. Ordering was added as a secondary diagnostic after selection.

| Scenario | Game-share error, baseline → rolling | Ordering error, baseline → rolling |
| --- | ---: | ---: |
| Steady | 22.733% → 22.734% | 7.900% → 7.892% |
| Sparse | 22.353% → 22.358% | 9.730% → 9.732% |
| Drift | 23.635% → 23.686% | 11.898% → 12.056% |
| Upsets | 26.838% → 26.788% | 10.079% → 10.067% |

Ordering changes for steady, sparse and upset tours have paired intervals spanning zero. Drift increased ordering error by about 0.16 percentage points. Full precision and all intervals are in the JSON files.

## Historical check and limits

An offline replay of the target ladder contained 480 confirmed matches. Excluding seven test matches left 473 for the descriptive comparison. Root mean squared rating movement across all updates fell from 45.95 to 38.64 points. Pre-match game-share error rose from 24.04% to 24.27%, about 0.22 percentage points. This supports using the change for stability. It provides no general claim of better forecasts.

The experiments above model singles. The separate doubles experiments below use the same rolling weights. Retirement weights, side symmetry and replay are covered by deterministic tests. The historical sample comes from one community with repeated opponents and no independent skill labels. No player names, match logs or account IDs are included here. [reference.json](reference.json) contains only synthetic cases. Each case gives zero-based player indices, game totals, match options and the expected [μ, φ, σ] for the left side followed by the right side.

## Independent doubles ladder

The doubles experiments test three different quantities. **Game-share error** is the root mean squared error (RMSE) of a team's prediction made before seeing a score. **Skill error** is the RMSE of all four individual ratings against their simulated skills after each update. **Movement** is the root mean square of all individual changes, including first matches. Small movement is useful only when the estimates also remain informative.

```sh
python3 doubles_simulation.py --develop --seeds 56 --jobs 3 > benchmarks/doubles-selection.json
python3 doubles_simulation.py --seeds 256 --jobs 3 > benchmarks/doubles.json
python3 reference.py
```

### Method

Each synthetic season contains 40 players and 600 matches. True individual skills have mean 1500 and standard deviation 165. A team's underlying strength starts at the arithmetic mean, with an optional penalty of 9% of the partner gap and a fixed random partnership effect of standard deviation 48. The generator adds match noise of standard deviation 55, uses a logistic scale of 200, and plays to four or six games. Twenty percent of results carry the public-event weight. All candidates see the same scores, teams and dates within a season.

- **Additive** uses random partners and pure average strength.
- **Imbalance** uses random partners and the gap penalty.
- **Clubs** draws two regular pairs 65% of the time and four random players otherwise. The generator includes both the gap penalty and partnership effects.
- **Fixed** keeps identical partners throughout the season with the same underlying strength model as clubs.
- **Mixed** draws a player from each half of the true skill distribution for each team, with changing partners, a gap penalty and partnership effects. The model has no access to those skill labels.

The [development set](doubles-selection.json) uses seeds starting at 21,000,000 and covers the first four structures. We compared an initial gain of 0.65 held constant for pairs lacking alternative partners against gains decreasing as the pair plays together. We chose 0.8 with a decay scale of 12 and a floor of 0.4. For fixed partners, this reduced forecast error from 0.22145 to 0.22100. Starting at 0.9 improved forecasts slightly further but increased individual skill error and movement in that scenario. The moderate gain balances all three metrics.

### Validation

The [independent evaluation](doubles.json) starts at seed 70,000,000. It covers 256 new seasons for each of five scenarios, or **768,000 matches**. The baseline is the former individual-versus-average-opponents update. Its team forecast averages the two individual expectations on each side and reconciles the two directions. All entries start with fresh ratings in both arms, so the experiment isolates the doubles update from any singles history.

Each cell below averages season-level RMSE. The interval is the mean paired difference in forecast RMSE ± 1.96 standard errors over independent seasons. Intervals are descriptive and unadjusted for multiple comparisons.

| Scenario | Forecast, previous → new | Difference in forecast, 95% interval | Skill, previous → new | Movement, previous → new |
| --- | ---: | ---: | ---: | ---: |
| Additive | 0.24259 → 0.23358 | −0.00901 [−0.00942, −0.00861] | 102.20 → 82.97 | 19.28 → 14.63 |
| Imbalance | 0.24253 → 0.23213 | −0.01040 [−0.01084, −0.00996] | 105.51 → 83.69 | 19.44 → 14.69 |
| Clubs | 0.23905 → 0.23573 | −0.00331 [−0.00361, −0.00302] | 119.87 → 106.29 | 19.37 → 14.64 |
| Fixed | 0.22330 → 0.22287 | −0.00042 [−0.00057, −0.00027] | 136.18 → 134.98 | 18.50 → 11.72 |
| Mixed | 0.25113 → 0.24991 | −0.00122 [−0.00153, −0.00091] | 148.12 → 149.41 | 18.76 → 14.64 |

### Limits

Team forecasts and movement improved against the previous model under all five generators. Individual skill error increased by 1.29 points in the mixed scenario (paired 95% interval 0.81 to 1.76). This matters when interpreting an individual leaderboard. If every pair combines a higher- and a lower-rated player, shifting all high skills up and all low skills down can leave every team matchup nearly unchanged. With exclusively fixed pairs the contribution of either person is even harder to identify. Playing in different combinations provides more evidence.

The JSON also compares the complete model with a shared mean forecast and with the gap penalty alone. The simple mean performs slightly better when skills really are additive. The partnership term helps in the mixed scenario, has no effect on exclusive pairs, and does not consistently improve other forecasts. This is simulated evidence. Future evaluation should track real pre-match errors, partner diversity and early rating stability, then refit only on separate training data. These experiments cannot validate the doubles NTRP display scale.
