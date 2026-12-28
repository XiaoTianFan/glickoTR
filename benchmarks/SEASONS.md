# GlickoTR 0.4.0 season experiment

Run from the checkout root with Python 3.9+ and the standard library.

```sh
python3 season_simulation.py --select > benchmarks/season-selection.json
python3 season_simulation.py > benchmarks/season-validation.json
python3 reference.py
python3 -m unittest discover
```

## Protocol

We compared policies on identical score sequences using 57,600 development matches. A separate 396,000 matches use different seeds for validation. These counts are unique simulated matches, before multiplying by policies. No real player data enters either study.

There are five equally represented scenarios per discipline. They cover stable players, skill drift, long breaks with skill changes, unpredictable upsets, and a wide field with an extreme favorite. Players can have an inaccurate starting estimate. A game generator with service advantage, match and set noise plays out short or long sets and stops when one side wins the required number of sets. Standalone point contests are also represented. Doubles mixes changing and repeated partners with true pair effects.

Selection compared the old engine, limits only, the combined policy, ablations and stronger and weaker time and volume adjustments. We retained a moderate square-root length factor and a 90-point annual variance scale. This limits the response to a single comeback or long match. Faster RD growth could improve the synthetic return scenario, which assumes substantial skill changes at season breaks. Decay and the set bonus by themselves had small, mixed effects. Their independent benefit is uncertain.

## Independent simulation

Each of 220 independent tours per discipline plays 900 matches. Reported RMSE is the mean of per-tour root mean squared errors. Forecasts precede all updates. Singles forecasts average the two directional expectations in one orientation. Doubles has one team forecast. Skill RMSE compares updated player means with latent simulation strengths. Each JSON metric gives mean, paired difference versus v3 and the low and high ends of its approximate 95% interval (1.96 standard errors across tours). A negative difference favors the new policy. Return metrics use only tours containing a gap of at least 90 days.

| Forecast of observed share | v3 | Limits only | v4 | Paired difference, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Singles | 0.18991 | 0.18830 | 0.18533 | −0.00512 to −0.00405 |
| Doubles | 0.20080 | 0.20028 | 0.19858 | −0.00251 to −0.00193 |
| Multi-set singles | 0.16721 | 0.16532 | 0.16208 | −0.00577 to −0.00448 |
| Multi-set doubles | 0.17668 | 0.17606 | 0.17421 | −0.00281 to −0.00212 |

The simulation is a stress test. Its player population, breaks, format mix and noise can differ from a real league. The intervals measure simulation variability under these assumptions. Real-world performance needs independent prospective validation.
