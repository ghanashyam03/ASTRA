# Galileo VEEGA Validation Report

**Outcome: converged.** Given only the mission specification
(`data/benchmarks/galileo_veega_1989.yaml`), the MGA-1DSM solver finds a
Venus–Earth–Earth gravity-assist tour with Galileo's structure: the same flyby
sequence, a 2:1 Earth resonance between the two Earth flybys, and encounter
dates within 12 days of the historical ones.

Raw output: [galileo_veega_mga1dsm.json](galileo_veega_mga1dsm.json), produced by

```bash
python scripts/validate_galileo_veega.py --out docs/validation/galileo_veega_mga1dsm.json
```

(seed 0, 4 restarts, differential evolution 400 generations × population 15 per
restart, then monotonic basin hopping; 951,553 patched-conic evaluations, 25 min).
A seeded single-restart version runs as the slow test
`tests/benchmark/test_galileo_veega_mga1dsm.py`.

Historical values are from the NASA PDS Galileo mission catalog.

## Why the earlier attempt failed

The previous benchmark used the gated Lambert chain solver and found no feasible
trajectory in 1,500 trials: 92.6% were rejected for impossible flyby geometry and
7.4% for exceeding the Δv budget. At the time, its per-leg time-of-flight range
(30–400 days) also excluded the two long historical legs.

The chain solver still fails with the corrected specification, whose leg ranges
contain the historical legs: 0 feasible out of 1,099 trials in its 240 s budget
(70.7% impossible geometry, 29.3% Δv budget exceeded;
`tests/benchmark/test_galileo_veega.py`, seed 7). That solver joins ballistic
Lambert arcs at each flyby and requires the turn to be achievable there.
Galileo's Earth–Earth leg leaves and returns to the same planet, so its two Lambert
endpoints nearly coincide, and the geometry of a tour like this only closes with
small deep-space manoeuvres. The chain solver can express neither.

MGA-1DSM (Vasile & De Pascale, 2006) gives every leg one deep-space manoeuvre
(DSM) and makes flybys exact unpowered hyperbolae. The resonant leg then becomes
an ordinary leg.

## Benchmark specification changes

* The time-of-flight bounds now contain the historical legs:
  E→V 80–200 d (historical 115 d), V→E 150–400 d (301 d), E→E 600–900 d (731 d),
  E→J 700–1300 d (1,094 d).
* The capture orbit is Galileo's actual one: perijove 4.00 R_J (214,476 km
  altitude) with an initial period of about 200 days. Before, it was a circular
  orbit at 200,000 km altitude: capturing into that from the optimum's arrival
  v∞ (5.66 km/s) costs 9.47 km/s, against 0.75 km/s for the real orbit.

## Result: patched conics

| Event | ASTRA | Historical | Δ days | ASTRA altitude (km) | Historical altitude (km) |
|---|---|---|---|---|---|
| Launch | 1989-10-29 | 1989-10-18 | +11.8 | | |
| Venus | 1990-02-21 | 1990-02-10 | +11.9 | 17,459 | 16,123 |
| Earth 1 | 1990-12-11 | 1990-12-08 | +3.9 | 3,558 | 960 |
| Earth 2 | 1992-12-07 | 1992-12-08 | −0.6 | 302 | ~304 |
| Jupiter arrival | 1996-01-03 | 1995-12-07 | +27.7 | | |

| Quantity | Value |
|---|---|
| Total Δv | **0.844 km/s** |
| Launch C3 | 14.16 km²/s² |
| Deep-space manoeuvres | 93.7 m/s (92.5 m/s of it on the Earth–Earth leg) |
| Jupiter arrival v∞ | 5.663 km/s |
| Jupiter orbit insertion | 751 m/s |
| Earth–Earth period ratio | 2.0025 (historical: 2:1 resonance) |
| Launch to arrival | 2,257 days (historical 2,241) |

Restarts converged to 5.981, 0.856, 0.862 and 0.844 km/s. Three of the four found
the historical family; the first stopped in a different, much worse basin.

Arrival comes about four weeks after the historical date. The objective is total
Δv only, and the final leg's cost is nearly flat across a range of arrival dates.
So the optimizer has no reason to reproduce the real arrival, which was also
constrained by operations. The slow test therefore asserts the three flyby dates
(within 45 days) but not the arrival date.

The Earth-1 flyby is higher than the historical one (3,558 vs 960 km). Within
this model a lower pass is not cheaper: the optimizer places the Earth-1 periapsis
where the following resonant leg needs the least DSM Δv. The flown altitude
reflects constraints the objective does not include.

## Result: Sun + planet half-legs (three-body model)

Patched conics put all of a planet's gravity into an instantaneous turn at its
centre and leave it out of every heliocentric arc. The `three_body` model instead
integrates each half-leg between a flyby periapsis and the next DSM under Sun +
planet gravity, with the planet on its SPICE ephemeris. There is no cut-off at the
sphere of influence (see the README section "Sun + Planet Half-Legs").

| | Patched conics | Same trajectory, three-body | Re-optimized, three-body |
|---|---|---|---|
| Total Δv | 0.844 km/s | 1.344 km/s | **0.948 km/s** |
| DSMs (E→V, V→E, E→E, E→J) | 0.0, 1.1, 92.5, 0.0 m/s | 7.7, 113.6, 211.1, 273.5 m/s | 47.1, 48.3, 101.9, 4.9 m/s |
| Jupiter v∞ | 5.663 km/s | 5.598 km/s | 5.640 km/s |
| Jupiter orbit insertion | 751 m/s | 738 m/s | 746 m/s |
| Earth-2 altitude | 302 km | 302 km | 440 km |
| Earth–Earth period ratio | 2.0025 | 1.9962 | 2.0042 |

Read the table as follows:

1. **Flying the patched optimum in the better model costs 0.50 km/s more.** The
   patched model's DSMs no longer connect the arcs, because the planets' pull
   outside the flyby is now included. That difference is the size of the
   patched-conic error for this tour.
2. **Most of it is recoverable.** After small changes to the decision vector
   (dates within 2.5 days, Earth-2 flyby 138 km higher), the three-body cost is
   0.948 km/s. That is 0.104 km/s above the patched estimate.
3. **The structure survives.** The encounter dates, the 2:1 resonance and the
   flyby sequence are the same in both models.

The refinement here is bounded L-BFGS-B with finite-difference gradients: 2,472
three-body evaluations, 43 min. The neural multi-fidelity alternative is compared
with it in [galileo_neural_multifidelity.md](galileo_neural_multifidelity.md).

## Limits of the comparison

Even the three-body model is not a high-fidelity reconstruction of the flown
trajectory:

* Launch is patched at Earth's centre: there is no ascent, parking orbit or
  Earth–Moon dynamics.
* Each half-leg feels the Sun and one planet only. Other planets and solar
  radiation pressure are not included.
* The Jupiter capture burn is an impulsive periapsis burn into the target orbit
  (the real JOI was a long finite burn). The approach geometry is not optimized.
* The objective is minimum Δv. The historical trajectory also met launch-period,
  operations, science and Shuttle/IUS constraints that are not modelled.

So the agreement shown here is structural: the same tour family, encounter dates
and resonance. Δv figures are not reproduced to flight-data precision, and the
total Δv is not compared with the mission's flight budget, which covered other
manoeuvres.
