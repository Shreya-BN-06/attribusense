# AttribuSense

AttribuSense compares five ways of dividing credit for conversions among marketing channels, scoring them against a simulation where the true channel effects are known and examining how they behave on real Google Analytics data. Attribution is hard because journeys only show which channels a customer saw, not which ones changed their decision, so credit often goes to channels that merely appear alongside a purchase.

**Live app:** https://attribusense.streamlit.app/

![Mean absolute error by attribution method](docs/error_by_method.png)

*Mean absolute error against the true channel shares, in a simulation where the true
effects are known. Every attribution method is off by 6-7 points; a randomised holdout
is much closer (one experiment, seed 42).*

## Main findings

1. **No attribution method recovered the true channel effects in the simulation.**
   Across four random seeds (seeds 42, 1, 2, 3), the mean absolute error was
   6.2-7.1 points for first-click, last-click, linear and Shapley, and 7.17-7.30 for
   Markov. Which simple method came out best changed with the seed. Markov was worst
   on every seed.
2. **A randomised holdout was much closer on seed 42** (error 2.1 points), though
   it is a single noisy experiment per channel. Randomisation measures a channel's
   effect because withholding it from a random half of exposed users makes the two
   groups alike in everything else, so any systematic difference in conversions can
   be credited to the channel. Attribution, by contrast, only redistributes credit
   among journeys that already ended in a conversion.
3. **Direct received about 10% of the credit but has no true effect.** Attribution
   credit follows how often a channel appears in journeys, not how much it changes
   behaviour. In the simulation, direct makes up about a tenth of all touches
   wherever they fall in a journey (first-click gives it 10.4%, last-click 10.3%,
   seed 42), so every path-based method gives it about a tenth of the credit,
   although switching its effect off changes nothing. On real sites direct is often
   a return visit, but this simulation does not test that.
4. **Hidden intent is not the main cause of the error.** In a sweep over confounding
   strength (seeds 42, 1, 2; first-click, last-click and linear only), these methods'
   errors stayed between 5.9 and 6.7 points at every level, including none at all.
   Reducing intent's influence did not remove the error, so most of it comes from how
   path-based methods assign credit, by position or frequency, rather than from
   confounding.
5. **Making order matter did not rescue the sequence-based method.** With two
   sequence effects added (social then email, display then paid search), Markov was
   still the worst method (average error over seeds 42, 1, 2 of 7.17 with sequence
   effects vs 7.24 without, a negligible change).
6. **On real Google Analytics data, the methods barely differ.** With unknown
   sessions removed, only 10.7% of conversions (299 of 2,799) involve more than one
   channel (24.6% when unknown sessions are kept). First-click, last-click and linear
   give a single-channel journey identical credit, so they cannot differ there. In
   the simulation the methods also agreed closely and were all still wrong, so
   agreement is not evidence of accuracy.
7. **Data handling mattered more than method choice on real data.** Treating unknown
   sessions differently moved direct from about 17% to about 9-10% of credit and
   organic search from about 75% to about 45%. The largest gap between methods was
   3.6 points.
8. **Attribution-based cost per conversion understates the cost of incremental
   conversions** by 1.3 to 4 times in the simulation. The per-channel incremental
   conversions add up to 2,119, against 4,573 total conversions.

## What is in the project

| Part | What it does |
|---|---|
| `src/generate_data.py` | Simulates 50,000 users with hidden intent and known channel effects |
| `src/explore.py`, `src/build_journeys.py` | Path and journey queries, and the journey table |
| `src/attribution_simple.py` | First-click, last-click and linear, in SQL |
| `src/attribution_markov.py`, `src/attribution_shapley.py` | Markov removal effect and Shapley values |
| `src/combine_results.py` | Merges every method's results into one file for the dashboard |
| `src/compare_methods.py` | Runs all five methods on any database |
| `src/sweep_confounding.py` | Tests how the error changes as intent's influence is reduced |
| `src/sweep_sequence.py` | Tests all methods with and without sequence effects |
| `src/load_ga4.py`, `src/build_ga4_journeys.py` | Load GA4 sessions and turn them into journeys, in two versions |
| `src/budget_cpa.py`, `src/scenario.py` | Cost per conversion and the budget scenario model |
| `app.py` | Streamlit dashboard with three tabs |
| `tests/` | Checks on journeys, results, the scenario model and cost tables |

## Method notes

- **Simulation.** Each user has a hidden purchase intent that affects both which
  channels they see and whether they buy. A channel's true effect is the number of
  conversions lost when its effect is switched off with everything else held fixed,
  which assumes people would still follow the same journeys if a channel were
  removed. Because the true effect is defined this way, every method can be scored
  against a known answer, which real data never provides. It cannot show how large
  these errors would be for real channels, because the effects, the intent mechanism
  and the sequence designs were all chosen by the simulator's author.
- **Holdout.** For each channel, half of the exposed users were chosen at random to
  have it withheld.
- **Real data.** Google Merchandise Store GA4 sample, Nov 2020 to Jan 2021:
  360,129 sessions from 270,154 users. About 42% of sessions have no usable channel
  and 16% are the store's own pages, so results are shown two ways (unknown sessions
  removed, or kept as a channel). Sessions from `analytics.google.com` were counted
  as internal traffic, which is a judgment call.
- **Data source.** The GA4 data is Google's public obfuscated sample from the
  Google Merchandise Store ([documentation](https://developers.google.com/analytics/bigquery/web-ecommerce-demo-dataset),
  BigQuery table `bigquery-public-data.ga4_obfuscated_sample_ecommerce`). This
  repository contains only aggregated results, not the raw sessions.
- **Budget simulator.** Compares two straight-line forecasts with the simulator's own
  response curve, where each extra touch adds less than the last. The incremental-cost
  forecast uses the simulator's true effects, which a real analyst would not have.

## Limits

- Everything about accuracy comes from one simulator design. It shows how methods
  can fail, not how real channels behave.
- Only one sequence design was tested (two adjacent-pair effects). That Markov did not
  improve does not mean it cannot do better under other designs. Markov was worst in
  this simulator, which does not show that Markov attribution is a poor method in
  general.
- The confounding sweep did not include Markov or Shapley.
- The main results use four seeds (42, 1, 2, 3) and the sweeps use three (42, 1, 2),
  so the ranges shown are ranges, not confidence intervals.
- Channel costs are invented.
- The holdout is a single noisy experiment per channel.
- GA4 has no ground truth and no costs, so the real-data tab shows disagreement
  between methods, not accuracy.
- The GA4 sample is old, obfuscated data from one store, and `user_pseudo_id` is a
  browser ID, so one person on two devices counts as two users.
- Attribution credit is not proof of cause.

## Run it

    pip install -r requirements.txt
    python src/generate_data.py
    python src/build_journeys.py
    python src/attribution_simple.py
    python src/attribution_markov.py
    python src/attribution_shapley.py
    python src/combine_results.py
    python src/budget_cpa.py
    python src/sweep_confounding.py    # finding 4
    python src/sweep_sequence.py       # finding 5
    streamlit run app.py
    pytest

To rebuild the GA4 tab: export sessions from BigQuery to `data/ga4_sessions.csv`, then run:

    python src/load_ga4.py
    python src/build_ga4_journeys.py drop
    python src/build_ga4_journeys.py unknown
    python src/compare_methods.py data/ga4_drop.duckdb
    python src/compare_methods.py data/ga4_unknown.duckdb

---

Copyright (c) 2026 Shreya B N. All rights reserved.
