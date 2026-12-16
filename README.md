# Supplementary code: desert edge-monitoring review

This archive reproduces every analytical number and the analytical figures
(Figs. 4-8) of the manuscript
"Edge Intelligence for Satellite-Connected Industrial IoT in Desert Environments: Sensing, Fusion, and Reliability".

Requirements: Python 3.9+, numpy, matplotlib, pytest.

```
python -m desert_edge.report          # prints all numbers quoted in the text
python -m desert_edge.figures out/    # writes fig_budget, fig_fusion, fig_subset, fig_energy, fig_thermal (PDF and PNG)
python -m pytest -q tests             # checks the quoted numbers
```

Contents

- `desert_edge/models.py`
  - Eqs. (1)-(2): k-of-K voting, beta-factor common cause, unequal marginals.
  - `SubsetModel`: common causes on any subset of sensors (pairwise clusters,
    alpha-factor style), exact enumeration, any fusion rule.
  - Eq. (3)-(4) data budget for the three use cases, SBD message counts,
    credit-based cost, 270-byte downlink model updates.
  - Energy per SBD session, standby energy, solar harvest, nuisance-alarm
    capacity of a node.
  - Gateway redundancy with a common-cause term, and connectivity of a
    single- or dual-ended multi-hop chain.
  - `sensitivity()`: one-at-a-time sensitivity of the energy, reliability,
    and network results (session duration, false alarm rate, soiling,
    battery efficiency and charge inhibition at high temperature, relay hops,
    gateway MTBF/MTTR and common-cause fraction, number of nodes, raw data
    rate, per-attempt session success). This reproduces the sensitivity
    table of the manuscript.
  - Parameter estimation: `beta_ci`, `events_for_precision`, `days_for_beta`
    (confidence intervals and logging time for the common-cause fraction) and
    `identifiable` (common-cause versus chance coincidences).
  - `unequal_example`: 2-of-3 voting with unequal sensor rates.
  - `regime_mixture`: calm and dust-storm regimes (temporal correlation).
  - `retry_stats`, `max_nuisance_with_retries`: energy and delivery latency
    with failed SBD sessions and retransmissions.
  - `enclosure_profile`, `seasonal_affordability`: ambient, enclosure, and
    processor temperature over a summer and a winter day, battery charge
    windows, throttling hours, and seasonal alarm capacity.
- `desert_edge/report.py`: prints the numbers.
- `desert_edge/figures.py`: regenerates the figures.
- `tests/test_models.py`: unit and Monte Carlo tests, including the beta
  estimator on synthetic logs of 5x10^6 windows.

All inputs are the design assumptions stated in the manuscript. The code
contains no field data.
