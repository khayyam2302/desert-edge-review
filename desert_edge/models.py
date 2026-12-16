"""Analytical models for the review
"Edge Intelligence for Satellite-Connected Industrial IoT in Desert Environments: Sensing, Fusion, and Reliability".

Every number quoted in Sections II-D, V and VI of the revised manuscript is
computed here. Run ``python -m desert_edge.report`` to print them and
``python -m desert_edge.figures`` to regenerate the figures.

All inputs are design assumptions stated in the manuscript (Table 4 and
Section VI). Nothing here is field data.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Iterable, List, Sequence, Tuple

DAY = 86_400.0

# ---------------------------------------------------------------------------
# 1. Fusion under independent and common-cause false alarms (Section V-C)
# ---------------------------------------------------------------------------

def p_kofn_independent(p: float, k: int = 2, K: int = 3) -> float:
    """Eq. (1): k-out-of-K vote with independent, identical sensors."""
    return sum(math.comb(K, i) * p**i * (1 - p) ** (K - i) for i in range(k, K + 1))


def p_kofn_beta(p: float, beta: float, k: int = 2, K: int = 3) -> float:
    """Eq. (2): beta-factor model; the shared cause triggers all K sensors."""
    pc = beta * p
    q = (1 - beta) * p / (1 - beta * p)
    return pc + (1 - pc) * p_kofn_independent(q, k, K)


def p_kofn_beta_unequal(ps: Sequence[float], beta: float, k: int = 2) -> float:
    """Beta-factor model with unequal marginals p_i.

    The shared cause has probability beta * min(p_i) and triggers every
    sensor; each sensor's independent part is set so that its marginal
    probability stays p_i.
    """
    pc = beta * min(ps)
    qs = [1 - (1 - pi) / (1 - pc) for pi in ps]
    return pc + (1 - pc) * _prob_at_least_k(qs, k)


def _prob_at_least_k(qs: Sequence[float], k: int) -> float:
    total = 0.0
    for states in itertools.product([0, 1], repeat=len(qs)):
        if sum(states) >= k:
            pr = 1.0
            for s, q in zip(states, qs):
                pr *= q if s else (1 - q)
            total += pr
    return total


@dataclass
class SubsetModel:
    """Common-cause model with subset-specific shocks.

    This is the shock (Binomial failure rate / alpha-factor style) view used
    in common-cause failure analysis: independent shocks occur in each
    decision window, and a shock assigned to subset S raises a false alarm
    on every sensor in S. Singleton shocks are the independent false alarms.

    ``marginals`` gives each sensor's per-window false-alarm probability.
    ``shared`` maps a subset (tuple of sensor names) to the fraction of the
    smallest member marginal that arises from a shock on that subset. The
    singleton rates are then set so every marginal is matched exactly.
    """

    marginals: Dict[str, float]
    shared: Dict[Tuple[str, ...], float] = field(default_factory=dict)

    def shock_rates(self) -> Dict[FrozenSet[str], float]:
        rates: Dict[FrozenSet[str], float] = {}
        for subset, frac in self.shared.items():
            s = frozenset(subset)
            rates[s] = frac * min(self.marginals[x] for x in s)
        for name, p in self.marginals.items():
            keep = 1.0
            for s, r in rates.items():
                if name in s and len(s) > 1:
                    keep *= 1 - r
            q = 1 - (1 - p) / keep
            if q < 0:
                raise ValueError(f"shared fractions exceed marginal of {name}")
            rates[frozenset([name])] = q
        return rates

    def fused(self, rule: Callable[[FrozenSet[str]], bool]) -> float:
        """Exact probability that ``rule(alarming sensors)`` is true."""
        shocks = list(self.shock_rates().items())
        total = 0.0
        for states in itertools.product([0, 1], repeat=len(shocks)):
            pr = 1.0
            alarming: set = set()
            for st, (subset, r) in zip(states, shocks):
                if st:
                    pr *= r
                    alarming |= subset
                else:
                    pr *= 1 - r
            if pr and rule(frozenset(alarming)):
                total += pr
        return total


def k_of(k: int) -> Callable[[FrozenSet[str]], bool]:
    return lambda a: len(a) >= k


def cross_cluster(*clusters: Iterable[str]) -> Callable[[FrozenSet[str]], bool]:
    """Fire only if at least one sensor in every cluster alarms."""
    cl = [frozenset(c) for c in clusters]
    return lambda a: all(a & c for c in cl)


def scenario_table(p: float = 1e-2, beta: float = 0.2) -> List[Tuple[str, float]]:
    """Fused false-alarm probability for the cases discussed in Section V-C."""
    out: List[Tuple[str, float]] = []
    G, M, T, P = "geo", "mic", "therm", "pir"
    three = {G: p, M: p, T: p}
    out.append(("2-of-3 {G,M,T}, independent", SubsetModel(three).fused(k_of(2))))
    out.append(("2-of-3 {G,M,T}, beta-factor (all three)",
                SubsetModel(three, {(G, M, T): beta}).fused(k_of(2))))
    out.append(("2-of-3 {G,M,T}, pairwise wind cause on {G,M}",
                SubsetModel(three, {(G, M): beta}).fused(k_of(2))))
    out.append(("2-of-3 {G,M,T}, symmetric pairwise causes",
                SubsetModel(three, {(G, M): beta / 2, (G, T): beta / 2,
                                    (M, T): beta / 2}).fused(k_of(2))))
    four = {G: p, M: p, T: p, P: p}
    clusters = {(G, M): beta, (T, P): beta}
    out.append(("2-of-4 {G,M,T,P}, wind {G,M} and sun {T,P} pairs",
                SubsetModel(four, clusters).fused(k_of(2))))
    out.append(("3-of-4 {G,M,T,P}, same pairs",
                SubsetModel(four, clusters).fused(k_of(3))))
    out.append(("cross-cluster (G or M) and (T or P), same pairs",
                SubsetModel(four, clusters).fused(cross_cluster((G, M), (T, P)))))
    return out


def beta_estimate(n_single: float, n_all: float) -> float:
    """beta_hat = N_K / N_1 (Section V-C)."""
    return n_all / n_single


def detection_2of3(d: float) -> float:
    return 3 * d**2 * (1 - d) + d**3


def detection_2of3_correlated(d: float, rho_share: float) -> float:
    """2-of-3 detection when a fraction ``rho_share`` of threats is a strong
    event that every modality detects together (probability d each, jointly),
    and the rest are detected independently. Marginals stay d."""
    # joint part: all three detect with probability d (comonotone), else none
    return rho_share * d + (1 - rho_share) * detection_2of3(d)


# ---------------------------------------------------------------------------
# 2. Data budget (Section VI)
# ---------------------------------------------------------------------------

SBD_MO = 340  # bytes, mobile-originated payload limit
SBD_MT = 270  # bytes, mobile-terminated payload limit


def das_rate(L=50e3, dz=2.0, fs=2e3, bits=16) -> float:
    """Eq. (3), bytes per second."""
    return L / dz * fs * bits / 8


@dataclass
class Case:
    name: str
    raw_Bps: float
    feat_Bpd: float
    dec_Bpd: float
    alarms: int
    alarm_B: int
    heartbeats: int = 24
    heartbeat_B: int = 32
    summaries: int = 0
    summary_B: int = 340

    @property
    def raw_Bpd(self) -> float:
        return self.raw_Bps * DAY

    @property
    def uplink_Bpd(self) -> float:
        return (self.alarms * self.alarm_B + self.heartbeats * self.heartbeat_B
                + self.summaries * self.summary_B)

    @property
    def messages(self) -> int:
        return self.alarms + self.heartbeats + self.summaries

    @property
    def reduction(self) -> float:
        return self.raw_Bpd / self.uplink_Bpd


def cases() -> List[Case]:
    das = das_rate()
    zones = 50e3 / 100.0
    pipeline = Case("Pipeline DAS (50 km)", das,
                    feat_Bpd=(50e3 / 2) * 16 * DAY,         # 16 band energies/channel/s, 8 bit
                    dec_Bpd=zones * DAY,                     # 1-byte label per 100 m zone per s
                    alarms=20, alarm_B=64)
    perim_raw = 1e3 * 3 + 8e3 * 2 + 32 * 24 * 4 * 2 + 10 * 1
    perimeter = Case("Perimeter node", perim_raw,
                     feat_Bpd=4 * 32 * DAY,                  # 32 one-byte values/modality/s
                     dec_Bpd=4 * DAY,                        # one label/modality/s
                     alarms=10, alarm_B=64)
    shm_raw = 3 * 200 * 3 + 4 * 100 * 3
    highway = Case("Highway SHM node", shm_raw,
                   feat_Bpd=64 * 144,                         # 64-byte summary every 10 min
                   dec_Bpd=4 * 144,                           # 4-byte health index
                   alarms=1, alarm_B=64, summaries=1)        # hourly heartbeats now included
    return [pipeline, perimeter, highway]


def model_update_messages(model_B: int = 20_000) -> int:
    """Section IV-E: downlink (MT) messages for a model update."""
    return math.ceil(model_B / SBD_MT)


# ---------------------------------------------------------------------------
# 3. Energy and cost of the uplink (Section VI-B)
# ---------------------------------------------------------------------------

@dataclass
class ModemEnergy:
    """Iridium 9603-class modem, power-cycled per session.

    Datasheet: <= 0.8 W average during an SBD transfer, 34 mA average idle at
    5 V. Ground SBD sessions average about 6 s with a tail to about 25 s.
    Power-up to ready: about 10 s (RockBLOCK developer guide).
    """

    p_session_W: float = 0.8
    t_boot_s: float = 10.0
    t_session_s: float = 6.0
    p_idle_W: float = 0.034 * 5.0

    @property
    def joules_per_message(self) -> float:
        return self.p_session_W * (self.t_boot_s + self.t_session_s)

    def standby_Wh_per_day(self) -> float:
        return self.p_idle_W * 24.0


@dataclass
class SolarNode:
    panel_W: float = 2.0
    sun_hours: float = 6.0   # 5.7-6.7 kWh/m2/day GHI across Saudi stations
    soiling: float = 0.30    # average loss between cleanings (assumption)
    system_eff: float = 0.70 # charger, battery round trip, PV heat (assumption)
    charge_inhibit: float = 0.0  # fraction of harvest lost while the cell is too hot to charge

    def harvest_Wh_per_day(self) -> float:
        return (self.panel_W * self.sun_hours * (1 - self.soiling) * self.system_eff
                * (1 - self.charge_inhibit))


def messages_per_day(nuisance_per_day: float, true_per_day: float = 1.0,
                     heartbeats: int = 24) -> float:
    return heartbeats + true_per_day + nuisance_per_day


def radio_Wh_per_day(n_msgs: float, modem: ModemEnergy) -> float:
    return n_msgs * modem.joules_per_message / 3600.0


def max_nuisance_for_share(node: SolarNode, modem: ModemEnergy, share: float = 0.10,
                           heartbeats: int = 24, true_per_day: float = 1.0) -> float:
    budget_J = share * node.harvest_Wh_per_day() * 3600
    return budget_J / modem.joules_per_message - heartbeats - true_per_day


def credits(msg_bytes: int, bytes_per_credit: int = 50) -> int:
    """Typical SBD reseller billing: one credit per 50 bytes or part thereof."""
    return max(1, math.ceil(msg_bytes / bytes_per_credit))


def credits_per_day(c: Case) -> int:
    return (c.alarms * credits(c.alarm_B) + c.heartbeats * credits(c.heartbeat_B)
            + c.summaries * credits(c.summary_B))


def windows_for_nuisance(nuisance_per_day: float, windows_per_day: float) -> float:
    """Fused false-alarm probability per decision window that yields the
    given number of nuisance alarms per day."""
    return nuisance_per_day / windows_per_day


# ---------------------------------------------------------------------------
# 4. Resilient site edge (Section II-D)
# ---------------------------------------------------------------------------

def unavailability(mtbf_h: float, mttr_h: float) -> float:
    return mttr_h / (mtbf_h + mttr_h)


def redundant_unavailability(u: float, beta: float = 0.0) -> float:
    """Two gateways, either suffices; beta-factor common cause."""
    return beta * u + ((1 - beta) * u) ** 2


def chain_disconnected_fraction(n: int, u: float, dual_ended: bool) -> float:
    """Expected fraction of n relay nodes in a linear multi-hop chain that
    cannot reach any gateway, when each relay is independently unavailable
    with probability u. Unavailable nodes count as disconnected."""
    if not dual_ended:
        # node i (1..n, i hops from gateway) is connected iff nodes 1..i are up
        return 1 - sum((1 - u) ** i for i in range(1, n + 1)) / n
    tot = 0.0
    for i in range(1, n + 1):
        left = (1 - u) ** i              # nodes 1..i up (path to gateway A)
        right = (1 - u) ** (n - i + 1)   # nodes i..n up (path to gateway B)
        both = (1 - u) ** n              # all up
        tot += left + right - both
    return 1 - tot / n


@dataclass
class ChainDesign:
    length_m: float = 50e3
    spacing_m: float = 200.0
    alarms_per_day: int = 20
    heartbeats: int = 24

    @property
    def nodes(self) -> int:
        return int(self.length_m / self.spacing_m)

    def per_node_sbd_messages(self) -> int:
        return self.nodes * self.heartbeats + self.alarms_per_day

    def gateway_messages(self, gateways: int = 1) -> int:
        # health of all nodes fits one heartbeat: a bitmap of nodes bits
        assert math.ceil(self.nodes / 8) + 8 <= SBD_MO
        return gateways * self.heartbeats + self.alarms_per_day


# ---------------------------------------------------------------------------
# 5. One-at-a-time sensitivity analysis (Section VI-F, Table 15)
# ---------------------------------------------------------------------------

def sensitivity() -> List[Tuple[str, Tuple[float, float, float], str, Tuple[float, float, float]]]:
    """Vary one assumption at a time around the base case.

    Returns rows of (parameter, (low, base, high), output name,
    (output at low, base, high)).
    """
    rows = []

    def afford(**kw):
        node_kw = {k: v for k, v in kw.items() if k in ("soiling", "system_eff", "charge_inhibit")}
        modem = ModemEnergy(t_session_s=kw.get("t_s", 6.0))
        return max_nuisance_for_share(SolarNode(panel_W=2.0, **node_kw), modem)

    out = "Nuisance alarms/day affordable by a 2 W node (radio 10% of harvest)"
    for name, key, vals in (("SBD session time t_s (s)", "t_s", (4.0, 6.0, 25.0)),
                            ("Soiling loss s", "soiling", (0.1, 0.3, 0.5)),
                            ("System efficiency eta", "system_eff", (0.85, 0.7, 0.5)),
                            ("Harvest lost to charge inhibition at high cell temperature",
                             "charge_inhibit", (0.0, 0.2, 0.4))):
        rows.append((name, vals, out, tuple(afford(**{key: v}) for v in vals)))

    vals = (1.0, 0.8, 0.6)
    rows.append(("Per-attempt SBD session success probability", vals, out,
                 tuple(max_nuisance_with_retries(q) for q in vals)))

    node = SolarNode(panel_W=2.0)
    md = ModemEnergy()
    vals = (5.0, 20.0, 100.0)
    rows.append(("Fused nuisance alarms per day", vals,
                 "Radio energy as % of 2 W node harvest",
                 tuple(100 * radio_Wh_per_day(messages_per_day(v), md) / node.harvest_Wh_per_day()
                       for v in vals)))

    vals = (5, 11, 20)
    rows.append(("Relay hops n (u = 0.01)", vals,
                 "% nodes cut off, single-ended chain",
                 tuple(100 * chain_disconnected_fraction(n, 0.01, False) for n in vals)))
    rows.append(("Relay hops n (u = 0.01)", vals,
                 "% nodes cut off, dual-ended chain",
                 tuple(100 * chain_disconnected_fraction(n, 0.01, True) for n in vals)))

    vals = (24.0, 72.0, 168.0)
    rows.append(("Gateway MTTR (h), MTBF 50,000 h, beta 0.05", vals,
                 "Dual-gateway downtime (min/yr)",
                 tuple(redundant_unavailability(unavailability(50_000, r), 0.05) * 8760 * 60
                       for r in vals)))
    vals = (100_000.0, 50_000.0, 20_000.0)
    rows.append(("Gateway MTBF (h), MTTR 72 h, beta 0.05", vals,
                 "Dual-gateway downtime (min/yr)",
                 tuple(redundant_unavailability(unavailability(m, 72), 0.05) * 8760 * 60
                       for m in vals)))
    vals = (0.0, 0.05, 0.1)
    rows.append(("Gateway common-cause fraction beta", vals,
                 "Dual-gateway downtime (min/yr)",
                 tuple(redundant_unavailability(unavailability(50_000, 72), b) * 8760 * 60
                       for b in vals)))

    vals = (100, 250, 500)
    rows.append(("Nodes on a line at 200 m spacing", vals,
                 "SBD messages/day, modem on every node",
                 tuple(ChainDesign(length_m=n * 200.0).per_node_sbd_messages() for n in vals)))
    rows.append(("Nodes on a line at 200 m spacing", vals,
                 "SBD messages/day, two relay gateways",
                 tuple(ChainDesign(length_m=n * 200.0).gateway_messages(2) for n in vals)))

    vals = (0.1, 1.0, 10.0)
    rows.append(("Scale factor on all raw rates", vals,
                 "Smallest required reduction (highway case)",
                 tuple(cases()[2].reduction * v for v in vals)))
    return rows


# ---------------------------------------------------------------------------
# 5. Extensions: estimation precision, unequal rates, temporal correlation,
#    retries, and thermal/seasonal energy (Sections V and VI)
# ---------------------------------------------------------------------------

def beta_ci(n_all: float, n_single: float, z: float = 1.96) -> Tuple[float, float, float]:
    """Point estimate and approximate confidence interval for beta.

    N_K (all-sensor coincidences) is Poisson; N_1 is much larger and its
    relative error is neglected, so the relative half-width is z / sqrt(N_K).
    """
    b = n_all / n_single
    h = z / math.sqrt(n_all)
    return b, b * max(0.0, 1 - h), b * (1 + h)


def events_for_precision(rel_halfwidth: float, z: float = 1.96) -> int:
    """Common-cause events needed for a given relative CI half-width."""
    return math.ceil((z / rel_halfwidth) ** 2)


def days_for_beta(beta: float, fa_per_sensor_day: float, rel_halfwidth: float,
                  z: float = 1.96) -> float:
    """Observation days needed to estimate beta to the stated precision."""
    return events_for_precision(rel_halfwidth, z) / (beta * fa_per_sensor_day)


def identifiable(beta: float, p: float, K: int = 3) -> float:
    """Ratio of common-cause coincidences to chance pairwise coincidences.

    Common-cause rate per window: beta*p. Chance coincidences of any pair:
    C(K,2) p^2. The estimator is usable when this ratio is >> 1.
    """
    return beta * p / (math.comb(K, 2) * p * p)


def unequal_example(beta: float) -> Dict[str, float]:
    """Two-of-three voting with unequal marginals (0.02, 0.01, 0.005)."""
    ps = (0.02, 0.01, 0.005)
    fused = p_kofn_beta_unequal(ps, beta)
    return {"fused": fused, "vs_best": min(ps) / fused,
            "vs_mean": (sum(ps) / 3) / fused}


def regime_mixture(p: float = 1e-2, beta_calm: float = 0.05, f_storm: float = 0.05,
                   m: float = 5.0, beta_storm: float = 0.3) -> Dict[str, float]:
    """Two-regime (calm/storm) model of temporally correlated nuisance.

    Storm windows (fraction f_storm, consecutive in reality) raise the
    per-sensor rate by m and the common-cause fraction to beta_storm.
    Compares the true fused rate with a naive one computed from the
    time-averaged p and beta.
    """
    ps = min(m * p, 0.5)
    true = (1 - f_storm) * p_kofn_beta(p, beta_calm) + f_storm * p_kofn_beta(ps, beta_storm)
    pbar = (1 - f_storm) * p + f_storm * ps
    bbar = ((1 - f_storm) * p * beta_calm + f_storm * ps * beta_storm) / pbar
    naive = p_kofn_beta(pbar, bbar)
    storm_share = f_storm * p_kofn_beta(ps, beta_storm) / true
    return {"true": true, "naive_avg": naive, "ratio": true / naive,
            "storm_share": storm_share, "pbar": pbar, "reduction_true": pbar / true}


def retry_stats(q: float, t_boot: float = 10.0, t_s: float = 6.0, backoff: float = 20.0,
                p_W: float = 0.8) -> Dict[str, float]:
    """Energy and delivery latency with per-attempt success probability q.

    The modem boots once, then attempts sessions until one succeeds, waiting
    ``backoff`` seconds (modem idle, power neglected) between attempts.
    """
    attempts = 1 / q
    energy = p_W * (t_boot + t_s * attempts)
    mean_lat = t_boot + t_s * attempts + backoff * (attempts - 1)
    n95 = 1 if q >= 0.95 else math.ceil(math.log(0.05) / math.log(1 - q))
    lat95 = t_boot + n95 * t_s + (n95 - 1) * backoff
    return {"attempts": attempts, "J_per_msg": energy, "mean_latency_s": mean_lat,
            "p95_attempts": n95, "p95_latency_s": lat95}


def max_nuisance_with_retries(q: float, node: "SolarNode" = None, share: float = 0.10) -> float:
    node = node or SolarNode(panel_W=2.0)
    e = retry_stats(q)["J_per_msg"] / 3600.0
    return share * node.harvest_Wh_per_day() / e - 25


def enclosure_profile(season: str = "summer", shading_dT: float = 20.0,
                      charge_limit_C: float = 45.0, soc_rise_C: float = 25.0,
                      soc_throttle_C: float = 80.0) -> Dict[str, float]:
    """Hourly enclosure temperature from an assumed ambient cycle and solar gain.

    Ambient follows a sinusoid with its minimum at 05:00 and maximum at 15:00:
    summer 29-45 C, winter 9-22 C (author assumptions for central Arabia).
    Enclosure air = ambient + shading_dT * G/Gmax, where G is a half-sine
    from 06:00 to 18:00. Returns the fraction of daily solar energy that
    arrives while the cell is above its charge limit, the peak enclosure
    temperature, and hours when a loaded SoC would exceed its throttle point.
    """
    lo, hi = (29.0, 45.0) if season == "summer" else (9.0, 22.0)
    t = [i / 10 for i in range(240)]
    def amb(h):
        # piecewise cosine: rise 05->15, fall 15->05
        if 5 <= h <= 15:
            x = (h - 5) / 10
            return lo + (hi - lo) * (1 - math.cos(math.pi * x)) / 2
        x = ((h - 15) % 24) / 14
        return hi - (hi - lo) * (1 - math.cos(math.pi * x)) / 2
    def G(h):
        return math.sin(math.pi * (h - 6) / 12) if 6 <= h <= 18 else 0.0
    Te = [amb(h) + shading_dT * G(h) for h in t]
    Gs = [G(h) for h in t]
    blocked = sum(g for g, T in zip(Gs, Te) if T > charge_limit_C) / sum(Gs)
    throttle_h = sum(0.1 for T in Te if T + soc_rise_C > soc_throttle_C)
    return {"Te_max": max(Te), "Te_min": min(Te), "charge_blocked_frac": blocked,
            "throttle_hours": throttle_h, "mean_Te": sum(Te) / len(Te)}


def seasonal_affordability() -> Dict[str, float]:
    """Affordable nuisance alarms for a 2 W node in summer and winter.

    Sun hours: summer 7.5 h, winter 4.5 h (author assumptions bracketing the
    5.7-6.7 kWh/m2/day annual mean). Summer charge loss from the enclosure
    profile (unshaded Li-ion vs shaded LFP).
    """
    md = ModemEnergy()
    out = {}
    for label, sun, prof in (("summer_unshaded_liion", 7.5, enclosure_profile("summer", 20.0, 45.0)),
                             ("summer_shaded_lfp", 7.5, enclosure_profile("summer", 8.0, 60.0)),
                             ("winter_unshaded_liion", 4.5, enclosure_profile("winter", 20.0, 45.0))):
        node = SolarNode(panel_W=2.0, sun_hours=sun, charge_inhibit=prof["charge_blocked_frac"])
        out[label] = max_nuisance_for_share(node, md)
        out[label + "_inhibit"] = prof["charge_blocked_frac"]
    return out
