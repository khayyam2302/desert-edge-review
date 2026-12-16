"""Print every number used in the revised manuscript."""
from . import models as m


def main() -> None:
    print("== Fusion (Section V-C) ==")
    p = 1e-2
    ind = m.p_kofn_independent(p)
    print(f"2-of-3 independent, p=1e-2: {ind:.3e}  reduction {p/ind:.1f}x")
    for b in (0.05, 0.2):
        v = m.p_kofn_beta(p, b)
        print(f"2-of-3 beta={b}: {v:.3e}  reduction {p/v:.1f}x")
    print("Subset (pairwise) common-cause scenarios, p=1e-2, beta=0.2:")
    for name, v in m.scenario_table(p, 0.2):
        print(f"  {name:55s} {v:.3e}  reduction {p/v:6.1f}x")
    print("Same, beta=0.05:")
    for name, v in m.scenario_table(p, 0.05):
        print(f"  {name:55s} {v:.3e}  reduction {p/v:6.1f}x")
    for d in (0.9, 0.8, 0.4):
        print(f"2-of-3 detection d={d}: independent {m.detection_2of3(d):.3f}, "
              f"half of threats jointly detected {m.detection_2of3_correlated(d, 0.5):.3f}")

    for d in (0.9, 0.8, 0.4):
        print(f"d={d}: 3-of-4 detection {4*d**3*(1-d)+d**4:.3f}, cross-cluster detection {(1-(1-d)**2)**2:.3f}")
    print("\n== Data budget (Section VI) ==")
    for c in m.cases():
        print(f"{c.name:22s} raw {c.raw_Bpd:.2e} B/d  feat {c.feat_Bpd:.2e}  dec {c.dec_Bpd:.2e}  "
              f"uplink {c.uplink_Bpd:.0f} B/d  msgs {c.messages}  reduction {c.reduction:.2e}  "
              f"credits/day {m.credits_per_day(c)}")
        print(f"{'':22s} reduction with raw/10 and uplink*10: {c.reduction/100:.2e}")
    print(f"DAS raw rate: {m.das_rate()/1e6:.0f} MB/s")
    print(f"20 kB model update: {m.model_update_messages()} MT messages of {m.SBD_MT} B")

    print("\n== Energy (Section VI-B) ==")
    for ts in (6.0, 25.0):
        mod = m.ModemEnergy(t_session_s=ts)
        print(f"session {ts:4.0f} s: {mod.joules_per_message:.1f} J/message")
    mod = m.ModemEnergy()
    print(f"standby (modem left on): {mod.standby_Wh_per_day():.2f} Wh/day = "
          f"{mod.standby_Wh_per_day()*3600/mod.joules_per_message:.0f} messages at 6 s")
    for panel in (2.0, 10.0):
        node = m.SolarNode(panel_W=panel)
        print(f"{panel:.0f} W node harvest {node.harvest_Wh_per_day():.1f} Wh/day")
        for ts in (6.0, 25.0):
            md = m.ModemEnergy(t_session_s=ts)
            print(f"   nuisance alarms/day for radio = 10% of harvest (session {ts:.0f} s): "
                  f"{m.max_nuisance_for_share(node, md):.0f}")
    for c in m.cases():
        for ts in (6.0, 25.0):
            md = m.ModemEnergy(t_session_s=ts)
            print(f"  {c.name:22s} {c.messages:3d} msgs, session {ts:.0f} s: "
                  f"{m.radio_Wh_per_day(c.messages, md):.3f} Wh/day")
    w = 500 * m.DAY
    print(f"pipeline fused P_FA per zone-window for 20 nuisance/day: {m.windows_for_nuisance(20, w):.1e}")
    print(f"pipeline fused P_FA per zone-window for 1000 nuisance/day: {m.windows_for_nuisance(1000, w):.1e}")

    print("\n== Resilient site edge (Section II-D) ==")
    u = m.unavailability(50_000, 72)
    print(f"single gateway U={u:.2e}  downtime {u*8760:.1f} h/yr")
    for b in (0.0, 0.05, 0.1):
        r = m.redundant_unavailability(u, b)
        print(f"dual gateway beta={b}: U={r:.2e}  downtime {r*8760*60:.1f} min/yr")
    ch = m.ChainDesign()
    print(f"chain: {ch.nodes} nodes; per-node SBD msgs/day {ch.per_node_sbd_messages()}; "
          f"one gateway {ch.gateway_messages(1)}; two gateways {ch.gateway_messages(2)}")
    for n in (11,):
        for uu in (0.01,):
            print(f"chain n={n} u={uu}: single-ended disconnected "
                  f"{m.chain_disconnected_fraction(n, uu, False):.3f}, dual-ended "
                  f"{m.chain_disconnected_fraction(n, uu, True):.4f}")


def print_sensitivity() -> None:
    print("\n== Sensitivity (one at a time) ==")
    for name, vals, out, res in m.sensitivity():
        print(f"{name:60s} {vals} -> {out}: " + ", ".join(f"{x:.3g}" for x in res))


if __name__ == "__main__":
    main()
    print_sensitivity()


def print_extensions() -> None:
    print("\n== Estimation precision, unequal rates, temporal correlation ==")
    for r in (0.3, 0.1):
        print(f"events for +/-{r:.0%}: {m.events_for_precision(r)}; days at beta 0.05 / 0.2 "
              f"(20 FA/sensor/day): {m.days_for_beta(0.05, 20, r):.0f} / {m.days_for_beta(0.2, 20, r):.0f}")
    print("identifiability ratio (beta 0.05): p=1e-2:", round(m.identifiable(0.05, 1e-2), 2),
          " p=20/86400:", round(m.identifiable(0.05, 20 / 86400), 1))
    for b in (0.0, 0.05, 0.2):
        print("unequal (0.02,0.01,0.005), beta", b, {k: round(v, 5) for k, v in m.unequal_example(b).items()})
    for mm in (5, 10):
        print("regime mixture m =", mm, {k: round(v, 5) for k, v in m.regime_mixture(m=mm).items()})
    print("\n== Retries ==")
    for q in (1.0, 0.95, 0.8, 0.6):
        print(q, {k: round(v, 2) for k, v in m.retry_stats(q).items()},
              "affordable:", round(m.max_nuisance_with_retries(q)))
    print("\n== Thermal and seasonal ==")
    for se in ("summer", "winter"):
        for dT, lim in ((20.0, 45.0), (8.0, 45.0), (20.0, 60.0), (8.0, 60.0)):
            print(se, dT, lim, {k: round(v, 2) for k, v in m.enclosure_profile(se, dT, lim).items()})
    print({k: round(v, 2) for k, v in m.seasonal_affordability().items()})


if __name__ == "__main__":
    print_extensions()
