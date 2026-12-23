"""8 benchmark tables. Exact Fraction census (H=3,T=4,F=2 unless noted)
plus seeded Monte Carlo for larger prompts (labelled sim)."""
from fractions import Fraction

from bridgechainlab.core import (census, census_broken_link,
                                 census_detection, missing_distribution,
                                 simulate)


def pct(x):
    return f"{float(x) * 100:6.2f}%"


def table1_budget():
    print("== 1. Budget k (census H=3,T=4,F=2): recall / full-chain ==")
    for k in range(1, 8):
        r, sw = census(k=k)
        print(f"k={k} topk {pct(r['topk'][0])}/{pct(r['topk'][1])}  "
              f"bridge {pct(r['bridge'][0])}/{pct(r['bridge'][1])}  "
              f"oracle {pct(r['oracle'][0])}/{pct(r['oracle'][1])}  "
              f"swaps {float(sw):.3f}")


def table2_quota():
    print("\n== 2. Swap quota (census k=4) + missing-clause distribution ==")
    d = missing_distribution()
    print("missing:", {m: pct(p) for m, p in d.items()})
    for q in range(5):
        r, sw = census(k=4, quota=q)
        print(f"quota={q} bridge {pct(r['bridge'][0])}/{pct(r['bridge'][1])} "
              f"swaps {float(sw):.3f}")


def table3_protect():
    print("\n== 3. Protecting retained chain slots during swaps ==")
    for k in (3, 4, 5):
        for prot in (True, False):
            r, sw = census(k=k, protect=prot)
            print(f"k={k} protect={prot} bridge "
                  f"{pct(r['bridge'][0])}/{pct(r['bridge'][1])} "
                  f"swaps {float(sw):.3f}")


def table4_detection():
    print("\n== 4. Trace detection probability (census H=3,T=3,F=1,k=4) ==")
    for pd in (Fraction(1), Fraction(9, 10), Fraction(4, 5),
               Fraction(3, 5), Fraction(1, 2)):
        rec, full, sw = census_detection(p_detect=pd)
        print(f"p_detect={float(pd):.2f} bridge {pct(rec)}/{pct(full)} "
              f"swaps {float(sw):.3f}  (p^H={float(pd) ** 3:.3f})")


def table5_false():
    print("\n== 5. False candidates x processing order (quota=2) ==")
    for ff in (False, True):
        for pf in (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1)):
            rec, full, sw = census_detection(p_false=pf, quota=2,
                                             false_first=ff)
            print(f"false_first={ff} p_false={float(pf):.2f} "
                  f"{pct(rec)}/{pct(full)} swaps {float(sw):.3f}")


def table6_score_gap():
    print("\n== 6. Direct-score gap (census k=4): top-k and swaps needed ==")
    for label, kw in (("chain uniform", dict(chain_w=(3, 3, 3))),
                      ("chain weak (base)", dict()),
                      ("chain very weak", dict(chain_w=(9, 1, 0))),
                      ("chain strong", dict(chain_w=(0, 1, 9))),
                      ("template uniform", dict(template_w=(3, 3, 3))),
                      ("template very strong", dict(template_w=(0, 1, 9)))):
        r, sw = census(k=4, **kw)
        print(f"{label:22s} topk {pct(r['topk'][0])}/{pct(r['topk'][1])} "
              f"swaps {float(sw):.3f}")


def table7_broken():
    print("\n== 7. Broken link position (census H=4,T=3,F=2,k=5) ==")
    for direction in ("back", "fwd"):
        for b in (None, 0, 1, 2, 3):
            rec, full = census_broken_link(break_at=b, direction=direction)
            print(f"{direction} break_at={b} bridge {pct(rec)}/{pct(full)}")


def table8_sim():
    print("\n== 8. Larger prompts (sim, seed 7, 4000 trials, T=40,F=55) ==")
    for H in (2, 3, 5, 8):
        r = simulate(H=H, k=16)
        print(f"H={H} topk {r['topk'][0]:.4f}/{r['topk'][1]:.4f} "
              f"bridge {r['bridge'][0]:.4f}/{r['bridge'][1]:.4f} "
              f"swaps {r['bridge'][2]:.2f}")
    for q in (0, 1, 2, 3, 99):
        r = simulate(H=5, k=16, quota=q)
        print(f"H=5 quota={q} bridge {r['bridge'][0]:.4f}/{r['bridge'][1]:.4f} "
              f"swaps {r['bridge'][2]:.2f}")
    for k in (8, 16, 32, 48):
        r = simulate(H=5, k=k)
        print(f"H=5 k={k} topk {r['topk'][0]:.4f}/{r['topk'][1]:.4f} "
              f"bridge swaps {r['bridge'][2]:.2f}")


if __name__ == "__main__":
    table1_budget()
    table2_quota()
    table3_protect()
    table4_detection()
    table5_false()
    table6_score_gap()
    table7_broken()
    table8_sim()
