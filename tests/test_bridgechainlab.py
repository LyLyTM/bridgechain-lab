import unittest
from fractions import Fraction

from bridgechainlab.core import (bridge, census, census_broken_link,
                                 census_detection, metrics,
                                 missing_distribution, simulate, topk)


class TestTopkBridge(unittest.TestCase):
    def test_topk_ties_low_index(self):
        self.assertEqual(topk([2, 2, 2, 0], 2), frozenset({0, 1}))

    def test_bridge_swaps_in_missing_chain(self):
        scores = [0, 0, 2, 2, 2]  # chain 0,1 weak; templates strong
        ret, sw = bridge(scores, (0, 1), k=3, quota=99)
        self.assertTrue({0, 1} <= ret)
        self.assertEqual(sw, 2)
        self.assertEqual(len(ret), 3)

    def test_quota_limits_swaps(self):
        scores = [0, 0, 0, 2, 2, 2]
        ret, sw = bridge(scores, (0, 1, 2), k=3, quota=1)
        self.assertEqual(sw, 1)
        self.assertEqual(metrics(ret, (0, 1, 2))[0], Fraction(1, 3))

    def test_unprotected_swap_evicts_chain(self):
        # chain clause 0 retained with score 0; swapping in clause 1
        # without protection evicts clause 0 (lowest score retained)
        scores = [0, 0, 2, 2]
        ret_p, _ = bridge(scores, (0, 1), k=3, quota=99, protect=True)
        ret_u, _ = bridge(scores, (0, 1), k=3, quota=99, protect=False)
        self.assertEqual(metrics(ret_p, (0, 1)), (Fraction(1), 1))
        self.assertLess(metrics(ret_u, (0, 1))[0], 1)

    def test_budget_below_chain_never_full(self):
        ret, _ = bridge([0, 0, 0, 2], (0, 1, 2), k=2, quota=99)
        self.assertEqual(metrics(ret, (0, 1, 2)), (Fraction(2, 3), 0))

    def test_false_first_wastes_quota(self):
        scores = [0, 0, 2, 2, 2, 1]  # false candidate 5 not retained
        ret_after, _ = bridge(scores, (0, 1), k=3, quota=2,
                              false_candidates=(5,))
        ret_first, _ = bridge(scores, (0, 1), k=3, quota=2,
                              false_candidates=(5,), false_first=True)
        self.assertEqual(metrics(ret_after, (0, 1))[1], 1)
        self.assertEqual(metrics(ret_first, (0, 1))[1], 0)


class TestCensus(unittest.TestCase):
    def test_bridge_perfect_when_budget_covers_chain(self):
        r, sw = census(k=4)
        self.assertEqual(r["bridge"], (Fraction(1), Fraction(1)))
        self.assertEqual(r["oracle"], (Fraction(1), Fraction(1)))
        self.assertLess(r["topk"][1], Fraction(2, 100))  # ~1.24%
        self.assertGreater(sw, 2)

    def test_bridge_equals_oracle_below_chain_budget(self):
        r, _ = census(k=2)
        self.assertEqual(r["bridge"], r["oracle"])
        self.assertEqual(r["bridge"][0], Fraction(2, 3))
        self.assertEqual(r["bridge"][1], Fraction(0))

    def test_recall_masks_full_chain_failure(self):
        r, _ = census(k=7)  # generous budget, still weak direct scores
        self.assertGreater(r["topk"][0], Fraction(7, 10))
        self.assertLess(r["topk"][1], Fraction(4, 10))

    def test_quota_curve(self):
        fulls = [census(k=4, quota=q)[0]["bridge"][1] for q in range(4)]
        self.assertEqual(fulls, sorted(fulls))
        self.assertLess(fulls[1], Fraction(1, 5))    # quota 1: ~18%
        self.assertEqual(fulls[3], Fraction(1))

    def test_missing_distribution_sums_to_one(self):
        d = missing_distribution()
        self.assertEqual(sum(d.values()), Fraction(1))
        # quota q full-chain rate = P(missing <= q) under perfect tracing
        r, _ = census(k=4, quota=2)
        self.assertEqual(r["bridge"][1], d[0] + d[1] + d[2])

    def test_protection_is_decisive(self):
        rp, _ = census(k=4, protect=True)
        ru, _ = census(k=4, protect=False)
        self.assertEqual(rp["bridge"][1], Fraction(1))
        self.assertLess(ru["bridge"][1], Fraction(1, 10))  # ~8.11%

    def test_stronger_chain_scores_need_fewer_swaps(self):
        _, sw_weak = census(k=4, chain_w=(9, 1, 0))
        _, sw_strong = census(k=4, chain_w=(0, 1, 9))
        self.assertGreater(sw_weak, sw_strong)


class TestNoiseAndBreaks(unittest.TestCase):
    def test_detection_probability_caps_full_chain(self):
        rec1, full1, _ = census_detection(p_detect=Fraction(1))
        rec8, full8, _ = census_detection(p_detect=Fraction(4, 5))
        self.assertEqual(full1, Fraction(1))
        self.assertLess(full8, Fraction(3, 4))        # ~69.29%
        self.assertGreater(full8, Fraction(4, 5) ** 3)  # top-k already helps

    def test_false_candidates_only_cost_swaps_if_processed_last(self):
        rec0, full0, sw0 = census_detection(p_false=Fraction(0), quota=2)
        rec1, full1, sw1 = census_detection(p_false=Fraction(1), quota=2)
        self.assertEqual((rec0, full0), (rec1, full1))
        self.assertGreater(sw1, sw0)

    def test_false_first_harms_under_quota(self):
        _, full_last, _ = census_detection(p_false=Fraction(1), quota=2)
        _, full_first, _ = census_detection(p_false=Fraction(1), quota=2,
                                            false_first=True)
        self.assertLess(full_first, full_last)

    def test_broken_link_position(self):
        rec_none, full_none = census_broken_link(break_at=None)
        rec_tail, full_tail = census_broken_link(break_at=3, direction="back")
        rec_head, full_head = census_broken_link(break_at=0, direction="back")
        self.assertEqual(full_none, Fraction(1))
        self.assertLess(full_tail, Fraction(2, 100))   # break next to anchor
        self.assertGreater(full_head, full_tail)       # far break hurts less
        self.assertLess(rec_tail, rec_head)


class TestSimulate(unittest.TestCase):
    def test_sim_topk_full_chain_vanishes_with_hops(self):
        r5 = simulate(H=5, k=16, trials=2000)
        self.assertLess(r5["topk"][1], 0.01)
        self.assertEqual(r5["bridge"][1], 1.0)
        self.assertGreater(r5["bridge"][2], 4.0)  # ~4.43 swaps of 5

    def test_sim_quota_starves_full_chain(self):
        r = simulate(H=5, k=16, quota=3, trials=2000)
        self.assertGreater(r["bridge"][0], 0.65)   # recall ~71%
        self.assertLess(r["bridge"][1], 0.2)       # full only ~10%

    def test_sim_seeded_reproducible(self):
        a = simulate(H=3, k=8, trials=500, seed=3)
        b = simulate(H=3, k=8, trials=500, seed=3)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
