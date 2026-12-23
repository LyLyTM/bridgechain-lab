"""BridgeChain toy lab: bridge-evidence recovery under a constant KV budget.

Self-defined model inspired only by the abstract of arXiv:2612.36074.
A prompt holds H chain clauses (all needed for an H-hop answer), T template
clauses (diffuse, high direct attention, useless) and F filler clauses.
Each clause gets a discrete direct-attention score from the question.
A compressor keeps k slots. Strategies: direct top-k; bridge tracing that
identifies chain clauses through entity links and swaps them in one-to-one
for low-score retained slots under a swap quota; oracle upper bound.
Exact Fraction census over score assignments for small instances; seeded
Monte Carlo (labelled float) for larger ones.
"""
from fractions import Fraction
from itertools import product
import random

# score distributions over {0,1,2} as exact weights (unnormalised)
CHAIN_W = (5, 3, 1)      # weak direct attention: bridge evidence
TEMPLATE_W = (1, 3, 5)   # diffuse template interference: strong direct
FILLER_W = (3, 3, 3)


def _dist(weights):
    tot = sum(weights)
    return tuple(Fraction(w, tot) for w in weights)


def topk(scores, k):
    """Indices of k highest scores; ties broken by lower index."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return frozenset(order[:k])


def bridge(scores, chain, k, quota, protect=True, detected=None,
           false_candidates=(), false_first=False):
    """Start from top-k, swap in detected missing chain clauses.

    Candidates are processed in chain order, then false candidates.
    Victims are the lowest-score retained slots; with protect=True retained
    chain clauses are never evicted, without it the swap can evict chain
    evidence that was already retained. At most `quota` swaps.
    Returns (retained frozenset, swaps used).
    """
    retained = set(topk(scores, k))
    if detected is None:
        detected = set(chain)
    true_c = [c for c in chain if c in detected and c not in retained]
    false_c = [c for c in false_candidates if c not in retained]
    cand = false_c + true_c if false_first else true_c + false_c
    swaps = 0
    for c in cand:
        if swaps >= quota:
            break
        victims = [i for i in retained
                   if not (protect and i in set(chain))]
        if not victims:
            break
        victim = min(victims, key=lambda i: (scores[i], -i))
        if victim == c:
            continue
        retained.discard(victim)
        retained.add(c)
        swaps += 1
    return frozenset(retained), swaps


def metrics(retained, chain):
    """(chain recall Fraction, full-chain success 0/1)."""
    got = sum(1 for c in chain if c in retained)
    return Fraction(got, len(chain)), int(got == len(chain))


def census(H=3, T=4, F=2, k=4, quota=99, protect=True,
           chain_w=CHAIN_W, template_w=TEMPLATE_W, filler_w=FILLER_W):
    """Exact census over all score assignments in {0,1,2}^(H+T+F).

    Returns dict strategy -> (mean recall, full-chain rate) as Fractions,
    plus mean swaps for bridge. Chain clauses are indices 0..H-1.
    """
    n = H + T + F
    chain = tuple(range(H))
    ws = [chain_w]*H + [template_w]*T + [filler_w]*F
    total = 1
    for w in ws: total *= sum(w)
    acc = {s: [Fraction(0), Fraction(0)] for s in ("topk", "bridge", "oracle")}
    swaps_acc = Fraction(0)
    for scores in product(range(3), repeat=n):
        wi = 1
        for i, s in enumerate(scores):
            wi *= ws[i][s]
        if wi == 0:
            continue
        p = Fraction(wi, total)
        r_top = topk(scores, k)
        r_br, sw = bridge(scores, chain, k, quota, protect)
        # oracle: keep as many chain clauses as budget allows
        oracle_got = min(k, H)
        for name, ret in (("topk", r_top), ("bridge", r_br)):
            rec, full = metrics(ret, chain)
            acc[name][0] += p * rec
            acc[name][1] += p * full
        acc["oracle"][0] += p * Fraction(oracle_got, H)
        acc["oracle"][1] += p * int(oracle_got == H)
        swaps_acc += p * sw
    return {s: (v[0], v[1]) for s, v in acc.items()}, swaps_acc


def _weighted_scores(H, T, F, chain_w=CHAIN_W, template_w=TEMPLATE_W,
                     filler_w=FILLER_W):
    """Yield (scores, integer weight, total weight) over {0,1,2}^(H+T+F)."""
    ws = [chain_w]*H + [template_w]*T + [filler_w]*F
    total = 1
    for w in ws:
        total *= sum(w)
    for scores in product(range(3), repeat=H+T+F):
        wi = 1
        for i, s in enumerate(scores):
            wi *= ws[i][s]
            if wi == 0:
                break
        if wi:
            yield scores, wi, total


def census_detection(H=3, T=3, F=1, k=4, quota=99, p_detect=Fraction(1),
                     p_false=Fraction(0), false_first=False):
    """Exact census adding trace noise: each chain clause is detected with
    probability p_detect, each template clause is a false candidate with
    probability p_false (processed after true candidates)."""
    chain = tuple(range(H))
    det_subsets = []
    for mask in range(1 << H):
        pd = Fraction(1)
        detected = set()
        for j in range(H):
            if mask >> j & 1:
                pd *= p_detect; detected.add(j)
            else:
                pd *= (1 - p_detect)
        if pd:
            det_subsets.append((detected, pd))
    false_subsets = []
    for mask in range(1 << T):
        pf = Fraction(1)
        false_c = []
        for j in range(T):
            if mask >> j & 1:
                pf *= p_false; false_c.append(H + j)
            else:
                pf *= (1 - p_false)
        if pf:
            false_subsets.append((false_c, pf))
    rec_acc = full_acc = swaps_acc = Fraction(0)
    for scores, wi, total in _weighted_scores(H, T, F):
        p = Fraction(wi, total)
        for detected, pd in det_subsets:
            for false_c, pf in false_subsets:
                ret, sw = bridge(scores, chain, k, quota, True,
                                 detected, false_c, false_first)
                rec, full = metrics(ret, chain)
                w = p * pd * pf
                rec_acc += w * rec
                full_acc += w * full
                swaps_acc += w * sw
    return rec_acc, full_acc, swaps_acc


def census_broken_link(H=4, T=3, F=2, k=5, break_at=None, direction="back"):
    """Exact census where tracing from the anchor stops at a broken link.

    Chain clauses 0..H-1; anchor at the tail. Tracing backward reaches
    clauses above break_at; forward tracing reaches clauses below it.
    The broken clause itself is unreachable from either side in this model.
    Only reachable missing clauses can be swapped in (unlimited quota).
    """
    if break_at is None:
        reachable = set(range(H))
    elif direction == "back":
        reachable = set(range(break_at + 1, H))
    else:
        reachable = set(range(0, break_at))
    chain = tuple(range(H))
    rec_acc = full_acc = Fraction(0)
    for scores, wi, total in _weighted_scores(H, T, F):
        p = Fraction(wi, total)
        ret, _ = bridge(scores, chain, k, 99, True, reachable)
        rec, full = metrics(ret, chain)
        rec_acc += p * rec
        full_acc += p * full
    return rec_acc, full_acc


def simulate(H=5, T=40, F=55, k=16, quota=99, protect=True, trials=4000,
             seed=7, chain_w=CHAIN_W, template_w=TEMPLATE_W,
             filler_w=FILLER_W, p_detect=1.0, p_false=0.0):
    """Seeded Monte Carlo (float) for larger prompts. Returns dict of
    strategy -> (mean recall, full-chain rate, mean swaps)."""
    rng = random.Random(seed)
    chain = tuple(range(H))

    def draw(w):
        return rng.choices((0, 1, 2), weights=w)[0]

    agg = {s: [0.0, 0.0, 0.0] for s in ("topk", "bridge")}
    for _ in range(trials):
        scores = ([draw(chain_w) for _ in range(H)]
                  + [draw(template_w) for _ in range(T)]
                  + [draw(filler_w) for _ in range(F)])
        detected = {j for j in range(H) if rng.random() < p_detect}
        false_c = [H + j for j in range(T) if rng.random() < p_false]
        r_top = topk(scores, k)
        r_br, sw = bridge(scores, chain, k, quota, protect, detected, false_c)
        for name, ret, s in (("topk", r_top, 0), ("bridge", r_br, sw)):
            rec, full = metrics(ret, chain)
            agg[name][0] += float(rec)
            agg[name][1] += full
            agg[name][2] += s
    return {s: tuple(v / trials for v in vals) for s, vals in agg.items()}


def missing_distribution(H=3, T=4, F=2, k=4):
    """Exact distribution of how many chain clauses top-k misses: the
    minimum swap quota needed for full recovery."""
    out = {m: Fraction(0) for m in range(H + 1)}
    for scores, wi, total in _weighted_scores(H, T, F):
        kept = sum(1 for c in range(H) if c in topk(scores, k))
        out[H - kept] += Fraction(wi, total)
    return out
