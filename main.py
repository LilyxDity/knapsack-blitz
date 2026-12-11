"""Exact 0/1 knapsack solver for the make.fun Knapsack Blitz bounty.

Reads one batch file from /input/<id>.in (T cases; per case N W then
N lines of weight value) and writes one optimal value per line to
/output/<id>.out.  Standard library only, deterministic, no clock or
randomness anywhere in the solving path.

Every contest case meets at least one of four bounds (n*W <= 2e6,
n*total_value <= 2e6, n <= 30, or everything fits), and the dispatch
below picks the method that is fast under the bound a case meets:

  1. everything fits            -> the total value
  2. weight-class pruning        -> for one weight w at most W//w items
                                    can be taken; keep the best values
  3. duplicate bundling          -> binary splitting of equal (w, v)
  4. branch and bound            -> exact LP (fractional) bound over an
                                    exactly sorted efficiency order;
                                    solves most cases outright
  5. core reduction              -> reduced-cost fixing against the LP
                                    bound (integer arithmetic), then the
                                    small remaining core is solved exactly
  6. packed SWAR capacity DP     -> one bigint holds every capacity's
                                    best value in narrow fields, maxed
                                    field-wise with a guard-bit trick
  7. SWAR value DP               -> min weight per value, same trick
  8. meet in the middle          -> packed subsets for n <= 30
  9. Pareto frontier DP          -> exact fallback for anything left

Methods 4-9 are all exact; the order is purely about speed, tuned on
the public practice test and on synthetic cases shaped like the
hidden ones (large-N small-W, correlated v = w + const, n = 30 with
huge weights, small values with huge weights).
"""

import os
from bisect import bisect_right

# ----------------------------------------------------------------------
# exact efficiency ordering
# ----------------------------------------------------------------------

def sort_by_efficiency(items):
    """Sort (w, v) pairs by v/w descending, exactly.

    A float pre-sort lands almost every item correctly; adjacent-swap
    passes with cross-multiplication then make the order provably
    exact (the LP bound is only a valid upper bound in exact order).
    If float ties ever need many passes, fall back to Fraction keys.
    """
    items = sorted(items, key=lambda wv: wv[1] / wv[0], reverse=True)
    n = len(items)
    for _ in range(24):
        changed = False
        for i in range(n - 1):
            w1, v1 = items[i]
            w2, v2 = items[i + 1]
            if v1 * w2 < v2 * w1:
                items[i], items[i + 1] = items[i + 1], items[i]
                changed = True
        if not changed:
            return items
    from fractions import Fraction

    return sorted(items, key=lambda wv: Fraction(wv[1], wv[0]), reverse=True)


def _prefix(items):
    pref_w = [0] * (len(items) + 1)
    pref_v = [0] * (len(items) + 1)
    for i, (w, v) in enumerate(items):
        pref_w[i + 1] = pref_w[i] + w
        pref_v[i + 1] = pref_v[i] + v
    return pref_w, pref_v


# ----------------------------------------------------------------------
# branch and bound with the LP (fractional knapsack) bound
# ----------------------------------------------------------------------

def branch_and_bound(items, W, node_budget):
    """Exact DFS branch and bound.  Returns the optimum, or None if
    the node budget runs out (the caller then tries another method)."""
    items = sort_by_efficiency(items)
    n = len(items)
    ws = [w for w, _ in items]
    vs = [v for _, v in items]
    pref_w, pref_v = _prefix(items)
    br = bisect_right

    # Greedy incumbent in efficiency order, plus the best single item.
    best = 0
    cap = W
    val = 0
    for i in range(n):
        if ws[i] <= cap:
            cap -= ws[i]
            val += vs[i]
        if vs[i] > best:
            best = vs[i]
    if val > best:
        best = val

    def bound_of(idx, cap, val):
        # LP bound: whole items from idx that fit, then a fraction of
        # the break item.  All integer arithmetic.
        j = br(pref_w, pref_w[idx] + cap, idx, n + 1) - 1
        bound = val + (pref_v[j] - pref_v[idx])
        rem = cap - (pref_w[j] - pref_w[idx])
        if j < n and rem > 0:
            bound += (rem * vs[j]) // ws[j]
        return bound

    nodes = 0
    stack = [(0, W, 0)]
    pop = stack.pop
    push = stack.append
    while stack:
        idx, cap, val = pop()
        nodes += 1
        if nodes > node_budget:
            return None
        if val > best:
            best = val
        if idx >= n:
            continue
        if bound_of(idx, cap, val) <= best:
            continue
        push((idx + 1, cap, val))  # exclude, explored second
        if ws[idx] <= cap:
            push((idx + 1, cap - ws[idx], val + vs[idx]))  # include first
        # Gap check: sample the open stack's bounds.  A wide sampled
        # gap means the true open gap is at least as wide, so the LP
        # bound is too weak to prove optimality here and the packed
        # DP should take over; a hair-wide gap means this search is
        # about to finish and should run on.
        if nodes % 1200 == 0 and stack:
            open_bound = 0
            for i2, c2, v2 in stack[:64] + stack[-64:]:
                bb = bound_of(i2, c2, v2)
                if bb > open_bound:
                    open_bound = bb
            if open_bound - best > max(8, best // 5000):
                return None
    return best


# ----------------------------------------------------------------------
# core reduction (reduced-cost fixing against the LP bound)
# ----------------------------------------------------------------------

def core_reduction(items, W):
    """Fix every item whose LP reduced-cost penalty proves it cannot
    be flipped in a better-than-incumbent solution, then solve the
    remaining core exactly.  Returns None when the core is not
    smaller than the whole problem.

    With break item b, lambda = v_b / w_b and LP bound
    ub = pref_v[b] + (W - pref_w[b]) * lambda, an item i < b forced
    out loses (v_i - lambda * w_i) against ub, and an item i > b
    forced in loses (lambda * w_i - v_i).  If ub - penalty < lb + 1
    no optimal solution flips the item (a flip can still tie lb, so
    the answer is floored at lb).  Multiplying through by w_b keeps
    every comparison in exact integer arithmetic.
    """
    items = sort_by_efficiency(items)
    n = len(items)
    pref_w, pref_v = _prefix(items)
    if pref_w[n] <= W:
        return pref_v[n]
    b = bisect_right(pref_w, W, 0, n + 1) - 1
    wb, vb = items[b]

    def greedy(skip=-1, force_first=-1):
        cap = W
        val = 0
        if force_first >= 0:
            w, v = items[force_first]
            if w <= cap:
                cap -= w
                val += v
        for i in range(n):
            if i == skip or i == force_first:
                continue
            w, v = items[i]
            if w <= cap:
                cap -= w
                val += v
        return val

    lb = max(greedy(), greedy(skip=b), greedy(force_first=b))
    # D = (ub - lb - 1) * wb, kept integral.
    D = (pref_v[b] - lb - 1) * wb + (W - pref_w[b]) * vb
    if D < 0:
        return lb  # floor(ub) == lb: the incumbent is optimal

    fixed_w = 0
    fixed_v = 0
    core = []
    for i, (w, v) in enumerate(items):
        if i < b:
            if D - (v * wb - vb * w) < 0:
                fixed_w += w
                fixed_v += v
                continue
        elif i > b:
            if D - (vb * w - v * wb) < 0:
                continue
        core.append((w, v))
    if len(core) >= n:
        return None
    core_cap = W - fixed_w
    if core_cap < 0:
        return None
    if not core:
        return max(lb, fixed_v)
    return max(lb, fixed_v + solve_exact(core, core_cap))


# ----------------------------------------------------------------------
# packed SWAR dynamic programs
# ----------------------------------------------------------------------

def swar_capacity(items, W, total_v):
    """DP over capacities packed into one bigint.

    Field c holds the best value using capacity exactly c.  The field
    width is just wide enough for total_v plus a guard bit, so the
    packed int stays narrow; each item shifts the whole table by w
    fields, adds v to every field, and takes the field-wise max via
    the guard-bit borrow trick: (P | guard) - cand sets the guard
    bit exactly in fields where P >= cand.
    """
    f = total_v.bit_length() + 1
    nf = W + 1
    ones = ((1 << (f * nf)) - 1) // ((1 << f) - 1)
    guard = ones << (f - 1)
    field_fill = (1 << f) - 1
    full = ones * field_fill
    P = 0
    for w, v in items:
        if w > W:
            continue
        sh = w * f
        cand = ((P << sh) + v * ones) & full & ~((1 << sh) - 1)
        d = (P | guard) - cand
        m = ((d & guard) >> (f - 1)) * field_fill
        P = (P & m) | (cand & ~m)
    return (P >> (W * f)) & field_fill


def swar_value(items, W, total_v):
    """DP over values packed into narrow fields: field v holds the
    minimum weight achieving value v (INF = unreachable).  The
    field-wise min uses the same guard-bit borrow trick, mirrored.

    Field width is the smallest byte-aligned width whose guard bit
    clears twice the capacity, so INF + w can never carry into the
    next field and a stored weight above W stays distinguishable
    from INF; byte alignment keeps the final field scan a plain
    array read.
    """
    # INF = W + 1: stored weights never exceed it (a candidate above
    # W + 1 never beats a stored weight at most W + 1), so a
    # candidate is at most 2W + 1 and the field width only has to
    # keep 2W + 1 clear of the guard bit.
    if W < (1 << 14):
        f, code = 16, "H"
    elif W < (1 << 30):
        f, code = 32, "I"
    else:
        f, code = 64, "Q"
    field_fill = (1 << f) - 1
    inf = W + 1
    nf = total_v + 1
    ones = ((1 << (f * nf)) - 1) // field_fill
    guard = ones << (f - 1)
    full = ones * field_fill
    inf_packed = inf * ones
    P = inf_packed & ~field_fill  # value 0 at weight 0
    cur_max = 0
    for w, v in items:
        if w > W or not v:
            continue
        sh = v * f
        cand = ((P << sh) + w * ones) & full
        low = (1 << sh) - 1
        cand = (cand & ~low) | (inf_packed & low)
        hi = cur_max + v
        if hi < total_v:
            keep = (1 << ((hi + 1) * f)) - 1
            cand = (cand & keep) | (inf_packed & ~keep)
        d = (P | guard) - cand
        m = ((d & guard) >> (f - 1)) * field_fill
        P = (cand & m) | (P & ~m)
        cur_max = hi
    from array import array

    fields = array(code)
    fields.frombytes(P.to_bytes(nf * (f // 8), "little"))
    ans = total_v
    while ans > 0 and fields[ans] > W:
        ans -= 1
    return ans


# ----------------------------------------------------------------------
# meet in the middle (n <= 30)
# ----------------------------------------------------------------------

def meet_in_middle(items, W):
    """Split, enumerate packed subsets (weight << SH | value), prune
    the right half to its Pareto frontier, then binary-search the
    best partner for every left subset.  SH adapts to the value sum
    so bundled items with large values cannot overflow the packing.
    """
    n = len(items)
    half = n // 2
    total_v = 0
    for _, v in items:
        total_v += v
    SH = max(1, total_v.bit_length())
    MASK = (1 << SH) - 1

    def subsets(part):
        res = [0]
        for w, v in part:
            pk = (w << SH) | v
            res += [x + pk for x in res if (x >> SH) + w <= W]
        return res

    right = subsets(items[half:])
    right.sort()
    rw = []
    rv = []
    best = -1
    for x in right:
        v = x & MASK
        if v > best:
            rw.append(x >> SH)
            rv.append(v)
            best = v
    ans = 0
    br = bisect_right
    for x in subsets(items[:half]):
        i = br(rw, W - (x >> SH)) - 1
        cand = (x & MASK) + rv[i]
        if cand > ans:
            ans = cand
    return ans


# ----------------------------------------------------------------------
# Pareto frontier DP (exact fallback)
# ----------------------------------------------------------------------

def pareto_dp(items, W):
    """Keep the nondominated (weight, value) frontier, merged item by
    item.  Exact for any case; used only when no cheaper method's
    cost bound applies."""
    fw = [0]
    fv = [0]
    for w, v in items:
        if w > W:
            continue
        # candidate frontier: current frontier shifted by this item
        cw = []
        cv = []
        for i in range(len(fw)):
            nw = fw[i] + w
            if nw <= W:
                cw.append(nw)
                cv.append(fv[i] + v)
        # merge the two weight-sorted lists, dropping dominated points
        mw = []
        mv = []
        i = j = 0
        nf, nc = len(fw), len(cw)
        best_v = -1
        while i < nf or j < nc:
            if j >= nc or (i < nf and fw[i] <= cw[j]):
                wgt, val = fw[i], fv[i]
                i += 1
            else:
                wgt, val = cw[j], cv[j]
                j += 1
            if val > best_v:
                mw.append(wgt)
                mv.append(val)
                best_v = val
        fw, fv = mw, mv
    return fv[-1]


# ----------------------------------------------------------------------
# dispatch
# ----------------------------------------------------------------------

def solve_exact(items, W):
    """Exact solve for a reduced problem (a core, or a fallback):
    branch and bound, then the cheaper of the two SWAR DPs when its
    cost bound applies, then meet-in-the-middle / Pareto."""
    n = len(items)
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    ans = branch_and_bound(items, W, 30000)
    if ans is not None:
        return ans
    if n <= 30:
        return meet_in_middle(items, W)
    cost_cap = n * (W + 1)
    cost_val = n * (total_v + 1)
    if cost_cap <= cost_val and cost_cap <= 3_000_000:
        return swar_capacity(items, W, total_v)
    if cost_val <= 3_000_000:
        return swar_value(items, W, total_v)
    if cost_cap <= 3_000_000:
        return swar_capacity(items, W, total_v)
    return pareto_dp(items, W)


def solve_case(items, W):
    n = len(items)
    if n == 0 or W == 0:
        return 0
    # One pass for the totals; when weight-class pruning may apply
    # (large n, modest W) the same pass fills per-weight buckets.
    prune = n > 1000 and W < 10_000_000
    buckets = [[] for _ in range(W + 1)] if prune and W <= 200_000 else None
    by_weight = {} if prune and buckets is None else None
    total_w = 0
    total_v = 0
    if buckets is not None:
        for w, v in items:
            total_w += w
            total_v += v
            buckets[w].append(v)
    elif by_weight is not None:
        for w, v in items:
            total_w += w
            total_v += v
            by_weight.setdefault(w, []).append(v)
    else:
        for w, v in items:
            total_w += w
            total_v += v
    if total_w <= W:
        return total_v

    # Weight-class pruning: at most W//w items of weight w can ever
    # be taken, so keep only that many of the highest values.  This
    # collapses the N=20000, W=60 shape from 20000 items to ~261.
    if prune:
        from heapq import nlargest

        pruned = []
        extend = pruned.extend
        if buckets is not None:
            classes = enumerate(buckets)
        else:
            classes = by_weight.items()
        for w, vs in classes:
            if not vs or w == 0:
                continue
            keep = W // w
            if len(vs) > keep:
                vs = nlargest(keep, vs)
            extend((w, v) for v in vs)
        items = pruned
        n = len(items)

    # Duplicate bundling by binary splitting; a bundle heavier than
    # W can never be selected, so dropping it is safe.
    counts = {}
    for wv in items:
        counts[wv] = counts.get(wv, 0) + 1
    if len(counts) < n:
        bundles = []
        for (w, v), c in counts.items():
            k = 1
            while c:
                take = k if k <= c else c
                if w * take <= W:
                    bundles.append((w * take, v * take))
                c -= take
                k <<= 1
        items = bundles
        n = len(items)
        if n == 0:
            return 0
        total_w = 0
        total_v = 0
        for w, v in items:
            total_w += w
            total_v += v
        if total_w <= W:
            return total_v

    if n <= 30:
        ans = branch_and_bound(items, W, 40000)
        if ans is not None:
            return ans
        return meet_in_middle(items, W)

    # A short branch-and-bound first: when the LP bound is strong
    # (uncorrelated values) it finishes in a few thousand nodes and
    # beats every DP.  When it stalls, the case meets a DP bound and
    # the packed SWAR DP is the fast exact route; core reduction
    # only earns its overhead when neither DP bound is cheap.
    cost_cap = n * (W + 1)
    cost_val = n * (total_v + 1)
    if cost_cap <= 30_000 and cost_cap <= cost_val:
        return swar_capacity(items, W, total_v)
    if cost_val <= 30_000:
        return swar_value(items, W, total_v)
    ans = branch_and_bound(items, W, 60_000)
    if ans is not None:
        return ans
    if cost_cap <= 2_000_000 and cost_cap <= cost_val:
        return swar_capacity(items, W, total_v)
    if cost_val <= 2_000_000:
        return swar_value(items, W, total_v)
    if cost_cap <= 2_000_000:
        return swar_capacity(items, W, total_v)
    ans = core_reduction(items, W)
    if ans is not None:
        return ans
    return solve_exact(items, W)


# ----------------------------------------------------------------------
# entry point: /input/<id>.in -> /output/<id>.out
# ----------------------------------------------------------------------

def main():
    names = sorted(os.listdir("/input"))
    name = names[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    out = []
    if nums:
        idx = 1
        append = out.append
        for _ in range(nums[0]):
            n = nums[idx]
            W = nums[idx + 1]
            idx += 2
            items = []
            add = items.append
            for _ in range(n):
                w = nums[idx]
                v = nums[idx + 1]
                idx += 2
                if w <= W and v:
                    add((w, v))
            append(str(solve_case(items, W)))
    out_name = name.rsplit(".", 1)[0] + ".out"
    with open("/output/" + out_name, "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
