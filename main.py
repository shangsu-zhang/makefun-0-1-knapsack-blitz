"""0/1 Knapsack Blitz solver (v3: branch and bound + SWAR DP).

Reads the batch from the only file in /input, writes answers to
/output/<same-stem>.out.

Per case (usable items only: weight <= W, value > 0):
- if everything fits, the answer is the total value;
- tiny capacities use a plain capacity DP loop;
- otherwise branch and bound first: items sorted by exact value/weight
  ratio, fractional-knapsack upper bound from prefix sums + bisect,
  greedy incumbent.  A node cap bounds the waste on hard cases
  (strongly correlated values, tiny values with huge weights);
- fallbacks when the cap is hit: SWAR DP packed into big-integer lanes
  (capacity DP when W is moderate, value DP when total value is),
  meet in the middle for n <= 34, else the Pareto-frontier merge with
  seeded DP fallback from v2;
- when many items share a small capacity, keep only the best
  floor(W / w) values per weight w (no feasible set uses more).
"""

import os
from bisect import bisect_right
from functools import cmp_to_key


def _dp_cap(items, W, dp=None, start=0):
    if dp is None:
        dp = [0] * (W + 1)
    for w, v in items[start:]:
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def _dp_val(items, W, total_v, dp=None, start=0):
    if dp is None:
        dp = [1 << 62] * (total_v + 1)
        dp[0] = 0
    for w, v in items[start:]:
        for x in range(total_v, v - 1, -1):
            nw = dp[x - v] + w
            if nw < dp[x]:
                dp[x] = nw
    ans = total_v
    while dp[ans] > W:
        ans -= 1
    return ans


def _mitm(items, W):
    def enum(part):
        f = [(0, 0)]
        for w, v in part:
            f += [(x + w, y + v) for x, y in f if x + w <= W]
            if len(f) > 8000:
                f.sort()
                m = []
                best = -1
                for x, y in f:
                    if y > best:
                        best = y
                        m.append((x, y))
                f = m
        return f

    half = len(items) // 2
    left = enum(items[:half])
    right = enum(items[half:])
    right.sort()
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    return max(v + rv[bisect_right(rw, W - w) - 1] for w, v in left)


def _bnb(items, W, node_cap):
    """Exact branch and bound; returns None if node_cap is exceeded."""
    it = sorted(items, key=lambda x: x[1] / x[0], reverse=True)
    # The fractional bound needs exact ratio order.  Float order can only
    # lie between near-equal ratios; verify adjacent pairs exactly and
    # fall back to an exact comparator sort if any pair is inverted
    # (adjacent exact order implies the whole order is exact).
    for i in range(len(it) - 1):
        w1, v1 = it[i]
        w2, v2 = it[i + 1]
        if v1 * w2 < v2 * w1:
            it = sorted(
                items,
                key=cmp_to_key(
                    lambda a, b: (b[1] * a[0] > a[1] * b[0])
                    - (b[1] * a[0] < a[1] * b[0])
                ),
            )
            break
    n = len(it)
    ws = [w for w, v in it]
    vs = [v for w, v in it]
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]
        pv[i + 1] = pv[i] + vs[i]
    cap = W
    best = 0
    for w, v in it:
        if w <= cap:
            cap -= w
            best += v
    single = max(vs)
    if single > best:
        best = single
    nodes = 0
    stack = [(0, W, 0)]
    pop = stack.pop
    push = stack.append
    while stack:
        i, cap, val = pop()
        nodes += 1
        if nodes > node_cap:
            return None
        if val > best:
            best = val
        if i >= n:
            continue
        j = bisect_right(pw, pw[i] + cap, i, n + 1) - 1
        bound = val + pv[j] - pv[i]
        if j < n:
            # Prune if bound + vs[j] * rem / ws[j] <= best (exact form).
            if (bound - best) * ws[j] + vs[j] * (cap - (pw[j] - pw[i])) <= 0:
                continue
        elif bound <= best:
            continue
        w = ws[i]
        push((i + 1, cap, val))
        if w <= cap:
            push((i + 1, cap - w, val + vs[i]))
    return best


def _swar_cap(items, W, total_v):
    """Capacity DP with dp[c] packed into L-bit lanes of one big int.

    Lane-wise max via the classic SWAR trick: B - A + bias sets each
    lane's high bit exactly where B >= A (values stay below 2**(L-2),
    so no lane ever carries or borrows into its neighbour).
    """
    L = total_v.bit_length() + 2
    if L < 8:
        L = 8
    ones = ((1 << (L * (W + 1))) - 1) // ((1 << L) - 1)
    bias = ones << (L - 1)
    lane_mask = (1 << L) - 1
    full = (1 << (L * (W + 1))) - 1
    A = 0
    for w, v in items:
        if w > W:
            continue
        B = ((A + v * ones) << (L * w)) & full
        mask = (((B - A + bias) >> (L - 1)) & ones) * lane_mask
        A ^= (A ^ B) & mask
    return (A >> (L * W)) & lane_mask


def _swar_val(items, W, total_v, total_w):
    """Value DP (min weight per value) in SWAR lanes; INF marks unset."""
    L = (total_w + max(w for w, v in items)).bit_length() + 2
    ones = ((1 << (L * (total_v + 1))) - 1) // ((1 << L) - 1)
    INF = 1 << (L - 2)
    bias = ones << (L - 1)
    lane_mask = (1 << L) - 1
    full = (1 << (L * (total_v + 1))) - 1
    A = INF * ones - INF
    low = {}
    for w, v in items:
        lv = low.get(v)
        if lv is None:
            lv = INF * (((1 << (L * v)) - 1) // ((1 << L) - 1))
            low[v] = lv
        B = (((A + w * ones) << (L * v)) | lv) & full
        mask = (((A - B + bias) >> (L - 1)) & ones) * lane_mask
        A ^= (A ^ B) & mask
    ans = total_v
    while ans > 0 and ((A >> (L * ans)) & lane_mask) > W:
        ans -= 1
    return ans


def _pareto(items, W, total_v):
    """v2 path: Pareto frontier merge, seeded DP / MITM if it widens."""
    items = sorted(items, reverse=True)
    n = len(items)
    dim = W if W < total_v else total_v
    limit = dim // 4
    if limit < 400:
        limit = 400
    elif limit > 2500:
        limit = 2500
    fw = [0]
    fv = [0]
    for idx, (w, v) in enumerate(items):
        sw = []
        sv = []
        sa = sw.append
        sb = sv.append
        for x, y in zip(fw, fv):
            nx = x + w
            if nx > W:
                break
            sa(nx)
            sb(y + v)
        mw = []
        mv = []
        ma = mw.append
        mb = mv.append
        i = j = 0
        best = -1
        lf = len(fw)
        ls = len(sw)
        while i < lf or j < ls:
            if j >= ls or (i < lf and fw[i] < sw[j]):
                x, y = fw[i], fv[i]
                i += 1
            elif i >= lf or sw[j] < fw[i]:
                x, y = sw[j], sv[j]
                j += 1
            else:
                x = fw[i]
                y = fv[i] if fv[i] > sv[j] else sv[j]
                i += 1
                j += 1
            if y > best:
                best = y
                ma(x)
                mb(y)
        fw, fv = mw, mv
        if len(fw) > limit and idx + 1 < n:
            if n <= 30 and dim > 200000:
                return _mitm(items, W)
            if W <= total_v:
                dp = [0] * (W + 1)
                cur = 0
                fi = 0
                nf = len(fw)
                for c in range(W + 1):
                    while fi < nf and fw[fi] <= c:
                        cur = fv[fi]
                        fi += 1
                    dp[c] = cur
                return _dp_cap(items, W, dp, idx + 1)
            dp = [1 << 62] * (total_v + 1)
            for x, y in zip(fw, fv):
                if x < dp[y]:
                    dp[y] = x
            return _dp_val(items, W, total_v, dp, idx + 1)
    return fv[-1]


def solve_case(items, W):
    if not items:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(items)
    if W <= 2000 and n > 8 * W:
        groups = [[] for _ in range(W + 1)]
        for w, v in items:
            groups[w].append(v)
        items = []
        for w in range(1, W + 1):
            g = groups[w]
            if g:
                g.sort(reverse=True)
                items += [(w, v) for v in g[: W // w]]
        n = len(items)
        total_v = sum(v for _, v in items)
        total_w = sum(w for w, _ in items)
    if W <= 64 and n <= 64:
        return _dp_cap(items, W)
    if n <= 600:
        r = _bnb(items, W, 2500)
        if r is not None:
            return r
        if n <= 34:
            return _mitm(items, W)
    if W <= 1000 and n * W >= 8000:
        return _swar_cap(items, W, total_v)
    if 1000 < W <= 20000 and total_v.bit_length() <= 22:
        return _swar_cap(items, W, total_v)
    if (
        total_v <= 4000
        and n * total_v >= 20000
        and total_v * (total_w.bit_length() + 2) <= 160000
    ):
        return _swar_val(items, W, total_v, total_w)
    return _pareto(items, W, total_v)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = [f for f in os.listdir(in_dir) if f.endswith(".in")][0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    out = []
    p = 1
    for _ in range(nums[0]):
        N, W = nums[p], nums[p + 1]
        p += 2
        items = [
            (w, v)
            for w, v in zip(nums[p : p + 2 * N : 2], nums[p + 1 : p + 2 * N : 2])
            if w <= W and v
        ]
        p += 2 * N
        out.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
