"""0/1 Knapsack Blitz solver (v2).

Reads the batch from the only file in /input, writes answers to
/output/<same-stem>.out.

Per case (usable items only: weight <= W, value > 0):
- if everything fits, the answer is the total value;
- tiny capacities use a plain capacity DP loop;
- otherwise a Pareto frontier of non-dominated (weight, value)
  pairs, items in decreasing weight order (frontier stays small on
  the bounded cases and the shifted list truncates early).  If the
  frontier grows too large for the case's DP dimension, fall back
  to a capacity/value DP seeded from the frontier; for n <= 30 with
  huge dimensions, restart as meet in the middle.
- when many items share a small capacity, keep only the best
  floor(W / w) values per weight w (no feasible set uses more).
"""

import os
from bisect import bisect_right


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
    # Keep only the best floor(W/w) values per weight when that
    # clearly shrinks a large item list under a small capacity.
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
    if W <= 64:
        return _dp_cap(items, W)
    items.sort(reverse=True)
    dim = W if W < total_v else total_v
    # Cap the frontier: past a few thousand pairs the seeded DP (or
    # meet in the middle for n <= 30) is cheaper per remaining item,
    # and an uncapped frontier explodes on value~weight cases.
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
            # Frontier too wide: finish with the cheaper DP, seeded
            # from the frontier, or meet in the middle for n <= 30
            # when both DP dimensions are huge.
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
