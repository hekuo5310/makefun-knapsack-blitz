"""0/1 Knapsack Blitz: exact solver, adaptive per case.

Reads one test batch from /input/<id>.in and writes the answers, one per
case, to /output/<id>.out. Python 3.13, standard library only.

Input:  line 1 is T; each case is a line "N W" followed by N lines
        "weight value".
Output: T lines, each the maximum total value whose total weight <= W.

Every case is guaranteed to meet at least one of four bounds (n = number
of usable items, those with weight <= W):

  (1) n * W <= 2,000,000               -> DP over capacities
  (2) n * (total usable value) <= 2M   -> DP over values
  (3) n <= 30                          -> meet in the middle
  (4) total usable weight <= W         -> everything fits: total value

solve_case picks the cheapest method the case qualifies for, so every
case is answered exactly and fast. Items heavier than W and items of
value 0 can never raise the answer and are dropped up front.
"""

import os
from bisect import bisect_right

# In the grader's container /input and /output are the mounts themselves;
# under its process driver the same mounts arrive as these variables.
INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")


def _subsets(items, cap):
    """All (weight, value) subset sums of items with weight <= cap."""
    pairs = [(0, 0)]
    for w, v in items:
        pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= cap]
    return pairs


def _meet_in_the_middle(items, cap):
    half = len(items) // 2
    left = _subsets(items[:half], cap)
    right = _subsets(items[half:], cap)
    # Pareto-prune the left half: sort by weight, keep strictly
    # increasing values; then the best partner for any room left is a
    # binary search away.
    left.sort()
    ws = []
    vs = []
    best = -1
    for w, v in left:
        if v > best:
            ws.append(w)
            vs.append(v)
            best = v
    ans = 0
    for w, v in right:
        i = bisect_right(ws, cap - w) - 1
        if i >= 0:
            total = v + vs[i]
            if total > ans:
                ans = total
    return ans


def _dp_capacity(items, cap):
    """dp[x] = best value with total weight exactly x, -1 if unreachable.

    The exact-weight form is what makes the truncated update range
    sound: indices above the reachable weight stay -1 and are never
    read as sources, and the answer is the max over all weights.
    """
    dp = [-1] * (cap + 1)
    dp[0] = 0
    reach = 0  # largest weight reachable so far
    for w, v in items:
        reach += w
        if reach > cap:
            reach = cap
        # New list built from the old one only: each item used at most
        # once, no descending-index loop needed.
        dp[w:reach + 1] = [a if b < 0 or a >= b + v else b + v
                           for a, b in zip(dp[w:reach + 1], dp)]
    return max(dp)


def _dp_value(items, cap, total_value):
    """dp[x] = least weight achieving total value exactly x."""
    inf = float("inf")
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    reach = 0  # largest value reachable so far
    for w, v in items:
        reach += v
        dp[v:reach + 1] = [a if a < b + w else b + w
                           for a, b in zip(dp[v:reach + 1], dp)]
    for value in range(total_value, 0, -1):
        if dp[value] <= cap:
            return value
    return 0


def _pareto(items, cap):
    """Frontier of (weight, value) pairs no other pair beats.

    Fallback: exact for any case, and its size never exceeds
    min(cap, total value) + 1, so under bounds (1) and (2) it costs no
    more than the DP that bound names.
    """
    frontier = [(0, 0)]
    for w, v in items:
        shifted = [(pw + w, pv + v) for pw, pv in frontier if pw + w <= cap]
        merged = frontier + shifted
        merged.sort()
        kept = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                if kept and kept[-1][0] == pw:
                    kept[-1] = (pw, pv)
                else:
                    kept.append((pw, pv))
                best = pv
        frontier = kept
    return frontier[-1][1]


def solve_case(items, cap):
    """Exact optimum for one case: items are (weight, value) pairs."""
    usable = [(w, v) for w, v in items if w <= cap and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= cap:
        return total_v  # bound (4): everything fits
    n = len(usable)
    if n <= 30:
        return _meet_in_the_middle(usable, cap)  # bound (3)
    cap_cost = n * (cap + 1)
    val_cost = n * (total_v + 1)
    if cap_cost <= val_cost and cap_cost <= 4_000_000:
        return _dp_capacity(usable, cap)  # bound (1)
    if val_cost <= 4_000_000:
        return _dp_value(usable, cap, total_v)  # bound (2)
    return _pareto(usable, cap)


def solve_batch(nums):
    """Answers for a whole test file, given its integers in order."""
    it = iter(nums)
    t = next(it, 0)
    out = []
    for _ in range(t):
        n = next(it)
        cap = next(it)
        items = [(next(it), next(it)) for _ in range(n)]
        out.append(str(solve_case(items, cap)))
    return out


def main():
    names = [name for name in os.listdir(INPUT_DIR) if name.endswith(".in")]
    if not names:
        return
    name = names[0]
    with open(os.path.join(INPUT_DIR, name), "rb") as f:
        nums = list(map(int, f.read().split()))
    answers = solve_batch(nums)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(OUTPUT_DIR, out_name), "w") as f:
        f.write("\n".join(answers))
        f.write("\n")


if __name__ == "__main__":
    main()
