#!/usr/bin/env python3
"""Plain nested-loop versions of the layers, written from `docs/arith_spec.md` alone.

Runbook Step 1.3, item 3: these must agree *exactly* with `ref_int.py` on 100 random
inputs per layer. `conv1`, `conv2` (with padding) and `dense` between them use every
indexing rule of the network (stride, padding, chunk order, dense layout). `conv3`,
the two pools, `gap` and `argmax` are here too, for completeness.

Deliberately unlike `ref_int.py`:

* no numpy; Python `int` and `list` only, so there is no dtype to get wrong and no
  vectorised indexing to share a mistake with `ref_int.py`;
* it imports nothing from `ref_int.py` or `quantize.py`;
* every index is spelled out in the loops exactly as the spec writes it.

Tensors are nested lists in the spec's layout `A[position][channel]`. Weights are
`W[c][j]` with `j = t * Cin + ci` (spec 5.3). A conv function returns `(acc, y)`:
the int32 accumulators before requantization and the requantized int8 outputs.

IMPORTANT for the review gate. The gate asks for these to be written by a team
member who did not write `ref_int.py`, using a different model, working only from
the spec. This copy was written by the same assistant that wrote `ref_int.py`, so
it is a useful first cross-check but **does not satisfy that gate**. Have a
teammate write their own three functions from the spec, then compare theirs against
both this file and `ref_int.py`.
"""
from __future__ import annotations

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def requant(acc: int, m0: int, n: int, lo: int, hi: int) -> int:
    """Spec 3.1 and 3.5 on Python ints: p = acc*m0; r = p + (1 << (n-1)); q = r >> n; clamp(q, lo, hi)."""
    p = acc * m0
    r = p + (1 << (n - 1))
    q = r >> n                       # Python's >> on a negative int is an arithmetic shift (floor)
    if q < lo:
        return lo
    if q > hi:
        return hi
    return q


def _conv(a, W, bias, m0, n, *, k, stride, pad_left, cin, cout, l_in, l_out):
    """One conv layer as the spec 5.3 formulas, written as loops.

    acc[p][c] = bias[c] + sum over j = 0..K-1 of W[c][j] * x_j, with
    t = j div Cin, ci = j mod Cin, i = s*p + t - P, x_j = a[i][ci] if 0 <= i <= L_in-1 else 0.
    y[p][c] = requant(acc[p][c], c, lo = 0, hi = 127).
    """
    K = k * cin
    acc = [[0] * cout for _ in range(l_out)]
    y = [[0] * cout for _ in range(l_out)]
    for p in range(l_out):
        for c in range(cout):
            total = bias[c]
            for j in range(K):
                t = j // cin
                ci = j % cin
                i = stride * p + t - pad_left
                if 0 <= i <= l_in - 1:
                    total += W[c][j] * a[i][ci]
            assert INT32_MIN <= total <= INT32_MAX, "acc left int32"
            acc[p][c] = total
            y[p][c] = requant(total, m0[c], n[c], 0, 127)
    return acc, y


def conv1(x, W, bias, m0, n):
    """conv1: k=64, s=8, valid, Cin=1, Cout=16. `x` is 8000 ints (or 8000 one-element rows). L_out = 993 (spec 5.4)."""
    a = [[v] if not isinstance(v, (list, tuple)) else list(v) for v in x]
    return _conv(a, W, bias, m0, n, k=64, stride=8, pad_left=0, cin=1, cout=16, l_in=8000, l_out=993)


def conv2(a, W, bias, m0, n):
    """conv2: k=9, s=1, same (4 zeros each side), Cin=16, Cout=32, L=248 (spec 5.4). `a` is 248 x 16."""
    return _conv(a, W, bias, m0, n, k=9, stride=1, pad_left=4, cin=16, cout=32, l_in=248, l_out=248)


def conv3(a, W, bias, m0, n):
    """conv3: k=9, s=1, same (4 zeros each side), Cin=32, Cout=32, L=62 (spec 5.4). `a` is 62 x 32."""
    return _conv(a, W, bias, m0, n, k=9, stride=1, pad_left=4, cin=32, cout=32, l_in=62, l_out=62)


def maxpool4(a):
    """B[p][c] = max(A[4p][c], A[4p+1][c], A[4p+2][c], A[4p+3][c]) for p = 0 .. floor(L/4) - 1 (spec 5.5)."""
    l_out = len(a) // 4
    channels = len(a[0])
    b = [[0] * channels for _ in range(l_out)]
    for p in range(l_out):
        for c in range(channels):
            best = a[4 * p][c]
            for d in range(1, 4):
                if a[4 * p + d][c] > best:
                    best = a[4 * p + d][c]
            b[p][c] = best
    return b


def gap(a3, m0, n):
    """S[c] = sum over p = 0..61 of a3[p][c]; G[c] = requant(S[c], c, 0, 127) (spec 5.6). Returns (S, G)."""
    s = [0] * 32
    for p in range(62):
        for c in range(32):
            s[c] += a3[p][c]
    g = [requant(s[c], m0[c], n[c], 0, 127) for c in range(32)]
    return s, g


def dense(g, W, bias, m0, n):
    """acc[c] = bias[c] + sum over j = 0..31 of W[c][j] * G[j]; Z[c] = requant(acc[c], c, -128, 127) (spec 5.7)."""
    acc = [0] * 5
    z = [0] * 5
    for c in range(5):
        total = bias[c]
        for j in range(32):
            total += W[c][j] * g[j]
        assert INT32_MIN <= total <= INT32_MAX, "acc left int32"
        acc[c] = total
        z[c] = requant(total, m0[c], n[c], -128, 127)
    return acc, z


def argmax(z):
    """The smallest c in 0..4 such that Z[c] = max(Z[0..4]) (spec 5.9)."""
    best_value = max(z)
    for c in range(5):
        if z[c] == best_value:
            return c
    raise AssertionError("unreachable")
