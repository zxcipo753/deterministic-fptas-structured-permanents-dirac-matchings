#!/usr/bin/env python3
"""Deterministic finite checks of algebra, enumeration and graph examples.

Only the Python standard library is used. The checks do not implement the
approximation algorithms or certify the analytic estimates.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product, permutations, combinations, combinations_with_replacement
from math import factorial


def require(ok, where, data=None):
    if not ok:
        raise AssertionError((where, data))


def subsets(items):
    for k in range(len(items) + 1):
        yield from combinations(items, k)


def matrix(n, f):
    return tuple(tuple(f(i, j) for j in range(n)) for i in range(n))


def principal(a, inds):
    return matrix(len(inds), lambda i, j: a[inds[i]][inds[j]])


def matmul(a, b):
    cols = tuple(zip(*b))
    return tuple(tuple(sum(x * y for x, y in zip(row, col)) for col in cols)
                 for row in a)


def mv(a, v):
    return tuple(sum(x * y for x, y in zip(row, v)) for row in a)


def times(q, a):
    return tuple(tuple(q*x for x in row) for row in a)


def perm(a):
    # Independent enumeration by column assignments.
    v = [1]
    for row in a:
        w = [0] * (1 << len(a))
        for mask, c in enumerate(v):
            if c:
                for j, x in enumerate(row):
                    if x and not mask & (1 << j):
                        w[mask | (1 << j)] += x * c
        v = w
    return v[-1]


def det(a):
    # Leibniz expansion, used only at very small orders.
    out = 0
    for p in permutations(range(len(a))):
        x = 1
        for i, j in enumerate(p):
            x *= a[i][j]
            if sum(h > j for h in p[:i]) % 2:
                x = -x
        out += x
    return out


def block_embed(a):
    n = len(a)
    return matrix(2*n, lambda i, j: 0 if (i < n) == (j < n)
                  else (a[i][j-n] if i < n else a[j][i-n]))


def partial_matchings(a, remaining):
    if not remaining:
        yield ()
        return
    u = remaining[0]
    yield from partial_matchings(a, remaining[1:])
    for j in range(1, len(remaining)):
        v = remaining[j]
        if a[u][v]:
            for rest in partial_matchings(a, remaining[1:j]+remaining[j+1:]):
                yield ((u, v),) + rest


def haf(a):
    @lru_cache(None)
    def solve(xs):
        if not xs:
            return 1
        return sum(a[xs[0]][xs[j]]*solve(xs[1:j]+xs[j+1:])
                   for j in range(1, len(xs)) if a[xs[0]][xs[j]])
    return solve(tuple(range(len(a))))


def direct_coefficients(a, k, m):
    # A monomer contributes a_i, a dimer t*K_ij. No Gaussian integration.
    out = [0] * (m + 1)
    for pairs in partial_matchings(k, tuple(range(len(a)))):
        if len(pairs) > m:
            continue
        covered = set()
        value = 1
        for i, j in pairs:
            covered.update((i, j))
            value *= k[i][j]
        for i, x in enumerate(a):
            if i not in covered:
                value *= x
        out[len(pairs)] += value
    return tuple(out)


def mul(p, q):
    m = len(p)
    r = [0] * m
    for i, x in enumerate(p):
        if x:
            for j, y in enumerate(q[:m-i]):
                if y:
                    r[i+j] += x*y
    return tuple(r)


def add(p, q):
    return tuple(x+y for x, y in zip(p, q))


def scale(c, p):
    return tuple(c*x for x in p)


def exponential(logp):
    require(logp[0] == 0, "nonzero constant in formal exponent")
    out = [Q(1)]
    for j in range(1, len(logp)):
        out.append(Q(1, j) * sum(t*logp[t]*out[j-t] for t in range(1, j+1)))
    return tuple(out)


def gaussian_series(k, ell, b, factors, m):
    """Compute the completed square and affine insertion recurrence."""
    n = len(k)
    ids = range(n)
    zero = (0,) * (m+1)
    one = (1,) + zero[1:]
    # C_t=sum t^j (-KQ)^(j-1)K, derivative of log det via trace(C_t Q).
    step = matrix(n, lambda i, j: -k[i][j]*b[j])
    powers = [matrix(n, lambda i, j: 0), k]
    for j in range(2, m+1):
        powers.append(matmul(step, powers[-1]))
    logc = [0]
    means = [(0,)*n]
    for j in range(1, m+1):
        ci = powers[j]
        means.append(mv(ci, ell))
        logc.append(Q(1, 2)*sum(x*y for x, y in zip(ell, means[-1]))
                    - Q(1, 2*j)*sum(ci[i][i]*b[i] for i in ids))
    c = exponential(logc)

    @lru_cache(None)
    def visit(xs):
        if not xs:
            return one
        i, rest = xs[0], xs[1:]
        u, v = factors[i]
        monomer = add(scale(u, one), scale(v, tuple(w[i] for w in means)))
        result = mul(monomer, visit(rest))
        for h, j in enumerate(rest):
            covariance = tuple(w[i][j] for w in powers)
            term = mul(covariance, visit(rest[:h]+rest[h+1:]))
            result = add(result, scale(v*factors[j][1], term))
        return result
    return mul(c, visit(tuple(sorted(factors))))


def through_subsets(a, k, m, exceptional):
    n = len(a)
    require(mv(k, a) == (0,)*n, "linear cancellation", a)
    good = tuple(i for i in range(n) if i not in exceptional)
    prod_a = Q(1)
    for i in good:
        prod_a *= a[i]
    base = {}
    for y in subsets(good):
        # Expand selected factors into the affine summand or minus one.
        affine = set(y) | set(exceptional)
        ell = tuple(-x if i in affine else 1/x-x for i, x in enumerate(a))
        b = tuple(0 if i in affine else 1/(x*x) for i, x in enumerate(a))
        fac = {i: (a[i], 1) for i in exceptional}
        fac.update({i: (1, 1/a[i]) for i in y})
        base[y] = scale(prod_a, gaussian_series(k, ell, b, fac, m))
    out = (0,)*(m+1)
    nonzero = 0
    for t in subsets(good):
        term = (0,)*(m+1)
        for y in subsets(t):
            term = add(term, scale((-1)**(len(t)-len(y)), base[y]))
        require(all(2*j >= 3*len(t) or u == 0 for j, u in enumerate(term)),
                "cubic cancellation", (t, term))
        if 3*len(t) <= 2*m:
            out = add(out, term)
            nonzero += int(bool(t) and any(term))
    require(out == direct_coefficients(a, k, m), "resummation", (a, out))
    return nonzero


def check_completion():
    count = 0
    examples = [
        ((1, 1, 1, 1), ((1, -1, 0, 0), (1, 1, -1, -1))),
        ((0, 1, -1, 2), ((2, 1, 1, 0), (1, 0, 2, 1))),
        ((Q(1, 2), Q(-2, 3), 0, 1), ((4, 3, 1, 0), (2, 0, 1, -1))),
        ((1, -1, 2, 0, 1, -2), ((1, 1, 0, 3, 0, 0),
                                  (1, 0, 1, -1, 1, 2), (1, -1, -1, 1, 0, 0))),
        ((0, 0, 0, 0), ((1, -1, 2, 1), (2, 0, 1, -2)))
    ]
    for raw, rows in examples:
        a = tuple(map(Q, raw))
        k = matrix(len(a), lambda i, j: sum(Q((-1)**h * v[i] * v[j], 31+h)
                                            for h, v in enumerate(rows)))
        for threshold in (Q(1, 2), Q(3, 4)):
            exceptional = tuple(i for i, x in enumerate(a) if abs(x) < threshold)
            count += through_subsets(a, k, 7, exceptional)
    require(count > 20, "too few active remainder terms", count)
    return count


def check_listing():
    # Two ways to form coefficients: invert the determinant obtained from
    # signed principal minors, or directly repeat labels in the permanent.
    b = ((0, Q(1, 7), 0, Q(2, 7)), (Q(1, 7), 0, Q(1, 9), 0),
         (0, Q(1, 9), 0, Q(2, 9)), (Q(2, 7), 0, Q(2, 9), 0))
    b2 = matmul(b, b)
    h = matrix(4, lambda i, j: b[i][j]+b2[i][j]+Q(i == j, 4))
    ids = tuple(range(4))

    @lru_cache(None)
    def series(u):
        p = [(-1)**j * sum(det(principal(h, v)) for v in combinations(u, j))
             for j in range(len(u)+1)]
        r = [1]
        for j in range(1, 7):
            r.append(-sum(p[k]*r[j-k] for k in range(1, min(j, len(u))+1)))
        return r

    def multi(t):
        z = perm(principal(h, t))
        for i in set(t):
            z = Q(z, factorial(t.count(i)))
        return z

    for u in subsets(ids):
        for s in range(7):
            value = sum(multi(t) for t in combinations_with_replacement(u, s))
            require(value == series(u)[s], "multiset coefficient", (u, s))
    prefixes = 0
    for s in range(5):
        for size in range(s+1):
            level = 0
            for v in combinations(ids, size):
                u = tuple(i for i in ids if not v or i > v[-1])
                z = sum((-1)**len(y) *
                        series(tuple(i for i in v if i not in y)+u)[s]
                        for y in subsets(v))
                brute = sum(multi(t) for t in combinations_with_replacement(ids, s)
                            if tuple(sorted(set(t)))[:size] == v)
                simple = sum(perm(principal(h, v+t)) for t in combinations(u, s-size))
                require(z == brute and z >= simple, "prefix mass", (s, v))
                prefixes += 1
                level += z
            require(level <= series(ids)[s], "level budget")
        for threshold in (Q(1, 1000), Q(1, 9), Q(1, 2)):
            visited = []

            def walk(v, u):
                z = sum((-1)**len(y) *
                        series(tuple(i for i in v if i not in y)+u)[s]
                        for y in subsets(v))
                if z < threshold:
                    return
                if len(v) == s:
                    visited.append(v)
                else:
                    for j, x in enumerate(u):
                        walk(v+(x,), u[j+1:])
            walk((), ids)
            keep = [t for t in combinations(ids, s) if perm(principal(h, t)) >= threshold]
            require(visited == keep, "pruning", (s, threshold))
    return prefixes


def qmoment(j, degree):
    # Weights of walks in a section of the Hermite multiplication matrix.
    # Each down step from level h pairs with an up step of weight sqrt(h).
    if j == 0:
        return 0
    row = [1]+[0]*(j-1)
    for _ in range(degree):
        row = [(row[h-1] if h else 0) + ((h+1)*row[h+1] if h+1 < j else 0)
               for h in range(j)]
    return row[0]


def ordinary_moment(d):
    return 0 if d % 2 else factorial(d)//(2**(d//2)*factorial(d//2))


def check_hermite_weights():
    """Check the node weights over Q, without approximating any root.

    If D = sum H_h^2/h! and C_j is the first diagonal cofactor of xI-J_j,
    the identity D*C_j = H_j' modulo H_j says that 1/D at a node is
    the residue of C_j/H_j. The coefficient of x^(-1) at infinity in
    x^d C_j/H_j then gives the weighted moment of order d.
    """
    def step(prev, curr, h):
        out = [0] + curr
        for k, x in enumerate(prev):
            out[k] -= h*x
        return out

    def remainder(coeff, monic):
        out = list(coeff)
        while len(out) >= len(monic):
            lead = out.pop()
            start = len(out) + 1 - len(monic)
            for k, value in enumerate(monic[:-1]):
                out[start+k] -= lead*value
        return out + [0]*(len(monic)-1-len(out))

    prev, curr = [1], [0, 1]
    co_prev, co_curr = [], [1]
    max_nodes = 10
    denom = [Q(0)]*(2*max_nodes-1)
    for j in range(1, max_nodes+1):
        for a, u in enumerate(prev):
            for b, v in enumerate(prev):
                denom[a+b] += Q(u*v, factorial(j-1))
        prod = [Q(0)]*(len(denom)+len(co_curr)-1)
        for a, u in enumerate(denom):
            for b, v in enumerate(co_curr):
                prod[a+b] += u*v
        derivative = [h*curr[h] for h in range(1, j+1)]
        require(remainder(prod, curr) == derivative, "Hermite weight", j)
        moment = co_curr
        for d in range(25):
            v = qmoment(j, d)
            require(moment[-1] == v, "node and walk moments", (j, d))
            require(v <= ordinary_moment(d), "walk bound", (j, d))
            if d < 2*j:
                require(v == ordinary_moment(d), "exact quadrature", (j, d))
                require(qmoment(j+1, d) == v, "difference cancellation")
            moment = remainder([0] + moment, curr)
        prev, curr = curr, step(prev, curr, j)
        co_prev, co_curr = co_curr, step(co_prev, co_curr, j)
    return max_nodes


def check_quadrature(factor):
    # End-to-end polynomial integration with two kept directions. Treat the
    # remaining covariance by matchings, and compare with all full pairings.
    u = (1, 2, -1, 0, 1, 1)
    v = (1, 0, 0, factor, -1, 0)
    w = (0, 1, 2, 0, 0, 0)
    z = (factor, 0, 0, -1, 0, -factor)
    n = len(u)
    residual = matrix(n, lambda i, j: Q(w[i]*w[j]-2*z[i]*z[j], 37))
    full = matrix(n, lambda i, j: residual[i][j]+Q(u[i]*u[j], 16)+Q(v[i]*v[j], 9))
    coeff = {}
    for pairs in partial_matchings(residual, tuple(range(n))):
        left = set(range(n))
        x = Q(1)
        for i, j in pairs:
            x *= residual[i][j]
            left.difference_update([i, j])
        for first in subsets(tuple(sorted(left))):
            y = x
            for i in sorted(left):
                y *= Q(u[i], 4) if i in first else Q(v[i], 3)
            key = len(first), len(left)-len(first)
            coeff[key] = coeff.get(key, 0)+y
    value = 0
    for j, k in product(range(n+1), repeat=2):
        term = sum(x*(qmoment(j+1, a)-qmoment(j, a))*(qmoment(k+1, b)-qmoment(k, b))
                   for (a, b), x in coeff.items())
        if 2*(j+k) > n:
            require(not term, "tensor difference tail", (j, k))
        value += term
    require(value == haf(full), "tower of Gaussian pairings", value)
    return value


def check_coupling():
    cases = 0
    for m in range(1, 7):
        for t in (Q(0), Q(1, 37), Q(1, 3), Q(1, 2)):
            def entry(i, j):
                if (i < m) == (j < m):
                    return (1-t)/m
                return t*int((i + (i >= m)) % m == j % m)
            a = matrix(2*m, entry)
            require(all(sum(row) == 1 for row in a+tuple(zip(*a))), "cross scaling")
            expected = sum((Q(factorial(m), factorial(j)) * t**j *
                            ((1-t)/m)**(m-j))**2 for j in range(m+1))
            require(perm(a) == expected, "two-block flow", (m, t))
            require(sum(x*x for row in a for x in row) ==
                    2*(1-t)**2+2*m*t*t, "squared norm")
            if m <= 3:
                ptp = matmul(tuple(zip(*a)), a)
                q = 1-Q(1, 4*m)
                reg = matrix(2*m, lambda i, j: int(i == j)-q*q*ptp[i][j])
                d = (1-q*q)*(1-(q*(1-2*t))**2)*(1-(q*t)**2)**(2*m-2)
                require(det(reg) == d > 0, "regularized determinant", (m, t))
                require(haf(block_embed(a)) == expected, "bipartite hafnian")
            cases += 1
    # Endpoint-sensitive residuals and near-isolation.
    p1 = ((Q(4, 5), Q(1, 5)), (Q(1, 5), Q(4, 5)))
    p2 = ((Q(3, 4), Q(1, 4)), (Q(1, 4), Q(3, 4)))
    t = Q(1, 101)
    couples = []
    for parity in [0, 1]:
        def value(i, j):
            if i < 2 and j < 2:
                return (1-t)*p1[i][j]
            if i >= 2 and j >= 2:
                return (1-t)*p2[i-2][j-2]
            return t*int((i+parity*(i >= 2)) % 2 == j % 2)
        p = matrix(4, value)
        couples.append(perm(p))
        # Check restoration of all non-identical row and column factors.
        row = (2, Q(1, 3), 5, 7)
        col = (Q(1, 11), 13, 17, Q(1, 19))
        a = matrix(4, lambda i, j: p[i][j]*row[i]*col[j])
        restored = perm(p)
        for x in row+col:
            restored *= x
        require(perm(a) == restored, "factor restoration")
    require(couples[0] != couples[1], "cardinalities alone should fail")
    # Reproduce the conservation test on a cyclic quotient with six groups.
    a = matrix(12, lambda i, j: int(((j//2-i//2) % 6) in (0, 1)))
    require(perm(a) == 2**6*(1+2**6+1) == 4224, "cycle conservation")
    return cases, couples


def check_half_degree():
    # All labelled binary 4 by 4 matrices with minimum degree at least two.
    n = 4
    lines = [t for t in product((0, 1), repeat=n) if sum(t) >= 2]
    orders = list(permutations(range(n)))
    total, proper = 0, 0
    for a in product(lines, repeat=n):
        if min(map(sum, zip(*a))) < 2:
            continue
        positive = [p for p in orders if all(a[i][j] for i, j in enumerate(p))]
        require(positive and perm(a) == len(positive), "degree threshold", a)
        allowed = set((i, j) for p in positive for i, j in enumerate(p))
        if len(allowed) < sum(map(sum, a)):
            proper += 1
            require(any(sum(any(a[i][j] for i in t) for j in range(n)) == 2
                        for t in combinations(range(n), 2)), "tight Hall set", a)
        total += 1
    require((total, proper) == (7343, 540), "test trimming")
    return total, proper


def check_graph_endpoint():
    n = 6
    vertices = tuple(range(n))
    edges = list(combinations(vertices, 2))
    graphs, augmentations, split = 0, 0, 0
    orders = [p for p in permutations(vertices) if all(i != j for i, j in enumerate(p))]
    for mask in range(1 << len(edges)):
        nbr = [0]*n
        for j, (u, v) in enumerate(edges):
            if mask & (1 << j):
                nbr[u] |= 1 << v
                nbr[v] |= 1 << u
        if any(bin(row).count("1") < n//2 for row in nbr):
            continue
        graphs += 1
        a = matrix(n, lambda i, j: (nbr[i] >> j) & 1)
        ok = [0]*n
        for p in orders:
            if all(a[i][j] for i, j in enumerate(p)):
                for i, j in enumerate(p):
                    ok[i] |= 1 << j
        pm = haf(a)
        require(pm > 0, "Dirac graph matching", mask)
        if ok != nbr:
            split += 1
            left = next((q for q in combinations(vertices, 3)
                         if not any(a[i][j] for i, j in combinations(q, 2))), None)
            require(left is not None, "independent half", mask)
            right = tuple(i for i in vertices if i not in left)
            cross = tuple(tuple(a[i][j] for j in right) for i in left)
            require(pm == perm(cross), "independent half reduction")
        # Only independent exposed sets need an alternating augmentation.
        for match in partial_matchings(a, vertices):
            if not match or len(match) == n//2:
                continue
            mate = dict(match)
            mate.update({v: u for u, v in match})
            exposed = tuple(i for i in vertices if i not in mate)
            if any(a[u][v] for u, v in combinations(exposed, 2)):
                continue
            for u, v in combinations(exposed, 2):
                require(any(a[u][w] and a[mate[w]][v] for w in mate),
                        "length-three augmentation", (mask, match, u, v))
                augmentations += 1
    require((graphs, split, augmentations) == (1858, 140, 10980), "endpoint coverage")
    return graphs, split, augmentations


def check_cut_averages():
    # Two odd cliques and a perfect matching, with a nonuniform rational
    # scaling. The weighted discrepancies and second moments are exact.
    n = 6
    idx = tuple(range(n))
    def weight(i, j):
        if i == j:
            return 0
        if i//3 == j//3:
            return Q((2, 3, 4)[(i+j) % 3], 10)
        return 1-sum(weight(i, t) for t in idx if t//3 == i//3) if j%3 == i%3 else 0
    b = matrix(n, weight)
    require(all(sum(r) == 1 for r in b) and b == tuple(zip(*b)), "cut example")
    raw = [0]*4
    cuts = [0]*4
    allm = list(partial_matchings(b, idx))
    for m in allm:
        mass = 1
        for i, j in m:
            mass *= b[i][j]
        raw[len(m)] += mass
    m1 = m2 = m3 = 0
    for s in product([-1, 1], repeat=n):
        v = mv(b, s)
        m1 += sum(x*x for x in v)
        m2 += sum(x*y for x, y in zip(v, s))**2
        bsb = matmul(b, matrix(n, lambda i, j: s[i]*b[i][j]))
        m3 += sum(x*x for r in bsb for x in r)
        for m in allm:
            value = 1
            for i, j in m:
                value *= (1-s[i]*s[j])*b[i][j]
            cuts[len(m)] += value
    f = sum(x*x for r in b for x in r)
    require(m1 == (1 << n)*f and m2 == 2*m1, "cut quadratics")
    require(m3 == (1 << n)*sum(sum(x*x for x in r)**2 for r in b), "cut compression")
    require(cuts == [(1 << n)*x for x in raw] and raw[3] == haf(b), "crossing count")
    return raw[3]


def check_dummy_completion():
    # Nonintegral total, unequal sides, and partial row sums.
    z = ((Q(1, 3), Q(1, 2)), (Q(1, 4), Q(1, 4)), (Q(1, 4), Q(1, 4)))
    a, b = len(z), len(z[0])
    total = sum(map(sum, z))
    k = int(total)
    n = a+b-k
    d = [1-sum(row) for row in z]
    e = [1-sum(col) for col in zip(*z)]
    w = matrix(n, lambda i, j: z[i][j] if i < a and j < b else
               d[i]/(n-b) if i < a else e[j]/(n-a) if j < b else
               (total-k)/((n-a)*(n-b)))
    require(all(sum(row) == 1 for row in w + tuple(zip(*w))), "dummy padding")
    require(perm(w) >= Q(factorial(n), n**n), "small stochastic permanent")
    for p in permutations(range(n)):
        require(sum(j < b for j in p[:a]) >= k, "matching size after padding")
    return perm(w)


def check_sparse_interaction():
    # Three paired dense groups. Unequal edge weights share endpoints
    # across a directed triangle, its reverse and the internal blocks.
    n = 6
    unit = Q(1, 1 << 20)
    s = [[0]*n for _ in range(n)]
    for i in range(n):
        s[i][(i+2) % n] = (1+i % 2)*unit
        s[i][(i+3) % n] = (3+i % 2)*unit
        s[i][i] = unit
    a = matrix(n, lambda i, j: s[i][j]+Q(i//2 == j//2, 2))
    require(max(map(sum, s)) <= Q(1, 64*32**2), "incident budget")
    # For p=1/2 use Cauchy-Schwarz to check the power condition.
    budget = times(8*32**2, block_embed(s))
    for line in budget:
        require(sum(line)*sum(bool(x) for x in line) <= 1, "power budget")
    row_sums = tuple(map(sum, s))
    col_sums = tuple(map(sum, zip(*s)))
    require(row_sums != col_sums, "endpoint asymmetry")
    for b in range(3):
        require(sum(row_sums[2*b:2*b+2]) == sum(col_sums[2*b:2*b+2]),
                "aggregate balance")
    # Each row has choices of sparse column, or no sparse edge.
    choices = [(-1,)+tuple(j for j in range(n) if s[i][j]) for i in range(n)]
    expected = Q(0)
    mass = Q(0)
    total = balanced = 0
    radial = (Q(1, 2), Q(1), Q(5, 4))  # square roots of x
    tilt = (Q(1), Q(5, 4), Q(3, 2))
    grid = {}
    for p in product(*choices):
        ys = [j for j in p if j >= 0]
        if len(set(ys)) != len(ys):
            continue
        row = [0]*3
        col = [0]*3
        v = w = Q(1)
        for i, j in enumerate(p):
            if j < 0:
                continue
            u, b = i//2, j//2
            row[u] += 1
            col[b] += 1
            v *= s[i][j]
            w *= s[i][j]*tilt[u]/(tilt[b]*radial[u]*radial[b])
        total += 1
        key = tuple((x-y) % (2*n+1) for x, y in zip(row, col))
        grid[key] = grid.get(key, 0)+w
        if row == col:
            balanced += 1
            term = v
            for i, k in enumerate(row):
                term *= Q(factorial(2-k), 2**(2-k))
                v /= radial[i]**(2*k)
            expected += term
            mass += v
    require(perm(a) == expected and (total, balanced) == (1092, 288),
            "factorial reconstruction")
    # Averaging roots of unity kills every nonzero residue exactly.
    require(grid[0, 0, 0] == mass and len(grid) > 8, "flux projection")

    # Evaluate matching sums at three real phase assignments independently
    # by exact rational vertex deletion, and by the Laurent coefficients.
    for phases in ((1, 1, 1), (1, -1, 1), (-1, 1, 1)):
        weights = matrix(n, lambda i, j: s[i][j]*tilt[i//2]*phases[i//2] /
                         (tilt[j//2]*radial[i//2]*radial[j//2]*phases[j//2]))
        graph = block_embed(weights)

        @lru_cache(None)
        def ratio(vertices, i, depth):
            if depth == 0:
                return Q(1)
            rem = tuple(j for j in vertices if i != j)
            val = Q(1)/(1+sum(graph[i][j]*ratio(rem, j, depth-1)
                             for j in rem if graph[i][j]))
            require(Q(8, 9) <= val <= Q(8, 7), "signed deletion bound")
            return val

        def pruned(vertices, i, path, threshold):
            if path <= threshold:
                return Q(1)
            rem = tuple(j for j in vertices if i != j)
            return Q(1)/(1+sum(graph[i][j]*pruned(rem, j, path*budget[i][j], threshold)
                               for j in rem if graph[i][j]))

        brute = 0
        for key, coeff in grid.items():
            x = coeff
            for h, j in enumerate(key):
                x *= Q(phases[h])**(j if j <= n else j-2*n-1)
            brute += x
        full = Q(1)
        for i in range(2*n):
            vertices = tuple(range(i, 2*n))
            exact = ratio(vertices, i, 2*n)
            full /= exact
            for depth in (0, 1, 2, 4):
                require(abs(ratio(vertices, i, depth)-exact) <= Q(3, 2**depth),
                        "truncated deletion bound")
            for threshold in (Q(1, 256), Q(1, 65536), Q(1, 1 << 32)):
                value = pruned(vertices, i, Q(1), threshold)
                require((value-exact)**2 <= 9*threshold, "path pruned deletion")
        require(full == brute, "signed tilted matching sum")
    return total, balanced, len(grid)


def check_combined_integral():
    # Carry a complete example through node-by-node order-two Taylor
    # truncation, coordinate inclusion-exclusion, and Hermite integration.
    # The example uses a formal split at 1/2 to exercise nonempty subsets.
    # Constants exp((N-||a||^2)/2) and exp(||a||^2/2) cancel the common
    # normalization exp(N/2) when computing the unnormalized hafnian.
    b = matrix(4, lambda i, j: Q(i != j, 4))
    k = matrix(4, lambda i, j: b[i][j]-Q(3, 16))
    require(mv(k, (1,)*4) == (0,)*4, "rank-one projection")
    result = 0
    correction = 0
    for x, weight in [(Q(-3, 4), Q(1, 6)), (Q(0), Q(2, 3)), (Q(3, 4), Q(1, 6))]:
        # Gaussian nodes +-sqrt(3),0 with kept eigenvalue 3/4.
        a = (x,)*4
        exc = tuple(range(4)) if not x else ()
        through_subsets(a, k, 2, exc)
        if not x:
            coeff = gaussian_series(k, (0,)*4, (0,)*4, {i:(0,1) for i in range(4)}, 2)
            result += weight*sum(coeff)
            continue
        def expansion(omit):
            ell = tuple(-x if i == omit else 1/x-x for i in range(4))
            diag = tuple(0 if i == omit else 1/(x*x) for i in range(4))
            return scale(x**4, gaussian_series(
                k, ell, diag, {} if omit < 0 else {omit:(1,1/x)}, 2))
        base = expansion(-1)
        coeff = base
        for i in range(4):
            change = add(expansion(i), scale(-1, base))
            coeff = add(coeff, change)
            correction += weight*sum(change)
        require(coeff == direct_coefficients(a, k, 2), "node integral")
        result += weight*sum(coeff)
    require(correction == Q(-9, 256) and result == haf(b) == Q(3, 16),
            "combined computation")
    return result, correction


def solve_linear_system(a, b):
    # Exact elimination for the small constrained systems below.
    n = len(b)
    rows = [list(map(Q, r)) + [Q(y)] for r, y in zip(a, b)]
    for i in range(n):
        j = next(j for j in range(i, n) if rows[j][i])
        rows[i], rows[j] = rows[j], rows[i]
        rows[i] = [x/rows[i][i] for x in rows[i]]
        for r in range(n):
            if r != i and rows[r][i]:
                rows[r] = [x-rows[r][i]*y for x, y in zip(rows[r], rows[i])]
    return tuple(row[-1] for row in rows)


def check_cut_repair():
    # Two cliques plus a light perfect matching, balanced signs on each
    # clique. The two indicator vectors span the nearly stationary modes.
    m = 4
    n = 2*m
    ids = tuple(range(n))
    count = changed = 0
    for t in (Q(1, 37), Q(1, 1009)):
        b = matrix(n, lambda i, j: ((1-t)/(m-1) if i//m == j//m and i != j
                                    else t if abs(i-j) == m else Q(0)))
        for left in combinations(range(m), m//2):
            for right in combinations(range(m, n), m//2):
                s = tuple(1 if i in left+right else -1 for i in ids)
                c = matrix(n, lambda i, j: (1-s[i]*s[j])*b[i][j])
                d = tuple(1-sum(row) for row in c)
                generators = [tuple(int(i//m == h)*sign[i] for i in ids)
                              for h in (0, 1) for sign in ((1,)*n, s)]
                # Solve (I+C)v + U y = d, U^t v = 0.
                def aug(i, j):
                    if i < n and j < n:
                        return int(i == j)+c[i][j]
                    if i >= n and j >= n:
                        return 0
                    return generators[max(i, j)-n][min(i, j)]
                sol = solve_linear_system(matrix(n+4, aug), d+(0,)*4)
                v, coeff = sol[:n], sol[n:]
                changed += int(any(v))
                require(not any(mv(generators, v)), "cut orthogonality")
                residual = mv(tuple(zip(*generators)), coeff)
                v_clip = tuple(min(Q(1, 2), max(u, Q(-1, 2))) for u in v)
                require(v == v_clip, "small example clipping")
                z = matrix(n, lambda i, j: c[i][j]*(1+v[i]+v[j]))
                require(all(1-sum(z[i]) == residual[i]+d[i]*v[i] for i in ids),
                        "corrected cut residual")
                require(sum(abs(x) for x in residual) <= 4, "sample residual size")
                rect = [[z[i][j] for j in ids if s[j] < 0] for i in ids if s[i] > 0]
                for _ in range(2):
                    rect = [[x/max(Q(1), sum(row)) for x in row] for row in rect]
                    rect = list(zip(*rect))
                require(all(sum(row) <= 1 and min(row) >= 0
                            for row in rect+list(zip(*rect))), "trimmed lines")
                require(sum(map(sum, rect)) >= m-1, "sample trimmed mass")
                count += 1
    require((count, changed) == (72, 48), "cut controls")
    return count, changed


def main():
    print("Nonzero correction terms checked:", check_completion())
    print("Exact multiset prefix checks:", check_listing())
    print("Hermite weight identities and walk moments, rules:", check_hermite_weights())
    quadrature = [check_quadrature(i) for i in (1, 2)]
    require(quadrature == [0, Q(7, 2738)], "nontrivial integral controls")
    print("Tensor quadrature and direct pairing:", *quadrature)
    print("Full integral and nonzero correction:", *check_combined_integral())
    count, different = check_coupling()
    print("Coupled matrices:", count, "| distinct endpoint values:", *different)
    print("Half-degree binary matrices and those requiring trimming:", *check_half_degree())
    print("Dirac graphs, split cases and length-three repairs:", *check_graph_endpoint())
    print("Weighted cut check, perfect matching mass:", check_cut_averages())
    print("Balanced cut systems and nonzero corrections:", *check_cut_repair())
    print("Padded stochastic matrix permanent:", check_dummy_completion())
    print("Sparse matchings, balanced matchings and flux vectors:", *check_sparse_interaction())
    print("PASS: deterministic finite checks only.")


if __name__ == "__main__":
    main()
