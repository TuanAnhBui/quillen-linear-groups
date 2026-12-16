"""Equivariant discrete Morse coreduction for rigid G-complexes."""
import collections


def coreduction_matching(cells_raw, is_free, max_dim=5):
    """Compute a G-equivariant acyclic coreduction Morse matching on free cells.

    Args:
        cells_raw: dict {d: list of (stab, ifaces, signs, elts)} (1-based ifaces).
        is_free: dict {d: list of bool} indicating trivial G-stabilizer.
        max_dim: highest cell dimension to match (default 5).

    Returns:
        (critical, pairs): critical[d] is list of critical cell indices;
        pairs[d] is list of (v in dim d, u in dim d-1) matched pairs.
    """
    active = {d: set(range(len(cells_raw[d]))) for d in range(max_dim + 1)}
    critical = {d: [] for d in range(max_dim + 1)}
    pairs = {d: [] for d in range(1, max_dim + 1)}

    for d in range(max_dim, 0, -1):
        bd_counts = {}
        cofaces = {u: set() for u in active[d - 1]}
        for v in active[d]:
            _, ifaces, _, _ = cells_raw[d][v]
            cnt = {}
            for u0 in ifaces:
                u = u0 - 1
                if u in active[d - 1]:
                    cnt[u] = cnt.get(u, 0) + 1
            bd_counts[v] = cnt
            for u in cnt:
                cofaces[u].add(v)

        q_v = collections.deque([v for v in active[d] if len(bd_counts[v]) == 1])
        q_u = collections.deque([u for u in active[d - 1] if len(cofaces[u]) == 1])
        while active[d]:
            if q_v:
                v = q_v.popleft()
                if v not in active[d] or len(bd_counts[v]) != 1:
                    continue
                u, cnt = next(iter(bd_counts[v].items()))
                if cnt != 1 or u not in active[d - 1] or not is_free[d][v] or not is_free[d - 1][u]:
                    continue
                pairs[d].append((v, u))
                active[d].remove(v)
                active[d - 1].remove(u)
                for v2 in list(cofaces[u]):
                    if v2 in active[d]:
                        del bd_counts[v2][u]
                        if len(bd_counts[v2]) == 1:
                            q_v.append(v2)
                for u2 in bd_counts[v]:
                    if u2 in active[d - 1]:
                        cofaces[u2].discard(v)
                        if len(cofaces[u2]) == 1:
                            q_u.append(u2)
            elif q_u:
                u = q_u.popleft()
                if u not in active[d - 1] or len(cofaces[u]) != 1:
                    continue
                v = next(iter(cofaces[u]))
                if v not in active[d] or bd_counts[v].get(u, 0) != 1 or not is_free[d][v] or not is_free[d - 1][u]:
                    continue
                pairs[d].append((v, u))
                active[d].remove(v)
                active[d - 1].remove(u)
                for v2 in list(cofaces[u]):
                    if v2 in active[d]:
                        del bd_counts[v2][u]
                        if len(bd_counts[v2]) == 1:
                            q_v.append(v2)
                for u2 in bd_counts[v]:
                    if u2 in active[d - 1]:
                        cofaces[u2].discard(v)
                        if len(cofaces[u2]) == 1:
                            q_u.append(u2)
            else:
                free_vs = [v for v in active[d] if is_free[d][v]]
                if not free_vs:
                    critical[d].extend(active[d])
                    active[d].clear()
                    break
                v = free_vs[0]
                critical[d].append(v)
                active[d].remove(v)
                for u2 in bd_counts[v]:
                    if u2 in active[d - 1]:
                        cofaces[u2].discard(v)
                        if len(cofaces[u2]) == 1:
                            q_u.append(u2)
    critical[0].extend(active[0])
    return critical, pairs


def coreduction_from_gcomplex(gcomplex, max_dim=None):
    """Run G-equivariant coreduction Morse matching directly on a `GComplex`.

    Args:
        gcomplex: `GComplex` instance.
        max_dim: Highest dimension to match (defaults to `gcomplex.max_dim()`).

    Returns:
        Tuple `(critical, pairs)` from `coreduction_matching`.
    """
    if max_dim is None:
        max_dim = gcomplex.max_dim()
    cells_raw = {}
    is_free = {}
    for d in range(max_dim + 1):
        lvl = gcomplex.levels[d] if d < len(gcomplex.levels) else []
        cells_raw[d] = [
            (c["stab"], [i + 1 for i in c["ifaces"]], c["signs"], c["elts"])
            for c in lvl
        ]
        is_free[d] = [len(c["stab"]) == 1 for c in lvl]
    return coreduction_matching(cells_raw, is_free, max_dim=max_dim)
