""
import heapq
def plan_ahead(loads, budget):
    if budget.write_bytes is None or not any(t.size for l in loads for t in l.tiles): return (), ()
    R = budget.runs; free = [(-1, c) for c in range(budget.cores)]; cells = []; start = 0; rel = []; T = budget.transfer_bytes is not None
    for i, l in enumerate(loads):
        E = len(l.intervals); order = sorted(range(len(l.tiles)), key=lambda t: (l.tiles[t].first, t)); free.sort(); own = [0] * len(l.tiles)
        for k, t in enumerate(order):
            f, c = free[k]; own[t] = c; free[k] = (start + (R - 1) * E + l.tiles[t].last, c)
            if l.tiles[t].size: rel.append((f + 1, start + l.tiles[t].first, i, t))
        cells.append(tuple(own)); start += R * E
    rel.sort(); q = []; p = 0; at = 0; W = []; left = {(i, t): loads[i].tiles[t].size for _a, _d, i, t in rel}
    for i, l in enumerate(loads):
        E = len(l.intervals)
        for r in range(R):
            for e, iv in enumerate(l.intervals):
                while p < len(rel) and rel[p][0] <= at: heapq.heappush(q, rel[p][1:]); p += 1
                while q and q[0][0] <= at: d, j, t = heapq.heappop(q); W.append(Write(j, t, left[j, t], i, r, e, False)); left[j, t] = 0
                room = budget.room(iv.passes, moved_beside(l.intervals, R, r, e) if T else 0)
                while q and room > 0:
                    d, j, t = q[0]; z = left[j, t]; part = z if z <= room else room // budget.row_bytes * budget.row_bytes
                    if part: W.append(Write(j, t, part, i, r, e, True)); left[j, t] -= part; room -= part
                    if left[j, t]: break
                    heapq.heappop(q)
                at += 1
    return tuple(cells), tuple(W)
