"""Участник 2: жадный baseline (FFD / multi-order greedy) и Beam DP для ЛР5 и ЛР6

Объяснение, псевдокод и анализ компромиссов - в 02_greedy_beam_dp.ipynb
"""

from common import *

# ---------- ЛР5: First Fit Decreasing (FFD) ----------


def ffd_min_bins(inst):
    """ЛР5: First Fit Decreasing (FFD) с ограничением числа контейнеров B.
    Возвращает (f1, assign) или (None, None), если решение в B контейнерах не найдено.
    """
    order = sorted(range(inst.n), key=lambda i: inst.w[i], reverse=True)
    L = [0] * inst.B
    assign = [0] * inst.n

    for i in order:
        wi = inst.w[i]
        placed = False
        for b in range(inst.B):
            if L[b] + wi <= inst.C:
                L[b] += wi
                assign[i] = b
                placed = True
                break
        if not placed:
            return None, None

    return sum(1 for x in L if x > 0), assign


# ---------- ЛР5: Beam DP ----------


def beam_dp_min_bins(inst, beam_width=50, sort_items=True):
    """ЛР5: Beam DP по состояниям (i, отсортированные загрузки контейнеров).
    На каждом слое хранит не более beam_width лучших состояний по критерию
    (число использованных контейнеров, -сумма квадратов загрузок).
    Возвращает (f1, assign, layers) или (None, None, layers).
    """
    B, C = inst.B, inst.C
    order = (
        sorted(range(inst.n), key=lambda i: inst.w[i], reverse=True)
        if sort_items
        else list(range(inst.n))
    )
    start = (0,) * B
    layers = [{start: None}]

    def state_score(state):
        used = sum(1 for x in state if x > 0)
        compactness = sum(x * x for x in state)
        return (used, -compactness)

    for idx in order:
        wi = inst.w[idx]
        nxt = {}
        for state in layers[-1]:
            tried = set()
            for b in range(B):
                if state[b] in tried or state[b] + wi > C:
                    continue
                tried.add(state[b])
                new = list(state)
                new[b] += wi
                key = tuple(sorted(new, reverse=True))
                if key not in nxt:
                    nxt[key] = (state, state[b])

        if len(nxt) > beam_width:
            best_keys = sorted(nxt.keys(), key=state_score)[:beam_width]
            nxt = {k: nxt[k] for k in best_keys}

        layers.append(nxt)
        if not nxt:
            return None, None, layers

    final = layers[-1]
    used = lambda s: sum(1 for x in s if x > 0)
    best_state = min(final, key=used)

    # Восстановление раскладки: назад по слоям, затем вперёд по реальным контейнерам
    load_before = []
    s = best_state
    for step in range(inst.n, 0, -1):
        prev, lb = layers[step][s]
        load_before.append(lb)
        s = prev
    load_before.reverse()

    real = [0] * B
    assign = [0] * inst.n
    for step, lb in enumerate(load_before):
        item_idx = order[step]
        b = real.index(lb)
        real[b] += inst.w[item_idx]
        assign[item_idx] = b

    return used(best_state), assign, layers


# ---------- ЛР6: многокритериальный жадный baseline ----------


def greedy_pack(inst, order, bin_rule="first_fit", weights=(1.0, 1.0, 1.0)):
    """Жадная раскладка для заданного порядка грузов и правила выбора контейнера."""
    B, C = inst.B, inst.C
    L = [0] * B
    assign = [0] * inst.n

    for i in order:
        wi = inst.w[i]
        fits = [b for b in range(B) if L[b] + wi <= C]
        if not fits:
            return None

        if bin_rule == "first_fit":
            chosen = fits[0]
        elif bin_rule == "best_fit":
            chosen = min(fits, key=lambda b: (C - (L[b] + wi), b))
        elif bin_rule == "min_load":
            chosen = min(fits, key=lambda b: (L[b], lateness_cost(inst, i, b), b))
        elif bin_rule == "min_lateness":
            chosen = min(fits, key=lambda b: (lateness_cost(inst, i, b), L[b] == 0, b))
        elif bin_rule == "weighted":
            a1, a2, a3 = weights
            best_b, best_score = None, None
            for b in fits:
                df1 = 1 if L[b] == 0 else 0
                df2 = lateness_cost(inst, i, b)
                new_L = L.copy()
                new_L[b] += wi
                new_f3 = max(new_L) - min(new_L)
                score = a1 * df1 + a2 * df2 + a3 * new_f3
                if best_score is None or score < best_score:
                    best_score, best_b = score, b
            chosen = best_b
        else:
            raise ValueError(f"неизвестное правило: {bin_rule}")

        L[chosen] += wi
        assign[i] = chosen

    return assign


def greedy_pareto(inst):
    """ЛР6: получение приближённого Парето-фронта серией жадных эвристик.
    Возвращает список пар ((f1, f2, f3), assign).
    """
    n = inst.n
    orders = [
        sorted(range(n), key=lambda i: -inst.w[i]),  # вес по убыванию
        sorted(
            range(n), key=lambda i: (inst.d[i], -inst.p[i], -inst.w[i])
        ),  # срок по возрастанию
        sorted(
            range(n), key=lambda i: (-inst.p[i], inst.d[i], -inst.w[i])
        ),  # приоритет по убыванию
        sorted(
            range(n), key=lambda i: (-inst.p[i] * inst.w[i], inst.d[i])
        ),  # приоритет * вес
        sorted(range(n), key=lambda i: inst.w[i]),  # вес по возрастанию
    ]
    rules = [
        ("first_fit", None),
        ("best_fit", None),
        ("min_load", None),
        ("min_lateness", None),
        ("weighted", (50.0, 1.0, 0.1)),
        ("weighted", (50.0, 0.1, 1.0)),
        ("weighted", (10.0, 1.0, 1.0)),
        ("weighted", (0.0, 1.0, 0.5)),
        ("weighted", (0.0, 0.2, 1.0)),
    ]

    sols = []
    for order in orders:
        for rule, wts in rules:
            assign = greedy_pack(
                inst, order, bin_rule=rule, weights=wts or (1.0, 1.0, 1.0)
            )
            if assign is not None:
                sols.append((evaluate(inst, assign), assign))

    return pareto_filter(sols)


# ---------- ЛР6: многокритериальный Beam DP ----------


def _crowding_select(pf_items, k):
    """Отбор k наиболее разнообразных точек из Парето-фронта по crowding distance."""
    m = len(pf_items)
    if m <= k:
        return [state for _, state in pf_items]

    dist = [0.0] * m
    for obj in range(3):
        idx_sorted = sorted(range(m), key=lambda j: pf_items[j][0][obj])
        dist[idx_sorted[0]] = float("inf")
        dist[idx_sorted[-1]] = float("inf")
        lo = pf_items[idx_sorted[0]][0][obj]
        hi = pf_items[idx_sorted[-1]][0][obj]
        span = hi - lo
        if span == 0:
            continue
        for pos in range(1, m - 1):
            prev_v = pf_items[idx_sorted[pos - 1]][0][obj]
            next_v = pf_items[idx_sorted[pos + 1]][0][obj]
            dist[idx_sorted[pos]] += (next_v - prev_v) / span

    chosen_idx = sorted(range(m), key=lambda j: dist[j], reverse=True)[:k]
    return [pf_items[j][1] for j in chosen_idx]


def _select_beam_pareto(nxt, beam_width):
    """Многокритериальный отбор до beam_width состояний с использованием pareto_filter."""
    if len(nxt) <= beam_width:
        return nxt

    items = [
        ((sum(1 for x in L if x > 0), late, max(L) - min(L)), L)
        for L, late in nxt.items()
    ]
    pf = pareto_filter(items)

    if len(pf) >= beam_width:
        kept_states = _crowding_select(pf, beam_width)
        return {L: nxt[L] for L in kept_states}

    kept = {L for _, L in pf}
    rest = [(c, L) for c, L in items if L not in kept]

    max_f1 = max(c[0] for c, _ in items) or 1
    max_f2 = max(c[1] for c, _ in items) or 1
    max_f3 = max(c[2] for c, _ in items) or 1

    queues = [
        sorted(rest, key=lambda x: (x[0][0], -sum(v * v for v in x[1]), x[0][1])),
        sorted(rest, key=lambda x: (x[0][1], x[0][0], x[0][2])),
        sorted(rest, key=lambda x: (x[0][2], x[0][1], x[0][0])),
        sorted(
            rest, key=lambda x: x[0][0] / max_f1 + x[0][1] / max_f2 + x[0][2] / max_f3
        ),
    ]
    ptrs = [0] * len(queues)
    q_idx = 0
    while len(kept) < beam_width:
        q = queues[q_idx]
        while ptrs[q_idx] < len(q) and q[ptrs[q_idx]][1] in kept:
            ptrs[q_idx] += 1
        if ptrs[q_idx] < len(q):
            kept.add(q[ptrs[q_idx]][1])
            ptrs[q_idx] += 1
        q_idx = (q_idx + 1) % len(queues)
        if all(ptrs[j] >= len(queues[j]) for j in range(len(queues))):
            break

    return {L: nxt[L] for L in kept}


def beam_dp_pareto(inst, beam_width=50, sort_items=True):
    """ЛР6: приближённый Парето-фронт по (f1, f2, f3) методом Beam DP.
    Возвращает (фронт: список ((f1, f2, f3), assign), всего сохранённых состояний).
    """
    B, C = inst.B, inst.C
    order = (
        sorted(range(inst.n), key=lambda i: (-inst.w[i], inst.d[i], -inst.p[i]))
        if sort_items
        else list(range(inst.n))
    )
    start = (0,) * B
    g = {start: 0}
    parents = []
    total_states = 0

    for i in order:
        wi = inst.w[i]
        nxt, par = {}, {}
        for state, late in g.items():
            for b in range(B):
                if state[b] + wi > C:
                    continue
                new = list(state)
                new[b] += wi
                new = tuple(new)
                cost = late + lateness_cost(inst, i, b)
                if new not in nxt or cost < nxt[new]:
                    nxt[new] = cost
                    par[new] = (state, b)

        if not nxt:
            return [], total_states

        if len(nxt) > beam_width:
            nxt = _select_beam_pareto(nxt, beam_width)
            par = {k: par[k] for k in nxt}

        parents.append(par)
        total_states += len(nxt)
        g = nxt

    candidates = [
        ((sum(1 for x in L if x > 0), late, max(L) - min(L)), L)
        for L, late in g.items()
    ]
    front = []
    for crit, L in pareto_filter(candidates):
        assign = [0] * inst.n
        s = L
        for step in range(inst.n - 1, -1, -1):
            i = order[step]
            s, assign[i] = parents[step][s]
        front.append((crit, assign))

    return front, total_states
