"""Методы решения: перебор, жадные правила, DP по маскам, Beam DP и точный метод с отсевом по ценам

Все методы получают Week и возвращают план [(день, (пациенты)), ...]
Объяснения - в 03_problem_exact_dp.ipynb (перебор, DP), 04_greedy_beam_lp.ipynb (остальное)
"""
from itertools import product
import math
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, vstack

from planning import (feasible_sets, fits, load, patient_costs, plan_cost, set_overtime)


# ---------- полный перебор ----------

def brute_force(week, H):
    """Каждого пациента пробуем в каждую из B = R*H операционных, всего B^n вариантов"""
    n, B = week.n, week.R * H
    C = patient_costs(week, H)
    best, best_plan = math.inf, None
    for where in product(range(B), repeat=n):
        rooms = {}
        for i, b in enumerate(where):
            rooms.setdefault(b, []).append(i)
        if any(len(s) > 1 and not fits(week, week.m[s].sum(), week.v[s].sum()) for s in rooms.values()):
            continue
        cost = sum(C[i][b // week.R] for i, b in enumerate(where))
        if week.lam:
            cost += week.lam * set_overtime(week, list(rooms.values())).sum()
        if cost < best - 1e-9:
            best = cost
            best_plan = [(b // week.R + 1, tuple(s)) for b, s in sorted(rooms.items())]
    return best_plan


# ---------- жадные правила ----------

GREEDY_RULES = {
    # в каком порядке брать пациентов
    "сначала онкология": lambda w, i: (-w.p[i], w.d[i], -w.m[i]),
    "у кого ближе срок": lambda w, i: (w.d[i], -w.p[i], w.m[i]),
    "сначала короткие": lambda w, i: load(w, w.m[i], w.v[i]) / w.p[i],
}


def greedy(week, rule):
    """Берём пациентов по очереди, каждого пишем в самый ранний день, где он влезает
    (в самую заполненную из подходящих операционных). Решение больше не пересматриваем
    """
    key = GREEDY_RULES[rule]
    days = []   # days[t] - операционные дня t+1, каждая [M, V, пациенты]
    for i in sorted(range(week.n), key=lambda i: key(week, i)):
        t = 0
        while True:
            if t == len(days):
                days.append([])
            ok = [r for r in days[t] if fits(week, r[0] + week.m[i], r[1] + week.v[i])]
            if ok:
                room = max(ok, key=lambda r: load(week, r[0], r[1]))
            elif len(days[t]) < week.R:
                room = [0.0, 0.0, ()]
                days[t].append(room)
            else:
                t += 1
                continue
            room[0] += week.m[i]
            room[1] += week.v[i]
            room[2] += (i,)
            break
    return [(t + 1, r[2]) for t, rooms in enumerate(days) for r in rooms]


def greedy_smart(week, ahead=1):
    """Самое хитрое правило, которое мы придумали. Заполняем день за днём:
    сначала те, у кого срок истекает сегодня или завтра, потом короткие и срочные
    """
    left, plan, day = set(range(week.n)), [], 0
    size = load(week, week.m, week.v) / week.p
    while left:
        day += 1
        rooms = []
        hot = sorted((i for i in left if week.d[i] <= day + ahead), key=lambda i: (week.d[i], size[i]))
        rest = sorted((i for i in left if week.d[i] > day + ahead), key=lambda i: size[i])
        for i in hot + rest:
            ok = [r for r in rooms if fits(week, r[0] + week.m[i], r[1] + week.v[i])]
            if ok:
                room = max(ok, key=lambda r: load(week, r[0], r[1]))
            elif len(rooms) < week.R:
                room = [0.0, 0.0, ()]
                rooms.append(room)
            else:
                continue
            room[0] += week.m[i]
            room[1] += week.v[i]
            room[2] += (i,)
            left.discard(i)
        plan += [(day, r[2]) for r in rooms]
    return plan


# ---------- точное DP по маскам ----------

def dp_masks(week, info=None):
    """Заполняем операционные по очереди: все в день 1, потом все в день 2 и т.д.
    Состояние - маска уже записанных пациентов, значение - наименьшая стоимость
    Переход - выбрать набор для следующей операционной
    """
    n, full = week.n, (1 << week.n) - 1
    C = patient_costs(week, n + 1)
    sets = feasible_sets(week)
    extra = week.lam * set_overtime(week, sets) if week.lam else np.zeros(len(sets))
    items = []
    for s, e in zip(sets, extra):
        mask = sum(1 << i for i in s)
        # кого ещё можно добавить к набору. Если такой пациент не записан, набор неплотный:
        # выгоднее взять его сейчас, чем потом (верно, пока переработка бесплатная)
        M, V = week.m[list(s)].sum(), week.v[list(s)].sum()
        more = 0
        if week.lam == 0:
            more = sum(1 << i for i in range(n)
                       if not mask >> i & 1 and fits(week, M + week.m[i], V + week.v[i]))
        items.append((mask, more, C[list(s)].sum(0) + e, s))

    layer, history, states = {0: 0.0}, [], 1
    best, best_end = math.inf, None
    while layer:
        day = len(history) // week.R + 1
        nxt, parent = {}, {}
        for mask, cost in layer.items():
            free = full & ~mask
            for s_mask, more, s_cost, s in items:
                if s_mask & mask or more & free:
                    continue
                new, c = mask | s_mask, cost + s_cost[day - 1]
                if c < nxt.get(new, math.inf):   # в этот набор записанных пришли дешевле
                    nxt[new] = c
                    parent[new] = (mask, s)
        history.append(parent)
        states += len(nxt)
        done = nxt.pop(full, math.inf)
        if done < best:
            best, best_end = done, len(history)
        layer = {mask: c for mask, c in nxt.items() if c < best}
    if info is not None:
        info["states"] = states
    plan, mask = [], full
    for b in range(best_end - 1, -1, -1):        # восстанавливаем план с конца
        mask, s = history[b][mask]
        plan.append((b // week.R + 1, s))
    return plan[::-1]


# ---------- Beam DP ----------

def _finish_greedy(week, C, left, first_room, order):
    """Для каждого состояния (строка left - кто ещё не записан) дописываем оставшихся жадно
    и возвращаем, сколько это добавит к стоимости. Считаем сразу для всех состояний
    """
    L, rooms = len(left), week.n
    M, V, add = np.zeros((L, rooms)), np.zeros((L, rooms)), np.zeros(L)
    day = (first_room + np.arange(rooms)) // week.R      # день каждой следующей операционной, с 0
    for i in order:
        rows = np.flatnonzero(left[:, i])
        if len(rows) == 0:
            continue
        M2, V2 = M[rows] + week.m[i], V[rows] + week.v[i]
        room = (fits(week, M2, V2) | (M[rows] == 0)).argmax(1)   # первая, куда влезает
        at = np.arange(len(rows))
        M[rows, room], V[rows, room] = M2[at, room], V2[at, room]
        add[rows] += C[i][day[room]]
    return add


def beam_dp(week, K=50, wide=20, sets=None):
    """То же DP по операционным, но после каждой операционной оставляем K лучших состояний
    Оценка состояния = сколько уже потрачено + сколько выйдет, если дописать остальных жадно
    Чтобы не дописывать всех, сначала грубо отбираем K*wide состояний
    """
    n = week.n
    C = patient_costs(week, 2 * n)
    sets = sets or feasible_sets(week)
    X = np.zeros((len(sets), n), np.float32)             # X[j][i] = 1, если пациент i в наборе j
    for j, s in enumerate(sets):
        X[j, list(s)] = 1
    in_set = X > 0
    cost_by_day = X @ C                                   # стоимость набора в каждый день
    if week.lam:
        cost_by_day = cost_by_day + week.lam * set_overtime(week, sets)[:, None]
    M, V = X @ week.m, X @ week.v
    more = (fits(week, M[:, None] + week.m, V[:, None] + week.v) & ~in_set).astype(np.float32)
    if week.lam:
        more[:] = 0
    size = load(week, week.m, week.v) / week.p
    code = np.random.default_rng(0).random(n)             # "отпечаток" набора записанных пациентов

    done, cost, history = np.zeros((1, n), bool), np.zeros(1), []
    best = (math.inf, None)
    while True:
        b = len(history)
        t = b // week.R                                   # день с нуля
        d32 = done.astype(np.float32)
        ok = (d32 @ X.T < 0.5) & ((1 - d32) @ more.T < 0.5)   # никто не записан дважды, набор плотный
        frm, use = np.nonzero(ok)
        new_cost = cost[frm] + cost_by_day[use, t]
        # одинаковые наборы записанных склеиваем, оставляем самый дешёвый
        key = np.round((done @ code)[frm] + (in_set @ code)[use], 9)
        idx = np.lexsort((new_cost, key))
        idx = idx[np.r_[True, np.diff(key[idx]) > 1e-8]]
        frm, use, new_cost = frm[idx], use[idx], new_cost[idx]
        new = done[frm] | in_set[use]

        full = new.all(1)
        if full.any():
            j = np.where(full, new_cost, np.inf).argmin()
            if new_cost[j] < best[0]:
                best = (new_cost[j], (b, frm[j], use[j]))
        keep = np.flatnonzero(~full & (new_cost < best[0]))
        if len(keep) == 0:
            break
        # порядок для дописывания: сначала у кого горит срок, потом короткие и срочные
        day = (b + 1) // week.R + 1
        order = sorted(range(n), key=lambda i: (week.d[i] > day + 1,
                                                (week.d[i], size[i]) if week.d[i] <= day + 1 else (size[i],)))
        if len(keep) > K * wide:
            rest = ~new[keep][:, order]
            queue = np.cumsum(rest * week.m[order], 1) - rest * week.m[order] / 2
            when = np.minimum((b + 1 + queue / week.T) / week.R, C.shape[1] - 1).astype(int)
            rough = new_cost[keep] + (rest * C[np.array(order)[None, :], when]).sum(1)
            keep = keep[np.argpartition(rough, K * wide)[:K * wide]]
        if len(keep) > K:
            score = new_cost[keep] + _finish_greedy(week, C, ~new[keep], b + 1, order)
            keep = keep[np.argpartition(score, K)[:K]]
        history.append((frm[keep], use[keep]))
        done, cost = new[keep], new_cost[keep]

    b, state, last = best[1]
    plan = [(b // week.R + 1, sets[last])]
    for b in range(b - 1, -1, -1):
        frm, use = history[b]
        plan.append((b // week.R + 1, sets[use[state]]))
        state = frm[state]
    return plan[::-1]


# ---------- точный метод: линейная релаксация, цены и отсев ----------

def _model(week, sets, H):
    """Задача о выборе наборов: x[j,t] = 1, если набор j работает в день t+1
    Возвращает стоимости и две матрицы: "каждый пациент один раз" и "не больше R в день"
    """
    n, N = week.n, len(sets)
    C = patient_costs(week, H)
    who = np.concatenate([np.array(s) for s in sets])
    which = np.repeat(np.arange(N), [len(s) for s in sets])
    W = np.zeros((N, H))
    np.add.at(W, which, C[who])
    if week.lam:
        W += week.lam * set_overtime(week, sets)[:, None]
    rows = np.tile(who, H)
    cols = (which[None, :] + N * np.arange(H)[:, None]).ravel()
    once = csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, N * H))
    rooms = csc_matrix((np.ones(N * H), (np.repeat(np.arange(H), N), np.arange(N * H))), shape=(H, N * H))
    return W.T.ravel(), once, rooms


def lp_bound(week, sets, H):
    """Линейная релаксация: разрешаем дробные x. Возвращает нижнюю границу и цены
    price[i] - во сколько обходится записать пациента i, rent[t] - цена места в день t+1
    """
    w, once, rooms = _model(week, sets, H)
    lp = linprog(w, A_ub=rooms, b_ub=np.full(H, week.R), A_eq=once, b_eq=np.ones(week.n),
                 bounds=(0, None), method="highs")
    return lp.fun, lp.eqlin.marginals, -lp.ineqlin.marginals


def solve_exact(week, sets=None, info=None, time_limit=120, H=None):
    """Точное решение
    1. линейная релаксация даёт нижнюю границу LB и цены
    2. по ценам считаем переплату каждого набора: на сколько план с ним хуже LB
    3. наборы с большой переплатой в лучшем плане быть не могут - выкидываем
    4. среди оставшихся выбираем лучший план методом ветвей и границ (HiGHS)
    H - сколько дней рассматриваем, обычно на день больше, чем понадобилось хитрому правилу
    """
    sets = sets or feasible_sets(week)
    start = greedy_smart(week)
    best_plan, best = start, plan_cost(week, start)        # какой-нибудь план уже есть
    H = H or max(day for day, _ in start) + 1
    w, once, rooms = _model(week, sets, H)
    LB, price, rent = lp_bound(week, sets, H)
    overpay = w - once.T @ price + rooms.T @ rent          # приведённая стоимость, всегда >= 0
    allow, tried = max(0.004 * LB, 0.5), 0
    while True:
        keep = np.flatnonzero(overpay <= min(allow, best - LB) + 1e-7)
        tried = len(keep)
        A = vstack([once[:, keep], rooms[:, keep]]).tocsc()
        low = np.r_[np.ones(week.n), np.zeros(H)]
        high = np.r_[np.ones(week.n), np.full(H, week.R)]
        res = milp(w[keep], constraints=LinearConstraint(A, low, high), integrality=np.ones(len(keep)),
                   bounds=Bounds(0, 1), options=dict(time_limit=time_limit, mip_rel_gap=0))
        if res.x is not None and res.fun < best - 1e-7:
            best = res.fun
            best_plan = [(int(j // len(sets)) + 1, sets[j % len(sets)]) for j in keep[res.x > 0.5]]
        if best - LB <= allow + 1e-7:                      # ничего нужного не выкинули - ответ точный
            break
        allow = min(2 * allow, best - LB)
    if info is not None:
        # самая маленькая переплата в день H + 1, место там бесплатное
        # если она не меньше best - LB, лучшему плану столько дней не нужно
        next_day = (once[:, :len(sets)].T @ (patient_costs(week, H + 1)[:, H] - price)).min()
        info.update(LB=LB, price=price, rent=rent, columns=len(w), kept=tried, sets=len(sets), overpay=overpay,
                    H=H, proved=res.status == 0, limit=min(allow, best - LB), next_day=next_day)
    return sorted(best_plan)


def solve_ilp(week, sets=None, time_limit=120, info=None):
    """Для сравнения: та же задача сразу в солвер, без цен и отсева"""
    sets = sets or feasible_sets(week)
    H = max(day for day, _ in greedy_smart(week)) + 1
    w, once, rooms = _model(week, sets, H)
    res = milp(w, constraints=LinearConstraint(vstack([once, rooms]).tocsc(), np.r_[np.ones(week.n), np.zeros(H)],
                                               np.r_[np.ones(week.n), np.full(H, week.R)]),
               integrality=np.ones(len(w)), bounds=Bounds(0, 1),
               options=dict(time_limit=time_limit, mip_rel_gap=0))
    if info is not None:
        info["proved"] = res.status == 0
    if res.x is None:
        return None
    return sorted((int(j // len(sets)) + 1, sets[j % len(sets)]) for j in np.flatnonzero(res.x > 0.5))
