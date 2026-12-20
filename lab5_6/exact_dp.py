"""Участник 1: полный перебор и точное DP для ЛР5 и ЛР6

Объяснение, уравнения Беллмана и псевдокод - в 01_problem_exact_dp.ipynb
"""
from itertools import product
from common import *


# полный перебор

def brute_force_min_bins(inst):
    """ЛР5: перебираем все B^n раскладок, ищем минимум контейнеров
    Возвращает (число контейнеров, раскладка) или (None, None), если не влезает
    """
    best, best_assign = None, None
    for assign in product(range(inst.B), repeat=inst.n):
        L = [0] * inst.B
        ok = True
        for i, b in enumerate(assign):
            L[b] += inst.w[i]
            if L[b] > inst.C:  # перегруз - дальше не смотрим
                ok = False
                break
        if ok:
            k = sum(1 for x in L if x > 0)
            if best is None or k < best:
                best, best_assign = k, list(assign)
    return best, best_assign


def brute_force_pareto(inst):
    """ЛР6: перебираем все B^n раскладок, оставляем Парето-фронт
    Возвращает список пар ((f1, f2, f3), раскладка)
    """
    sols = []
    for assign in product(range(inst.B), repeat=inst.n):
        assign = list(assign)
        if check_constraints(inst, assign)[0]:
            sols.append((evaluate(inst, assign), assign))
    return pareto_filter(sols)


# точное DP, ЛР5

def dp_min_bins(inst):
    """ЛР5: точное DP по состояниям (i, загрузки контейнеров)

    Контейнеры одинаковые, поэтому загрузки храним отсортированными:
    (7, 3) и (3, 7) - одно состояние
    Возвращает (число контейнеров, раскладка, слои состояний)
    """
    B, C = inst.B, inst.C
    start = (0,) * B
    # layers[i] - словарь: состояние после i грузов -> (откуда пришли, загрузка
    # контейнера, в который положили груз i, до добавления)
    layers = [{start: None}]
    for wi in inst.w:
        nxt = {}
        for state in layers[-1]:
            tried = set()
            for b in range(B):
                # два контейнера с одинаковой загрузкой дают одно и то же - пробуем один
                if state[b] in tried or state[b] + wi > C:
                    continue
                tried.add(state[b])
                new = list(state)
                new[b] += wi
                key = tuple(sorted(new, reverse=True))
                if key not in nxt:  # такое состояние уже есть - вторую копию не храним
                    nxt[key] = (state, state[b])
        layers.append(nxt)

    final = layers[-1]
    if not final:  # ни одна раскладка не влезла в B контейнеров
        return None, None, layers
    used = lambda s: sum(1 for x in s if x > 0)
    best_state = min(final, key=used)

    # восстановление: идём назад и узнаём, в контейнер с какой загрузкой клали каждый груз
    load_before = []
    s = best_state
    for i in range(inst.n, 0, -1):
        prev, lb = layers[i][s]
        load_before.append(lb)
        s = prev
    load_before.reverse()
    # проходим вперёд и раскладываем по настоящим контейнерам
    real = [0] * B
    assign = []
    for i, lb in enumerate(load_before):
        b = real.index(lb)
        real[b] += inst.w[i]
        assign.append(b)
    return used(best_state), assign, layers


# точное DP, ЛР6

def dp_pareto(inst):
    """ЛР6: точный Парето-фронт по (f1, f2, f3)

    Контейнеры уходят в разное время, поэтому загрузки не сортируем
    В каждом состоянии (i, загрузки) храним только минимальное f2 - это безопасно,
    потому что f1 и f3 зависят только от итоговых загрузок
    Возвращает (фронт: список ((f1, f2, f3), раскладка), всего состояний)
    """
    B, C = inst.B, inst.C
    start = (0,) * B
    g = {start: 0}   # состояние -> минимальное f2 первых i грузов
    parents = []     # parents[i][состояние] = (откуда пришли, номер контейнера для груза i)
    for i, wi in enumerate(inst.w):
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
        parents.append(par)
        g = nxt
    # каждое конечное состояние даёт одну точку (f1, f2, f3)
    candidates = [((sum(1 for x in L if x > 0), late, max(L) - min(L)), L)
                  for L, late in g.items()]
    front = []
    for crit, L in pareto_filter(candidates):
        assign = [0] * inst.n
        s = L
        for i in range(inst.n - 1, -1, -1):
            s, assign[i] = parents[i][s]
        front.append((crit, assign))
    return front, sum(len(p) for p in parents)


# DP по маскам (как в условии)

def dp_masks_min_bins(inst):
    """ЛР5: DP по маскам

    mask - какие грузы уже разложены (бит i равен 1, если груз i уложен)
    dp[mask] = (k, L): k - сколько контейнеров открыто, L - загрузка последнего открытого
    Грузы кладём по одному в последний открытый контейнер, если не влезает - открываем новый
    Из всех способов прийти в mask берём лучшую пару: меньше k, при равном k меньше L
    Время O(n * 2^n), от величины весов не зависит
    Возвращает (число контейнеров, раскладка, число масок) или (None, None, число масок)
    """
    n, C = inst.n, inst.C
    size = 1 << n
    if n == 0 or max(inst.w) > C:
        return None, None, size
    WORST = (n + 1, 0)
    dp = [WORST] * size
    parent = [None] * size
    dp[0] = (1, 0)  # открыт один пустой контейнер
    for mask in range(size):
        k, L = dp[mask]
        for j in range(n):
            if mask >> j & 1:
                continue
            w = inst.w[j]
            new = (k, L + w) if L + w <= C else (k + 1, w)
            nxt = mask | 1 << j
            if new < dp[nxt]:
                dp[nxt] = new
                parent[nxt] = (mask, j)
    k = dp[size - 1][0]
    if k > inst.B:
        return None, None, size
    # восстановление: порядок, в котором клали грузы, потом раскладываем заново
    order, mask = [], size - 1
    while mask:
        mask, j = parent[mask]
        order.append(j)
    order.reverse()
    assign, cur, load = [0] * n, 0, 0
    for j in order:
        if load + inst.w[j] > C:
            cur, load = cur + 1, 0
        load += inst.w[j]
        assign[j] = cur
    return k, assign, size


def dp_masks_pareto(inst):
    """ЛР6: DP по маскам, как в условии - состояние (mask, загрузки контейнеров)

    Из состояния можно положить любой ещё не разложенный груз в любой контейнер
    В каждом состоянии храним минимальное f2 (как в dp_pareto)
    Возвращает (фронт: список ((f1, f2, f3), раскладка), всего состояний)
    """
    n, B, C = inst.n, inst.B, inst.C
    start = (0, (0,) * B)
    layer = {start: 0}
    parent = {}
    total = 1
    for _ in range(n):  # за один шаг укладываем ещё один груз
        nxt = {}
        for (mask, L), late in layer.items():
            for j in range(n):
                if mask >> j & 1:
                    continue
                for b in range(B):
                    if L[b] + inst.w[j] > C:
                        continue
                    new_L = list(L)
                    new_L[b] += inst.w[j]
                    key = (mask | 1 << j, tuple(new_L))
                    cost = late + lateness_cost(inst, j, b)
                    if key not in nxt or cost < nxt[key]:
                        nxt[key] = cost
                        parent[key] = ((mask, L), j, b)
        total += len(nxt)
        layer = nxt

    candidates = [((sum(1 for x in L if x > 0), late, max(L) - min(L)), (mask, L))
                  for (mask, L), late in layer.items()]
    front = []
    for crit, key in pareto_filter(candidates):
        assign = [0] * n
        while key != start:
            key, j, b = parent[key]
            assign[j] = b
        front.append((crit, assign))
    return front, total
