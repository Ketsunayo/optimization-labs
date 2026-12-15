"""Участник 1: полный перебор и точное DP для ЛР5 и ЛР6

Объяснение, уравнения Беллмана и псевдокод - в 01_problem_exact_dp.ipynb
"""
from itertools import product
from common import *


# ---------- Полный перебор ----------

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


# ---------- Точное DP, ЛР5 ----------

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


# ---------- Точное DP, ЛР6 ----------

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
