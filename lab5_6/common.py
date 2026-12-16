"""Общий модуль ЛР5-6 (многокритериальная упаковка контейнеров)

Здесь лежит то, что нужно всем ноутбукам команды:
- формат задачи (Instance) и формат решения (assign)
- генератор случайных задач
- проверка ограничений
- критерии f1, f2, f3
- проверка Парето-доминирования и фильтр Парето

Подключение в ноутбуке: from common import *
"""
from dataclasses import dataclass
from numbers import Integral
import math
import random


# формат задачи

@dataclass
class Instance:
    w: list  # веса грузов, целые числа
    p: list  # приоритеты грузов: 1 - обычный, 2 - важный, 3 - срочный
    d: list  # срок груза: к какому часу он должен уехать
    C: int   # вместимость одного контейнера (у всех одинаковая)
    t: list  # время отправки каждого контейнера, его длина = B

    @property
    def n(self):
        return len(self.w)  # число грузов

    @property
    def B(self):
        return len(self.t)  # число доступных контейнеров


# формат решения: список assign длины n
# assign[i] = номер контейнера (0..B-1), в который положили груз i
# пример: assign = [0, 1, 0] - грузы 0 и 2 в контейнере 0, груз 1 в контейнере 1


def random_instance(n, B, seed=0, w_range=(10, 60), fill=0.85, step=10):
    """Случайная задача
    веса - целые из w_range
    C подбирается так, чтобы все грузы занимали примерно fill (85%) от всех B контейнеров,
    то есть место есть, но впритык - иначе задача неинтересная
    контейнеры уходят в моменты step, 2*step, ..., B*step (часы)
    срок каждого груза - случайный час между первой и последней отправкой
    """
    rnd = random.Random(seed)
    w = [rnd.randint(*w_range) for _ in range(n)]
    C = max(max(w), math.ceil(sum(w) / (B * fill)))
    p = [rnd.randint(1, 3) for _ in range(n)]
    t = [step * (b + 1) for b in range(B)]
    d = [rnd.randint(t[0], t[-1]) for _ in range(n)]
    return Instance(w=w, p=p, d=d, C=C, t=t)


# ограничения
def loads(inst, assign):
    """Загрузка каждого контейнера (сумма весов грузов в нём)"""
    L = [0] * inst.B
    for i, b in enumerate(assign):
        L[b] += inst.w[i]
    return L


def check_constraints(inst, assign):
    """Возвращает (True, "") если решение допустимо, иначе (False, причина)

    1) каждый груз лежит ровно в одном контейнере - в формате assign это так
       по построению, проверяем только что у каждого груза есть номер
    2) номер контейнера от 0 до B-1 - значит контейнеров не больше B
    3) загрузка каждого контейнера не больше C
    """
    if assign is None:
        return False, "распределение отсутствует"
    try:
        size = len(assign)
    except TypeError:
        return False, "распределение должно быть последовательностью"
    if size != inst.n:
        return False, "не у каждого груза есть контейнер"
    for i, b in enumerate(assign):
        if isinstance(b, bool) or not isinstance(b, Integral):
            return False, f"груз {i}: номер контейнера должен быть целым числом"
        if not (0 <= b < inst.B):
            return False, f"груз {i}: нет контейнера с номером {b}"
    for b, L in enumerate(loads(inst, assign)):
        if L > inst.C:
            return False, f"контейнер {b} перегружен: {L} > {inst.C}"
    return True, ""


# критерии (все минимизируем)

def lateness_cost(inst, i, b):
    """Штраф за груз i в контейнере b: часы опоздания * приоритет"""
    return inst.p[i] * max(0, inst.t[b] - inst.d[i])


def f1(inst, assign):
    """Число использованных (непустых) контейнеров"""
    return sum(1 for L in loads(inst, assign) if L > 0)


def f2(inst, assign):
    """Суммарное взвешенное опоздание"""
    return sum(lateness_cost(inst, i, b) for i, b in enumerate(assign))


def f3(inst, assign):
    """Дисбаланс: самый загруженный контейнер минус самый пустой (пустой = 0)"""
    L = loads(inst, assign)
    return max(L) - min(L)


def evaluate(inst, assign):
    """Вектор критериев (f1, f2, f3)"""
    return (f1(inst, assign), f2(inst, assign), f3(inst, assign))


# парето

def dominates(a, b):
    """a доминирует b: a не хуже по всем критериям и строго лучше хотя бы по одному"""
    if len(a) != len(b):
        raise ValueError("Векторы критериев должны иметь одинаковую длину")
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))

def pareto_filter(solutions):
    """Оставляет только недоминируемые решения

    solutions - список пар (вектор критериев, решение)
    решения с одинаковым вектором критериев склеиваются в одно
    """
    unique = {}
    for crit, sol in solutions:
        unique.setdefault(tuple(crit), sol)
    pts = list(unique.items())
    front = [(c, s) for c, s in pts if not any(dominates(o, c) for o, _ in pts)]
    return sorted(front)

def pareto_set(solutions):
    """Все различные недоминируемые раскладки
    среди переданных решений.
    """
    candidates = [(tuple(crit), sol) for crit, sol in solutions]
    front_points = {crit for crit, _ in pareto_filter(candidates)}
    seen = set()
    result = []
    for crit, sol in candidates:
        key = (crit, tuple(sol))
        if crit in front_points and key not in seen:
            result.append((crit, sol))
            seen.add(key)
    return sorted(result, key=lambda pair: pair[0])

def keep_best_state(costs, parents, state, cost, previous_state, bin_index):
    """Безопасное объединение одинаковых состояний одного слоя DP.
    Для одинаковых загрузок контейнеров сохраняем
    состояние с минимальным накопленным опозданием.
    """
    if state not in costs or cost < costs[state]:
        costs[state] = cost
        parents[state] = (previous_state, bin_index)
        return True
    return False
