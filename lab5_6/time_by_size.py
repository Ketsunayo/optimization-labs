"""Время работы алгоритмов в зависимости от числа грузов n (графики в презентации)
и число состояний DP при n = 15, плюс проверка Beam DP на 430 грузах

Для каждого n берём 3 плотные задачи из генератора команды (data_gen, сценарий tight),
считаем медиану времени. Если метод на каком-то n считал дольше LIMIT секунд,
дальше его не запускаем. Результат - data/time_by_size.json
Запуск из папки lab5_6: python time_by_size.py (несколько минут)
"""
import json
import math
import statistics
import time

from common import Instance, random_instance
from data_gen import generate_feasible
from exact_dp import (brute_force_min_bins, brute_force_pareto, dp_masks_min_bins,
                      dp_min_bins, dp_pareto)
from greedy_beam_dp import beam_dp_min_bins, beam_dp_pareto, ffd_min_bins, greedy_pareto

LIMIT = 5      # секунд на одну задачу
SEEDS = (0, 1, 2)
LR5 = {
    "перебор": brute_force_min_bins,
    "DP по маскам": dp_masks_min_bins,
    "послойное DP": dp_min_bins,
    "Beam DP": lambda inst: beam_dp_min_bins(inst, beam_width=500),
    "FFD": ffd_min_bins,
}
LR6 = {
    "перебор": brute_force_pareto,
    "послойное DP": dp_pareto,
    "Beam DP": lambda inst: beam_dp_pareto(inst, beam_width=30),
    "жадный": greedy_pareto,
}


def measure(methods, B, sizes, scenario):
    out = {name: [] for name in methods}
    active = set(methods)
    for n in sizes:
        cases = []
        for s in SEEDS:
            res = generate_feasible(n, B, seed=s, scenario=scenario)
            cases.append(res[0] if isinstance(res, tuple) else res)
        for name in list(methods):
            if name not in active:
                continue
            ts = []
            for inst in cases:
                start = time.perf_counter()
                methods[name](inst)
                ts.append(time.perf_counter() - start)
            out[name].append([n, statistics.median(ts) * 1000])
            if max(ts) > LIMIT:
                active.discard(name)
        print(B, n, {k: round(v[-1][1], 3) for k, v in out.items() if v and v[-1][0] == n}, flush=True)
    return out


def dp_states(n=15):
    """Сколько состояний на самом деле хранит послойное DP (медиана по 3 задачам)"""
    return {str(B): statistics.median(
        sum(len(layer) for layer in dp_min_bins(generate_feasible(n, B, seed=s, scenario="tight")[0])[2])
        for s in SEEDS) for B in (2, 3, 5)}


def real_scale(n=430):
    """Beam DP на задаче размером с реальный план одного склада: 20 и 30 фур, загрузка 98%"""
    rows = []
    for k in (20, 30):
        for s in SEEDS:
            r = random_instance(n, k + 1, seed=s, w_range=(20, 40), fill=0.98)
            inst = Instance(r.w, r.p, r.d, math.ceil(sum(r.w) / (k * 0.98)), r.t)
            start = time.perf_counter()
            bins = beam_dp_min_bins(inst, beam_width=500)[0]
            rows.append({"n": n, "k": k, "нижняя граница": math.ceil(sum(inst.w) / inst.C),
                         "Beam DP": bins, "FFD": ffd_min_bins(inst)[0],
                         "сек": round(time.perf_counter() - start, 2)})
    return rows


if __name__ == "__main__":
    small = list(range(4, 26, 1))
    sizes = small + [30, 40, 50, 60, 80, 100]
    result = {
        "lr5": {str(B): measure(LR5, B, sizes, "tight") for B in (2, 3, 5)},
        "lr6": {str(B): measure(LR6, B, sizes, "urgent") for B in (2, 3, 5)},
        "states_n15": dp_states(),
        "scale": real_scale(),
    }
    with open("data/time_by_size.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
