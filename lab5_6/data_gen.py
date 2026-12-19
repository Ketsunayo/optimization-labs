"""Участник 4 (Тимофей): генерация данных для ЛР5-6

Что здесь есть:
- сценарии генерации (uniform, tight, loose, urgent, heavy) - разные "характеры" задачи
- целевое число контейнеров k: вместимость C считается так, чтобы грузы занимали примерно k контейнеров
  из B доступных. При k < B остаются свободные контейнеры, и f1 может меняться (иначе f1 = B всегда
  и ЛР6 вырождается из трёхкритериальной в двухкритериальную)
- generate_instance: одна задача по сценарию, полностью воспроизводима по seed
- is_feasible: проверка, что допустимая раскладка в B контейнерах вообще существует
- generate_feasible: генерация с повторными попытками, пока задача не станет разрешимой
- validate_instance, describe: проверка корректности формата и сводка по задаче
- demo_instance: единый маленький демонстрационный пример для всей команды (n = 6, B = 3)
- feasibility_stage: на каком шаге проверки разрешимости принято решение
- SUITES / build_suite / build_all: готовые наборы задач под ЛР5 и ЛР6
- save_cases / load_cases: сохранение набора в JSON, чтобы все алгоритмы запускались на одних и тех же данных

Формат задачи (Instance) и базовый random_instance берём из common.py, здесь ничего не дублируем
Объяснения и графики - в 04_data_generation.ipynb
"""
import json
import math
import os
import random

from common import Instance, random_instance


# ---------- сценарии ----------

# параметры сценария: диапазон весов, заполненность fill (доля от вместимости k целевых контейнеров)
# и правило выбора k (k_rule)
SCENARIOS = {
    # базовый вариант из common.random_instance, только C считается от k, а не от B
    "uniform": dict(w_range=(10, 60), fill=0.85, k_rule="half"),
    # крупные грузы и почти полное заполнение k = B - 1 контейнеров, один контейнер в запасе:
    # оптимум близок к k, а жадный FFD часто берёт лишний контейнер
    "tight": dict(w_range=(20, 40), fill=0.98, k_rule="minus1_from3"),
    # много свободного места - f1 можно сильно уменьшить, f3 становится заметнее
    "loose": dict(w_range=(10, 60), fill=0.60, k_rule="half"),
    # срочные грузы (p=3) имеют ранние сроки, обычные (p=1) - поздние: f2 конфликтует с f1 и f3
    "urgent": dict(w_range=(10, 60), fill=0.85, k_rule="half"),
    # тяжёлый хвост: много мелких грузов и несколько очень крупных
    "heavy": dict(w_range=(5, 80), fill=0.90, k_rule="half"),
}

# правила выбора k (целевого числа контейнеров):
#   "all"        - k = B: места хватает ровно на все B контейнеров, f1 всегда равен B
#   "half"       - k = ceil(B / 2): B=2 -> 1, B=3 -> 2, B=5 -> 3, остальные контейнеры в запасе
#   "half_from3" - как "half" при B >= 3, а при B = 2 берём k = B (при B = 2 f1 может быть только 1 или 2,
#                  и интересен вопрос, удастся ли вообще разложить грузы на два контейнера)
#   "minus1_from3" - k = B - 1 при B >= 3 (один контейнер в запасе), при B = 2 берём k = B
K_RULES = ("all", "half", "half_from3", "minus1_from3")


def resolve_bins_target(B, k_rule="half", bins_target=None):
    """Целевое число контейнеров k (1 <= k <= B). bins_target, если задан, главнее правила"""
    if bins_target is not None:
        if not 1 <= bins_target <= B:
            raise ValueError(f"bins_target должно быть от 1 до B = {B}")
        return bins_target
    if k_rule == "all":
        return B
    if k_rule == "half":
        return math.ceil(B / 2)
    if k_rule == "half_from3":
        return math.ceil(B / 2) if B >= 3 else B
    if k_rule == "minus1_from3":
        return B - 1 if B >= 3 else B
    raise ValueError(f"неизвестное правило k: {k_rule}, есть {K_RULES}")


def _with_capacity(inst, k, fill):
    """Пересчитывает вместимость: C = max(max w, ceil(sum w / (k * fill)))
    Веса, приоритеты и сроки не меняются, поэтому один seed даёт одни и те же грузы при любом k
    """
    C = max(max(inst.w), math.ceil(sum(inst.w) / (k * fill)))
    return Instance(w=inst.w, p=inst.p, d=inst.d, C=C, t=inst.t)


def _instance_urgent(n, B, seed, w_range, fill, step):
    """Как random_instance, но срок зависит от приоритета:
    p=3 -> первая треть интервала [t_1, t_B], p=2 -> середина, p=1 -> последняя треть
    """
    base = random_instance(n, B, seed=seed, w_range=w_range, fill=fill, step=step)
    rnd = random.Random(seed * 7919 + 1)  # отдельный генератор, чтобы не сбивать веса и приоритеты
    t0, tB = base.t[0], base.t[-1]
    span = tB - t0
    lo_hi = {3: (0.0, 1 / 3), 2: (1 / 3, 2 / 3), 1: (2 / 3, 1.0)}
    d = []
    for p in base.p:
        a, b = lo_hi[p]
        d.append(rnd.randint(t0 + int(span * a), t0 + int(span * b)))
    return Instance(w=base.w, p=base.p, d=d, C=base.C, t=base.t)


def _instance_heavy(n, B, seed, w_range, fill, step):
    """Тяжёлый хвост: 80% грузов лёгкие (нижняя четверть диапазона), 20% - из верхней половины"""
    rnd = random.Random(seed)
    lo, hi = w_range
    light = (lo, lo + (hi - lo) // 4)
    heavy = (lo + (hi - lo) // 2, hi)
    w = [rnd.randint(*(heavy if rnd.random() < 0.2 else light)) for _ in range(n)]
    C = max(max(w), math.ceil(sum(w) / (B * fill)))
    p = [rnd.randint(1, 3) for _ in range(n)]
    t = [step * (b + 1) for b in range(B)]
    d = [rnd.randint(t[0], t[-1]) for _ in range(n)]
    return Instance(w=w, p=p, d=d, C=C, t=t)


def generate_instance(n, B, seed=0, scenario="uniform", step=10, bins_target=None, k_rule=None, **overrides):
    """Одна задача по сценарию. Один и тот же (n, B, seed, scenario, k) всегда даёт одну и ту же задачу

    bins_target - целевое число контейнеров k (если не задано, берётся из k_rule)
    k_rule - правило выбора k ("all", "half", "half_from3"), по умолчанию то, что записано в сценарии
    overrides - можно переопределить w_range и fill сценария
    Разрешимость здесь НЕ гарантируется - для этого generate_feasible
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"неизвестный сценарий: {scenario}, есть {list(SCENARIOS)}")
    params = {**SCENARIOS[scenario], **overrides}
    k = resolve_bins_target(B, k_rule or params["k_rule"], bins_target)
    if scenario == "urgent":
        inst = _instance_urgent(n, B, seed, params["w_range"], params["fill"], step)
    elif scenario == "heavy":
        inst = _instance_heavy(n, B, seed, params["w_range"], params["fill"], step)
    else:
        inst = random_instance(n, B, seed=seed, w_range=params["w_range"], fill=params["fill"], step=step)
    return _with_capacity(inst, k, params["fill"])


# ---------- разрешимость ----------

def _ffd_ok(inst):
    """Быстрая достаточная проверка: если FFD уложился в B контейнеров, решение существует"""
    L = [0] * inst.B
    for i in sorted(range(inst.n), key=lambda i: -inst.w[i]):
        for b in range(inst.B):
            if L[b] + inst.w[i] <= inst.C:
                L[b] += inst.w[i]
                break
        else:
            return False
    return True


def _exact_ok(inst, state_cap=200_000):
    """Точная проверка по слоям: состояния - отсортированные загрузки контейнеров
    Возвращает True/False, а если состояний стало больше state_cap - None (не знаем)
    """
    B, C = inst.B, inst.C
    states = {(0,) * B}
    for wi in sorted(inst.w, reverse=True):
        nxt = set()
        for s in states:
            seen = set()
            for b in range(B):
                if s[b] in seen or s[b] + wi > C:
                    continue
                seen.add(s[b])
                new = list(s)
                new[b] += wi
                nxt.add(tuple(sorted(new)))
        if not nxt:
            return False
        if len(nxt) > state_cap:
            return None
        states = nxt
    return True


def is_feasible(inst, exact_n_limit=20):
    """Есть ли хотя бы одна допустимая раскладка в B контейнерах
    True - есть, False - точно нет, None - не удалось установить (большая задача, FFD не справился)
    """
    if max(inst.w) > inst.C or sum(inst.w) > inst.B * inst.C:
        return False
    if _ffd_ok(inst):
        return True
    if inst.n <= exact_n_limit:
        return _exact_ok(inst)
    return None


def feasibility_stage(inst, exact_n_limit=20):
    """Объяснение для is_feasible: на каком шаге проверки принято решение
    Возвращает одну из строк:
      "необходимое условие нарушено" - решения точно нет (груз тяжелее C или суммарный вес больше B*C)
      "FFD нашёл раскладку"          - решение есть (достаточное условие)
      "точный перебор: есть"         - решение есть (FFD не справился, но перебор нашёл)
      "точный перебор: нет"          - решения точно нет
      "не удалось установить"        - большая задача, FFD не справился, перебор не запускался или превысил лимит
    """
    if max(inst.w) > inst.C or sum(inst.w) > inst.B * inst.C:
        return "необходимое условие нарушено"
    if _ffd_ok(inst):
        return "FFD нашёл раскладку"
    if inst.n <= exact_n_limit:
        res = _exact_ok(inst)
        if res is True:
            return "точный перебор: есть"
        if res is False:
            return "точный перебор: нет"
    return "не удалось установить"


def generate_feasible(n, B, seed=0, scenario="uniform", max_tries=200, **kwargs):
    """Генерирует задачу, пока не получится разрешимая
    Попытка номер a использует seed + a * 100003, поэтому результат остаётся воспроизводимым
    Возвращает (inst, meta), meta - словарь с параметрами и числом попыток
    """
    for attempt in range(max_tries):
        used_seed = seed + attempt * 100003
        inst = generate_instance(n, B, seed=used_seed, scenario=scenario, **kwargs)
        if is_feasible(inst) is True:
            rule = kwargs.get("k_rule") or SCENARIOS[scenario]["k_rule"]
            meta = dict(scenario=scenario, n=n, B=B, k=resolve_bins_target(B, rule, kwargs.get("bins_target")),
                        seed=seed, used_seed=used_seed, tries=attempt + 1)
            return inst, meta
    raise RuntimeError(f"не нашли разрешимую задачу за {max_tries} попыток: "
                       f"n={n}, B={B}, seed={seed}, scenario={scenario}")


# ---------- проверка формата и сводка ----------

def validate_instance(inst):
    """Возвращает (True, "") если задача корректна, иначе (False, причина)"""
    if not (len(inst.w) == len(inst.p) == len(inst.d)):
        return False, "w, p, d должны быть одной длины"
    if inst.n < 1 or inst.B < 1:
        return False, "нужен хотя бы один груз и один контейнер"
    if any(not isinstance(x, int) or x <= 0 for x in inst.w):
        return False, "веса должны быть положительными целыми"
    if any(x not in (1, 2, 3) for x in inst.p):
        return False, "приоритет должен быть 1, 2 или 3"
    if not isinstance(inst.C, int) or inst.C <= 0:
        return False, "C должно быть положительным целым"
    if max(inst.w) > inst.C:
        return False, "есть груз тяжелее контейнера"
    if sum(inst.w) > inst.B * inst.C:
        return False, "суммарный вес больше суммарной вместимости"
    if any(a >= b for a, b in zip(inst.t, inst.t[1:])):
        return False, "времена отправки должны строго возрастать"
    if any(not (inst.t[0] <= x <= inst.t[-1]) for x in inst.d):
        return False, "срок вне интервала [t_1, t_B]"
    return True, ""


def f1_lower_bound(inst):
    """Нижняя оценка f1: контейнеров не меньше, чем сумма весов / C (округление вверх)"""
    return math.ceil(sum(inst.w) / inst.C)


def describe(inst):
    """Краткая сводка по задаче (словарь)"""
    total = sum(inst.w)
    return dict(
        n=inst.n, B=inst.B, C=inst.C,
        sum_w=total,
        fill=round(total / (inst.B * inst.C), 3),  # доля занятого места при использовании всех B контейнеров
        f1_lb=f1_lower_bound(inst),
        w_min=min(inst.w), w_max=max(inst.w),
        p_counts={k: inst.p.count(k) for k in (1, 2, 3)},
        d_mean=round(sum(inst.d) / inst.n, 1),
    )


# демонстрационный пример 

# точный Парето-фронт демо-примера при B = 3: (f1, f2, f3)
DEMO_FRONT = [(2, 0, 10), (3, 5, 7), (3, 10, 6), (3, 15, 5), (3, 20, 1)]


def demo_instance(B=3):
    """Единый маленький пример для всей команды: 6 грузов, вместимость 10, контейнеры уходят в часы 10, 20, 30

    Веса 4, 4, 3, 3, 3, 3 (сумма 20 = 2 * C) - тот же набор, что в README и контрпримере FFD:
    при B = 3 FFD берёт 3 контейнера, а оптимум 2 (4 + 3 + 3 в каждом)
    Приоритеты и сроки подобраны так, чтобы все три критерия конфликтовали: при B = 3 точный фронт
    состоит из пяти точек, он записан в DEMO_FRONT
    B = 2 (контейнеры в часы 10 и 20): FFD вообще не находит допустимой раскладки, хотя она существует
    """
    t = [10, 20, 30][:B]
    d = [min(x, t[-1]) for x in (20, 15, 10, 15, 25, 25)]
    return Instance(w=[4, 4, 3, 3, 3, 3], p=[1, 1, 3, 2, 1, 2], d=d, C=10, t=t)


# наборы задач

# каждый набор: какие n, B, сценарии и сколько seed взять
SUITES = {
    # ЛР5, малые задачи: можно сравнить с точным DP (B до 5 по условию)
    # при B = 2 берём k = B (см. K_RULES): f1 может быть только 1 или 2, и там интересна сама разрешимость
    # при B = 5 и k < B точное DP быстро дорожает (n = 15 - около 30 с и 10 млн состояний на задачу),
    # поэтому для B = 5 ограничиваем n сверху (n_max_by_B)
    "lr5_small": dict(ns=(8, 10, 12, 15), Bs=(2, 3, 5), scenarios=("uniform",), seeds=range(5),
                      k_rule="half_from3", n_max_by_B={5: 12}),
    # ЛР5, плотные задачи (fill = 0.98 для k = B - 1 контейнеров), где FFD берёт лишний контейнер
    # при B = 2 плотная упаковка бывает неразрешимой, такие задачи отбрасываются
    "lr5_tight": dict(ns=(10, 12, 15), Bs=(2, 3, 5), scenarios=("tight",), seeds=range(5)),
    # ЛР5, большие задачи: точный DP уже не работает, сравниваем FFD и beam DP
    "lr5_large": dict(ns=(30, 50, 75, 100), Bs=(5,), scenarios=("uniform", "tight"), seeds=range(3)),
    # ЛР6, точный фронт по условию: n <= 15, B = 2
    "lr6_exact": dict(ns=(8, 10, 12, 14, 15), Bs=(2,), scenarios=("uniform", "loose", "urgent", "heavy"), seeds=range(5)),
    # ЛР6, средние: B = 3, точный DP ещё считается, нужен для оценки HV и IGD
    "lr6_medium": dict(ns=(12, 15, 18), Bs=(3,), scenarios=("uniform", "urgent"), seeds=range(3)),
    # ЛР6, большие: только приближённые методы, эталон - объединение найденных фронтов
    "lr6_large": dict(ns=(30, 50, 80), Bs=(5,), scenarios=("uniform", "urgent", "heavy"), seeds=range(3)),
}


def build_suite(name):
    """Список задач набора: каждая - словарь {name, suite, scenario, n, B, seed, used_seed, tries, inst}"""
    spec = SUITES[name]
    cases = []
    for scenario in spec["scenarios"]:
        for n in spec["ns"]:
            for B in spec["Bs"]:
                if n > spec.get("n_max_by_B", {}).get(B, n):
                    continue
                for seed in spec["seeds"]:
                    inst, meta = generate_feasible(n, B, seed=seed, scenario=scenario, k_rule=spec.get("k_rule"))
                    ok, why = validate_instance(inst)
                    assert ok, why
                    meta.update(suite=name, name=f"{name}_{scenario}_n{n}_B{B}_s{seed}", inst=inst)
                    cases.append(meta)
    return cases


def build_all():
    """Все наборы сразу: словарь {имя набора: список задач}"""
    return {name: build_suite(name) for name in SUITES}


# путь строится от самого data_gen.py, а не от папки запуска, поэтому дубликатов data/ не появляется
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "instances.json")

def save_cases(cases, path):
    """Сохраняет список задач в JSON (каталог создаётся сам)"""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    out = []
    for c in cases:
        row = {k: v for k, v in c.items() if k != "inst"}
        inst = c["inst"]
        row["instance"] = dict(w=inst.w, p=inst.p, d=inst.d, C=inst.C, t=inst.t)
        out.append(row)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)


def load_cases(path):
    """Читает JSON, который записал save_cases. Возвращает список словарей с ключом inst"""
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)
    cases = []
    for row in rows:
        data = row.pop("instance")
        row["inst"] = Instance(**data)
        cases.append(row)
    return cases


if __name__ == "__main__":
    suites = build_all()
    everything = [c for cases in suites.values() for c in cases]
    for name, cases in suites.items():
        retried = sum(1 for c in cases if c["tries"] > 1)
        print(f"{name:11s}: {len(cases):3d} задач, потребовали повторной генерации: {retried}")
    save_cases(everything, DEFAULT_PATH)
    print(f"Всего {len(everything)} задач сохранено в {DEFAULT_PATH}")
