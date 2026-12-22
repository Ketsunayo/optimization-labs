"""Задача планирования: формат недели, риск задержки, стоимость и проверка плана

Постановка и формулы - в 03_problem_exact_dp.ipynb
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.special import ndtr, ndtri   # функция нормального распределения и обратная к ней

T = 600            # операционная работает 10 часов, с 8 до 18
CLEANING = 30      # уборка и подготовка после каждой операции, минут
RISK = 0.20        # допустимый риск, что операционная задержится
LATE_FINE = 100    # штраф за каждый день сверх срока по закону, намеренно огромный


@dataclass
class Week:
    m: np.ndarray            # прогноз: среднее время в операционной вместе с уборкой, мин
    v: np.ndarray            # прогноз: дисперсия этого времени, мин^2
    p: np.ndarray            # срочность: 2 - онкология, 1 - остальные
    d: np.ndarray            # сколько рабочих дней осталось до срока по закону
    R: int = 4               # операционных в день
    risk: float = RISK       # допустимый риск задержки
    lam: float = 0.0         # цена часа переработки, в тех же единицах, что ожидание
    T: float = T
    real: np.ndarray = None  # настоящее время в операционной, планировщик его не видит

    def __post_init__(self):
        self.m = np.asarray(self.m, float)
        self.v = np.asarray(self.v, float)
        self.p = np.asarray(self.p, int)
        self.d = np.asarray(self.d, int)
        self.z = float(ndtri(1 - self.risk))   # запас: 0.84 при риске 20%

    @property
    def n(self):
        return len(self.m)


# план - список операционных: [(день, (номера пациентов)), ...], дни с 1


def load(week, M, V):
    """Занято с запасом: среднее + z * корень из дисперсии. Влезает, если не больше T"""
    return M + week.z * np.sqrt(V)


def fits(week, M, V):
    return load(week, M, V) <= week.T + 1e-9


def risk_of_delay(week, M, V):
    """Вероятность закончить позже T, если суммарное время ~ N(M, V)"""
    return ndtr((M - week.T) / np.sqrt(np.maximum(V, 1e-9)))


def overtime(week, M, V):
    """Ожидаемая переработка в часах для N(M, V)"""
    s = np.sqrt(np.maximum(V, 1e-9))
    a = (week.T - M) / s
    return (s * np.exp(-a * a / 2) / math.sqrt(2 * math.pi) - (week.T - M) * ndtr(-a)) / 60


def patient_costs(week, H):
    """C[i][t-1] - цена записать пациента i на день t: ожидание * срочность + штраф за срок"""
    days = np.arange(1, H + 1)
    late = np.maximum(0, days[None, :] - week.d[:, None])
    return (np.outer(week.p, days) + LATE_FINE * late).astype(float)


def feasible_sets(week):
    """Все наборы пациентов, которые влезают в одну операционную за день с допустимым риском

    Перебор с отсечением: если набор не влез, добавлять к нему кого-то ещё нет смысла
    Одного пациента можно записать всегда, даже если операция сама по себе длинная
    """
    m, v, n = week.m.tolist(), week.v.tolist(), week.n
    z, limit = week.z, week.T + 1e-9
    out = []

    def grow(start, chosen, M, V):
        for i in range(start, n):
            M2, V2 = M + m[i], V + v[i]
            if M2 + z * math.sqrt(V2) <= limit:
                out.append(chosen + (i,))
                grow(i + 1, chosen + (i,), M2, V2)

    grow(0, (), 0.0, 0.0)
    alone = {s[0] for s in out if len(s) == 1}
    return out + [(i,) for i in range(n) if i not in alone]


def set_overtime(week, sets):
    """Ожидаемая переработка (часы) для каждого набора"""
    M = np.array([week.m[list(s)].sum() for s in sets])
    V = np.array([week.v[list(s)].sum() for s in sets])
    return overtime(week, M, V)


def plan_cost(week, plan):
    """Стоимость плана - то, что минимизируем"""
    H = max(day for day, _ in plan)
    C = patient_costs(week, H)
    waiting = sum(C[i][day - 1] for day, s in plan for i in s)
    if week.lam == 0:
        return waiting
    return waiting + week.lam * float(set_overtime(week, [s for _, s in plan]).sum())


def check_plan(week, plan):
    """(True, "") если план допустим, иначе (False, причина)"""
    seen = sorted(i for _, s in plan for i in s)
    if seen != list(range(week.n)):
        return False, "каждый пациент должен быть записан ровно один раз"
    per_day = {}
    for day, s in plan:
        per_day[day] = per_day.get(day, 0) + 1
        M, V = week.m[list(s)].sum(), week.v[list(s)].sum()
        if len(s) > 1 and not fits(week, M, V):
            return False, f"день {day}: набор {s} не влезает с допустимым риском"
    if max(per_day.values()) > week.R:
        return False, "в какой-то день занято больше операционных, чем есть"
    return True, ""


def days_of(week, plan):
    """День операции для каждого пациента"""
    day = np.zeros(week.n, int)
    for t, s in plan:
        day[list(s)] = t
    return day


def plan_report(week, plan):
    """Показатели плана. Если известны настоящие длительности - проверяем план на них"""
    day = days_of(week, plan)
    onco = week.p == 2
    out = dict(cost=plan_cost(week, plan),
               waiting=int((week.p * day).sum()),                 # взвешенное ожидание
               mean_day=day.mean(),                               # средний день операции
               onco_day=day[onco].mean() if onco.any() else np.nan,
               other_day=day[~onco].mean() if (~onco).any() else np.nan,
               late=int((day > week.d).sum()),                    # записаны позже срока
               rooms=len(plan), last_day=int(day.max()),
               plan_overtime=float(set_overtime(week, [s for _, s in plan]).sum()))
    if week.real is not None:
        X = np.array([week.real[list(s)].sum() for _, s in plan])
        out.update(delayed=int((X > week.T).sum()),               # сколько операционных задержались
                   overtime=float(np.maximum(X - week.T, 0).sum() / 60),   # переработка, часов
                   used=float(np.minimum(X, week.T).sum() / (len(plan) * week.T)))
    return out


# маленький пример для объяснений: 6 настоящих пациентов из базы, одна операционная
# числа - прогноз модели, округлённый до 10 минут, время вместе с уборкой
DEMO = [
    # операция, онкология, срок (дней), среднее, разброс, на деле
    ("прямая кишка", True, 7, 200, 50, 130),
    ("желчный пузырь", False, 7, 120, 20, 120),
    ("грудь", True, 4, 140, 40, 115),
    ("вены ноги", False, 2, 180, 40, 126),
    ("желудок", True, 7, 300, 60, 275),
    ("грыжа", False, 5, 110, 20, 95),
]
DEMO_NAMES = [row[0] for row in DEMO]


def demo_week():
    _, onco, d, m, s, real = zip(*DEMO)
    return Week(m=m, v=np.square(s), p=np.where(onco, 2, 1), d=d, R=1, real=np.array(real, float))
