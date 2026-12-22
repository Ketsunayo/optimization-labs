"""Эксперименты. Результаты сохраняются в results/, ноутбуки берут готовые таблицы оттуда

python experiments.py forecast    - прогнозы для всех операций (около минуты)
python experiments.py methods     - все методы на всех неделях (около 5 минут)
python experiments.py strategies  - планы на настоящих длительностях (около 50 минут)
python experiments.py time        - время работы от числа пациентов (около 15 минут)
Здесь время на двух ядрах, на обычном ноутбуке будет быстрее
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # каждый процесс считает в один поток
os.environ.setdefault("OMP_NUM_THREADS", "1")

from multiprocessing import Pool
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

from dataset import HERE, PREDICTIONS, clean, load_raw, make_weeks
from planning import CLEANING, RISK, Week, check_plan, plan_cost, plan_report, feasible_sets
from solvers import (GREEDY_RULES, beam_dp, brute_force, dp_masks, greedy, greedy_smart, solve_exact, solve_ilp)

RESULTS = HERE / "results"
N_PATIENTS, ROOMS = 40, 4      # неделя: 40 пациентов, 4 операционные


# ---------- прогнозы ----------

def run_forecast():
    from forecast import forecast, group_average, to_minutes
    df, _ = clean(load_raw())
    df, weeks = make_weeks(df, N_PATIENTS)
    mu, sigma = forecast(df)
    df["mu"], df["sigma"] = mu, sigma
    df["mean_ml"], df["var_ml"] = to_minutes(mu, sigma ** 2)
    df["mean_avg"], df["var_avg"] = group_average(df, "opname")
    df["week"] = -1
    for k, ids in enumerate(weeks):
        df.loc[ids, "week"] = k
    cols = ["caseid", "opname", "optype", "department", "onco", "days_left", "week", "duration",
            "mu", "sigma", "mean_ml", "var_ml", "mean_avg", "var_avg"]
    df[cols].round(4).to_csv(PREDICTIONS, index=False)


def load_predictions():
    return pd.read_csv(PREDICTIONS)


def make_week(q, forecast="ml", R=ROOMS, risk=RISK, lam=0.0, reserve=0.0, spread=True):
    """Неделя из строк таблицы прогнозов
    forecast: "ml" - модель, "avg" - среднее по названию операции, "real" - как будто знаем заранее
    reserve - доля дня, которую оставляем свободной (для планов без разброса)
    """
    real = (q.duration + CLEANING).to_numpy()
    if forecast == "real":
        m, v = real, np.zeros(len(q))
    else:
        m = (q["mean_" + forecast] + CLEANING).round().to_numpy()
        v = q["var_" + forecast].round().to_numpy() if spread else np.zeros(len(q))
    w = Week(m=m, v=v, p=np.where(q.onco, 2, 1), d=q.days_left.to_numpy(), R=R, risk=risk, lam=lam, real=real)
    w.T = w.T * (1 - reserve)
    return w


def report(week, plan):
    """Проверяем план на настоящих длительностях, рабочий день всегда полный"""
    ok, why = check_plan(week, plan)
    assert ok, why
    week.T = 600
    return plan_report(week, plan)


def all_weeks(df):
    return [df[df.week == k] for k in range(df.week.max() + 1)]


# ---------- методы на одной и той же задаче ----------

def _methods(q):
    rows, week = [], make_week(q)
    sets = feasible_sets(week)
    jobs = {rule: (lambda rule=rule: greedy(week, rule)) for rule in GREEDY_RULES}
    jobs["хитрое правило"] = lambda: greedy_smart(week)
    jobs["Beam DP"] = lambda: beam_dp(week, sets=sets)
    info = {}
    jobs["точный метод"] = lambda: solve_exact(week, sets=sets, info=info)
    for name, job in jobs.items():
        start = time.perf_counter()
        plan = job()
        spent = time.perf_counter() - start
        rows.append(dict(week=int(q.week.iloc[0]), method=name, seconds=spent, sets=len(sets), **report(week, plan)))
    # только для точного метода: нижняя граница, доказан ли ответ, сколько вариантов осталось после отсева,
    # самая маленькая переплата в день, до которого мы не дошли
    rows[-1].update({key: info[key] for key in ("LB", "proved", "columns", "kept", "next_day")})
    return rows


def run_methods():
    with Pool() as pool:
        rows = pool.map(_methods, all_weeks(load_predictions()), chunksize=1)
    pd.DataFrame(sum(rows, [])).to_csv(RESULTS / "methods.csv", index=False)


# ---------- планы на настоящих длительностях ----------

def strategy_list():
    """(название, настройка, как строить неделю, чем решать)"""
    out = []
    for reserve in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        out.append(("правило + среднее", reserve, dict(forecast="avg", spread=False, reserve=reserve), "сначала онкология"))
    for risk in (0.45, 0.35, 0.25, 0.2, 0.15, 0.1, 0.05):
        out.append(("хитрое правило + ML", risk, dict(forecast="ml", risk=risk), "хитрое правило"))
    for lam in (0, 3, 6, 12, 24):
        out.append(("точный + среднее", lam, dict(forecast="avg", lam=lam), "точный метод"))
        out.append(("точный + ML", lam, dict(forecast="ml", lam=lam), "точный метод"))
    # правый край линии: разрешаем риск до 40%, чтобы увидеть планы с большой переработкой
    # настройка здесь - просто номер точки
    out.append(("точный + ML", -1, dict(forecast="ml", risk=0.4, lam=2), "точный метод"))
    out.append(("точный + ML", -2, dict(forecast="ml", risk=0.4, lam=0), "точный метод"))
    out.append(("точный, всё известно", 0, dict(forecast="real"), "точный метод"))
    return out


def _strategies(q):
    rows = []
    for name, knob, how, method in strategy_list():
        week = make_week(q, **how)
        if method == "точный метод":
            plan = solve_exact(week)
        elif method == "хитрое правило":
            plan = greedy_smart(week)
        else:
            plan = greedy(week, method)
        rows.append(dict(week=int(q.week.iloc[0]), strategy=name, knob=knob, **report(week, plan)))
    return rows


def run_strategies():
    with Pool() as pool:
        rows = pool.map(_strategies, all_weeks(load_predictions()), chunksize=1)
    pd.DataFrame(sum(rows, [])).to_csv(RESULTS / "strategies.csv", index=False)


# ---------- время работы от числа пациентов ----------

LIMIT = 120     # секунд, дольше не ждём

def run_time():
    df = load_predictions()
    rng = np.random.default_rng(3)
    methods = {
        "перебор": lambda w, sets: brute_force(w, max(d for d, _ in greedy_smart(w))),
        "DP по маскам": lambda w, sets: dp_masks(w),
        "солвер напрямую": lambda w, sets: solve_ilp(w, sets, LIMIT),
        "точный метод": lambda w, sets: solve_exact(w, sets),
        "Beam DP": lambda w, sets: beam_dp(w, sets=sets),
        "жадное правило": lambda w, sets: greedy_smart(w),
    }
    rows, stopped = [], set()
    for n in (4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50, 60, 80, 100):
        weeks = [make_week(df.iloc[rng.choice(len(df), n, replace=False)], R=max(1, round(n / 10))) for _ in range(3)]
        all_sets = [feasible_sets(w) for w in weeks]
        for name, method in methods.items():
            if name in stopped:
                continue
            spent, costs = [], []
            for w, sets in zip(weeks, all_sets):
                start = time.perf_counter()
                plan = method(w, sets)
                spent.append(time.perf_counter() - start)
                costs.append(plan_cost(w, plan) if plan else np.nan)
                if spent[-1] > LIMIT / 2:
                    stopped.add(name)
                    break
            rows.append(dict(n=n, R=weeks[0].R, method=name, seconds=np.median(spent), slowest=max(spent), runs=len(spent),
                             cost=np.mean(costs), sets=np.mean([len(s) for s in all_sets])))
            print(rows[-1], flush=True)
            if np.median(spent) > LIMIT / 4:
                stopped.add(name)
    pd.DataFrame(rows).to_csv(RESULTS / "time.csv", index=False)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, job in [("forecast", run_forecast), ("methods", run_methods), ("strategies", run_strategies),
                      ("time", run_time)]:
        if what in (name, "all"):
            start = time.perf_counter()
            job()
            print(f"{name}: {time.perf_counter() - start:.0f} с")
