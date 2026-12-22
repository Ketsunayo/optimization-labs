"""Данные: загрузка VitalDB, чистка и сборка "недель" (листов ожидания)

Объяснения и графики - в 01_data.ipynb
Источник: VitalDB, https://physionet.org/content/vitaldb/1.0.0/ (лицензия CC BY 4.0)
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "clinical_data.csv"
PREDICTIONS = HERE / "data" / "predictions.csv"

# срок ожидания плановой помощи по закону, рабочих дней
# Постановление Правительства РФ от 29.12.2025 N 2188 (программа госгарантий на 2026 год)
LIMIT_ONCO, LIMIT_OTHER = 7, 14

# слова в диагнозе, по которым считаем пациента онкологическим
ONCO_WORDS = "cancer|carcinoma|malign|lymphoma|sarcoma|metasta|HCC"

# что известно о пациенте ДО операции - только это можно давать модели
NUM = ["age", "height", "weight", "bmi", "asa", "preop_htn", "preop_dm", "preop_hb", "preop_plt",
       "preop_pt", "preop_aptt", "preop_na", "preop_k", "preop_gluc", "preop_alb", "preop_ast",
       "preop_alt", "preop_bun", "preop_cr"]
CAT_SMALL = ["sex", "department", "approach", "position", "ane_type"]   # мало разных значений
CAT_BIG = ["optype", "opname", "dx", "op_and_approach"]                 # много разных значений


def load_raw():
    """Исходная таблица: одна строка - одна операция"""
    return pd.read_csv(RAW, encoding="utf-8-sig")


def clean(raw):
    """Чистка. Возвращает (таблица, список шагов "что убрали и сколько осталось")"""
    df = raw.copy()
    log = [("все операции в базе", len(df))]

    # одинаковые названия записаны с лишними пробелами - это одно и то же
    for col in ["dx", "opname", "optype", "department", "approach", "position", "ane_type"]:
        df[col] = df[col].str.strip()
    # возраст старше 89 лет в базе записан как ">89"
    df["age"] = pd.to_numeric(df["age"].astype(str).str.replace(">", ""), errors="coerce")

    # время в базе в секундах от начала записи, переводим в минуты
    df["anesthesia"] = (df.aneend - df.anestart) / 60    # от начала до конца наркоза
    df["surgery"] = (df.opend - df.opstart) / 60         # сама операция
    df["record"] = (df.caseend - df.casestart) / 60      # сколько писал монитор

    # ошибки ввода: наркоз короче операции или сильно расходится с записью монитора
    ok = (df.anesthesia >= df.surgery) & ((df.anesthesia - df.record).abs() <= 120)
    df = df[ok]
    log.append(("убрали ошибки во времени", len(df)))

    # экстренные операции с вечера не планируют
    df = df[df.emop == 0]
    log.append(("убрали экстренные", len(df)))

    # при пересадке донора и пациента оперируют одновременно - это отдельная задача
    df = df[df.optype != "Transplantation"]
    log.append(("убрали пересадку органов", len(df)))

    df["onco"] = df.dx.str.contains(ONCO_WORDS, case=False, regex=True)
    df["op_and_approach"] = df.opname + " | " + df.approach
    df["duration"] = df.anesthesia
    return df.reset_index(drop=True), log


def make_weeks(df, n=40, seed=7):
    """Делим операции на листы ожидания по n пациентов, каждая операция попадает только в один
    Остаток, которого не хватает на целый лист, не используем

    Дат в базе нет (их убрали ради анонимности), поэтому состав листов случайный
    Сколько дней осталось до срока, в базе тоже нет - берём случайно от 1 до срока по закону
    Возвращает (df с колонкой days_left, список массивов с номерами строк)
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    limit = np.where(df.onco, LIMIT_ONCO, LIMIT_OTHER)
    df["days_left"] = rng.integers(1, limit + 1)
    order = rng.permutation(len(df))
    return df, [order[i:i + n] for i in range(0, len(df) - n + 1, n)]


# перевод самых частых операций - для графиков
RU = {
    "Cholecystectomy": "удаление желчного пузыря",
    "Hernia repair": "операция при грыже",
    "Breast-conserving surgery": "операция на груди (сохраняющая)",
    "Excision": "иссечение образования",
    "Thyroid lobectomy": "удаление доли щитовидной железы",
    "Total thyroidectomy": "удаление щитовидной железы",
    "Anterior resection": "передняя резекция кишки",
    "Low anterior resection": "низкая резекция прямой кишки",
    "Hemicolectomy": "удаление половины толстой кишки",
    "Exploratory laparotomy": "диагностическая лапаротомия",
    "Lung wedge resection": "краевая резекция лёгкого",
    "Lung lobectomy": "удаление доли лёгкого",
    "Distal gastrectomy": "удаление части желудка",
    "Ligation and stripping": "удаление вен ноги",
    "Total gastrectomy": "удаление желудка",
    "Pylorus preserving pancreaticoduodenectomy": "операция Уиппла (поджелудочная)",
}


def ru(name):
    return RU.get(name, name)
