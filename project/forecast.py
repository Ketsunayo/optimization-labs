"""ML: прогноз длительности операции и её разброса

Модель данных: логарифм длительности распределён нормально,
    ln D ~ N(mu(x), sigma(x)^2),
где x - что известно о пациенте до операции. Функции mu и sigma неизвестны,
их ищем по данным двумя моделями градиентного бустинга

Объяснения и графики - в 02_forecast.ipynb
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, TargetEncoder

from dataset import NUM, CAT_SMALL, CAT_BIG

FOLDS = 5   # данные делим на 5 частей по пациентам


def prepare():
    """Как превращаем таблицу в числа
    названия операций и диагнозы (сотни разных) -> средняя длительность таких операций
    пол, отделение, доступ и т.п. -> колонки 0/1
    числа -> пропуски заполняем медианой
    """
    return ColumnTransformer([
        ("big", TargetEncoder(target_type="continuous", random_state=0), CAT_BIG),
        ("small", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CAT_SMALL),
        ("num", SimpleImputer(strategy="median"), NUM),
    ], sparse_threshold=0)


def model_mean():
    """Модель 1: средний логарифм длительности"""
    return make_pipeline(prepare(), HistGradientBoostingRegressor(
        learning_rate=0.04, max_iter=300, max_leaf_nodes=12, min_samples_leaf=20,
        l2_regularization=5, random_state=0))


def model_spread():
    """Модель 2: квадрат ошибки модели 1, то есть дисперсия логарифма"""
    return make_pipeline(prepare(), HistGradientBoostingRegressor(
        loss="gamma", learning_rate=0.03, max_iter=120, max_leaf_nodes=6, min_samples_leaf=60,
        l2_regularization=10, random_state=0))


def rivals():
    """С чем сравниваем бустинг. Линейной модели и нейросети нужны признаки одного масштаба
    и без выбросов, поэтому числа переводим в ранги (QuantileTransformer)
    """
    def even():
        return QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
    return {
        "линейная регрессия": make_pipeline(prepare(), even(), Ridge(5.0)),
        "нейросеть": make_pipeline(prepare(), even(), MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=3.0, learning_rate_init=0.003, early_stopping=True,
            max_iter=300, random_state=0)),
        "случайный лес": make_pipeline(prepare(), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, max_features=0.4, n_jobs=2, random_state=0)),
    }


def split(df):
    """Одинаковое для всех разбиение: один пациент целиком в одной части"""
    return list(GroupKFold(FOLDS).split(df, groups=df.subjectid))


def group_average(df, col, k=5):
    """Без ML: среднее и дисперсия по группе col, посчитанные на чужих пациентах
    для редких операций подмешиваем общее среднее (как будто в группе ещё k обычных операций)
    """
    mean, var = np.zeros(len(df)), np.zeros(len(df))
    for train, test in split(df):
        tr = df.iloc[train]
        g = tr.groupby(col).duration.agg(["mean", "var", "size"])
        M, V = tr.duration.mean(), tr.duration.var()
        gm = (g["mean"] * g["size"] + M * k) / (g["size"] + k)
        gv = (g["var"].fillna(0) * g["size"] + V * k) / (g["size"] + k)
        mean[test] = df[col].iloc[test].map(gm).fillna(M)
        var[test] = df[col].iloc[test].map(gv).fillna(V)
    return mean, var


def to_minutes(mu, var_log):
    """Из логарифма обратно в минуты: среднее и дисперсия логнормального распределения"""
    mean = np.exp(mu + var_log / 2)
    return mean, (np.exp(var_log) - 1) * mean ** 2


def predict_log(df, model):
    """Прогноз логарифма для каждой операции моделью, которая этого пациента не видела"""
    y = np.log(df.duration.to_numpy())
    return cross_val_predict(model, df, y, groups=df.subjectid, cv=split(df))


def forecast(df):
    """Прогноз среднего и разброса. Каждую операцию предсказывают модели,
    обученные на остальных 4/5 пациентов. Возвращает (mu, sigma) для логарифма
    """
    y = np.log(df.duration.to_numpy())
    mu, var_log = np.zeros(len(df)), np.zeros(len(df))
    for train, test in split(df):
        tr, te = df.iloc[train], df.iloc[test]
        mu[test] = model_mean().fit(tr, y[train]).predict(te)
        # ошибки модели 1 меряем на пациентах, которых она не видела, иначе они занижены
        inner = cross_val_predict(model_mean(), tr, y[train], groups=tr.subjectid, cv=GroupKFold(FOLDS))
        var_log[test] = model_spread().fit(tr, (y[train] - inner) ** 2 + 1e-6).predict(te)
    return mu, np.sqrt(var_log)


def scores(true, pred):
    """Средняя ошибка в минутах и R^2 (доля разброса, которую объяснили)"""
    err = true - pred
    return dict(mae=np.abs(err).mean(), r2=1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum())
