"""Метрики качества Парето-фронтов для этапа 7: HV и IGD

Все критерии минимизируем. Перед расчётом каждый критерий нормируем по эталонному фронту задачи:
0 - лучшее значение на эталоне, 1 - худшее. Опорная точка для HV общая: (1.1, 1.1, 1.1)
"""
import math

REF_POINT = (1.1, 1.1, 1.1)


def normalizer(ref_front):
    """Функция нормировки по эталонному фронту: идеальная точка -> 0, надир -> 1"""
    lo = [min(p[j] for p in ref_front) for j in range(3)]
    hi = [max(p[j] for p in ref_front) for j in range(3)]
    span = [h - l if h > l else 1 for l, h in zip(lo, hi)]
    return lambda p: tuple((p[j] - lo[j]) / span[j] for j in range(3))


def _hv2d(points, r):
    """Площадь, которую доминируют точки на плоскости, до опорной точки r (полосами по x)"""
    pts = [p for p in points if p[0] < r[0] and p[1] < r[1]]
    xs = sorted({p[0] for p in pts} | {r[0]})
    area = 0.0
    for a, b in zip(xs, xs[1:]):
        ys = [p[1] for p in pts if p[0] <= a]
        if ys:
            area += (b - a) * (r[1] - min(ys))
    return area


def hypervolume(points, r=REF_POINT):
    """Объём, который доминирует фронт до опорной точки r (3 критерия, срезы по f1)"""
    pts = [p for p in points if all(p[j] < r[j] for j in range(3))]
    if not pts:
        return 0.0
    zs = sorted({p[0] for p in pts} | {r[0]})
    vol = 0.0
    for a, b in zip(zs, zs[1:]):
        layer = [(p[1], p[2]) for p in pts if p[0] <= a]
        vol += (b - a) * _hv2d(layer, (r[1], r[2]))
    return vol


def igd(found, ref_front):
    """Среднее расстояние от точек эталона до ближайшей найденной точки (меньше - лучше)"""
    if not found:
        return math.inf
    return sum(min(math.dist(r, f) for f in found) for r in ref_front) / len(ref_front)


def front_quality(found, ref_front):
    """(доля HV эталона, IGD) для найденного фронта в общей нормировке"""
    norm = normalizer(ref_front)
    ref_n = [norm(p) for p in ref_front]
    found_n = [norm(p) for p in found]
    hv_ref = hypervolume(ref_n)
    return hypervolume(found_n) / hv_ref, igd(found_n, ref_n)
