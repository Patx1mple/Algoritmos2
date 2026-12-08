"""Utilidades geométricas y tests de intersección de segmentos (Tema 7)."""
from typing import List, Optional, Tuple

Point = Tuple[float, float]
Polygon = List[Point]


def point_on_segment_parametric(a: Point, b: Point, p: Point, tol: float = 1e-9) -> bool:
    """Comprueba si p pertenece al segmento ab usando la forma paramétrica P(t) = A + t(B - A), t in [0, 1]."""
    abx, aby = b[0] - a[0], b[1] - a[1]
    apx, apy = p[0] - a[0], p[1] - a[1]
    ab_len_sq = abx * abx + aby * aby

    # Caso degenerado: segmento de longitud nula
    if ab_len_sq <= tol * tol:
        return (apx * apx + apy * apy) <= tol * tol

    # Colinealidad mediante producto cruzado 2D
    cross = abs(abx * apy - aby * apx)
    if cross > tol * (ab_len_sq ** 0.5):
        return False

    t = (apx * abx + apy * aby) / ab_len_sq
    return -tol <= t <= 1.0 + tol


def orientation(p: Point, q: Point, r: Point) -> int:
    """Devuelve 0 si colineales, 1 si sentido horario, 2 si antihorario."""
    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    if abs(val) < 1e-12:
        return 0
    return 1 if val > 0 else 2


def on_segment(p: Point, q: Point, r: Point) -> bool:
    """Comprueba si el punto q colineal con pr yace sobre el segmento pr."""
    return point_on_segment_parametric(p, r, q)


def segments_intersect(p1: Point, q1: Point, p2: Point, q2: Point) -> bool:
    """Test estándar de intersección de dos segmentos cerrados p1q1 y p2q2."""
    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and on_segment(p1, p2, q1):
        return True
    if o2 == 0 and on_segment(p1, q2, q1):
        return True
    if o3 == 0 and on_segment(p2, p1, q2):
        return True
    if o4 == 0 and on_segment(p2, q1, q2):
        return True

    return False


def segment_intersection_point(p1: Point, q1: Point, p2: Point, q2: Point) -> Optional[Point]:
    """Calcula el punto de intersección en 2D entre p1q1 y p2q2 si existe."""
    if not segments_intersect(p1, q1, p2, q2):
        return None

    x1, y1 = p1
    x2, y2 = q1
    x3, y3 = p2
    x4, y4 = q2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) > 1e-12:
        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
        inter = (px, py)
        if point_on_segment_parametric(p1, q1, inter) and point_on_segment_parametric(p2, q2, inter):
            return inter

    # Si son colineales y se solapan, devolvemos un punto válido en el solapamiento
    for candidate in (p1, q1, p2, q2):
        if point_on_segment_parametric(p1, q1, candidate) and point_on_segment_parametric(p2, q2, candidate):
            return candidate
    return None


def point_in_polygon(pt: Point, poly: Polygon) -> bool:
    """Ray-casting para determinar si un punto interior está dentro de un polígono."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_inters = x1 + (y - y1) * (x2 - x1) / (y2 - y1 + 1e-15)
            if x < x_inters:
                inside = not inside
    return inside


def segment_hits_nofly(p1: Point, p2: Point, no_fly_zones: List[Polygon]) -> bool:
    """Comprueba si el segmento p1-p2 cruza o entra en alguna zona no-fly."""
    mid = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
    for poly in no_fly_zones:
        if point_in_polygon(mid, poly):
            return True
        m = len(poly)
        for i in range(m):
            a = poly[i]
            b = poly[(i + 1) % m]
            if p1 in (a, b) or p2 in (a, b):
                continue
            if segments_intersect(p1, p2, a, b):
                return True
    return False