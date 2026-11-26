"""Pure passing-lane geometry functions (no pandas, no I/O, PR-ready)."""

import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon


def build_passing_cone(
    origin,
    target,
    half_angle_deg: float = 8.0,
    min_width: float = 1.0,
    max_width: float = 4.5,
    origin_half_width: float = 0.6,
):
    origin = np.asarray(origin, float)
    target = np.asarray(target, float)
    vec = target - origin
    dist = np.linalg.norm(vec)
    if dist < 2.0:
        return None
    u = vec / dist
    perp = np.array([-u[1], u[0]])
    spread = max(min_width, min(dist * np.tan(np.radians(half_angle_deg)), max_width))
    return Polygon(
        [
            origin + perp * origin_half_width,
            target + perp * spread,
            target - perp * spread,
            origin - perp * origin_half_width,
        ]
    )


def evaluate_lane_obstruction(
    cone,
    origin,
    target,
    defender_positions: dict,
    r_def: float = 1.3,
    decay_mult: float = 1.5,
) -> dict:
    if cone is None or not defender_positions:
        return {"total_obstruction": 0.0, "primary_blocker_id": None, "defender_credits": {}}
    line = LineString([origin, target])
    credits = {}
    for did, (x, y) in defender_positions.items():
        p = Point(x, y)
        if cone.intersects(p.buffer(r_def)):
            credits[did] = float(np.clip(1.0 - line.distance(p) / (r_def * decay_mult), 0.0, 1.0))
    credits = {k: v for k, v in credits.items() if v > 0}
    if not credits:
        return {"total_obstruction": 0.0, "primary_blocker_id": None, "defender_credits": {}}
    return {
        "total_obstruction": min(1.0, sum(credits.values())),
        "primary_blocker_id": max(credits, key=credits.get),
        "defender_credits": credits,
    }


def _seg_dist(px, py, ax, ay, bx, by):
    """Distance from points (px, py) to segments a -> b (broadcastable arrays)."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / np.where(L2 == 0, 1, L2), 0, 1)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def lane_credits_vec(
    origin,
    target,
    dx,
    dy,
    half_angle_deg: float = 8.0,
    min_width: float = 1.0,
    max_width: float = 4.5,
    origin_half_width: float = 0.6,
    r_def: float = 1.3,
    decay_mult: float = 1.5,
):
    """Vectorised obstruction score Omega for one lane.

    Returns (credits array aligned with dx/dy, Omega).
    """
    dx = np.asarray(dx, float)
    dy = np.asarray(dy, float)
    ox, oy = origin
    tx, ty = target
    vx, vy = tx - ox, ty - oy
    dist = math.hypot(vx, vy)
    if dist < 2.0 or dx.size == 0:
        return np.zeros(dx.size), 0.0
    ux, uy = vx / dist, vy / dist
    qx, qy = -uy, ux
    spread = max(min_width, min(dist * math.tan(math.radians(half_angle_deg)), max_width))
    P = np.array(
        [
            [ox + qx * origin_half_width, oy + qy * origin_half_width],
            [tx + qx * spread, ty + qy * spread],
            [tx - qx * spread, ty - qy * spread],
            [ox - qx * origin_half_width, oy - qy * origin_half_width],
        ]
    )
    A, B = P, np.roll(P, -1, axis=0)
    edge_d = np.min(
        _seg_dist(
            dx[:, None],
            dy[:, None],
            A[None, :, 0],
            A[None, :, 1],
            B[None, :, 0],
            B[None, :, 1],
        ),
        axis=1,
    )
    cross = (B[None, :, 0] - A[None, :, 0]) * (dy[:, None] - A[None, :, 1]) - (
        B[None, :, 1] - A[None, :, 1]
    ) * (dx[:, None] - A[None, :, 0])
    inside = np.all(cross >= 0, axis=1) | np.all(cross <= 0, axis=1)
    touches = inside | (edge_d <= r_def)
    line_d = _seg_dist(dx, dy, ox, oy, tx, ty)
    cred = np.where(touches, np.clip(1.0 - line_d / (r_def * decay_mult), 0.0, 1.0), 0.0)
    return cred, float(min(1.0, cred.sum()))
