"""Separable endpoint refinement of the fixed SinhSymTP meridional coordinates."""

from dataclasses import asdict, dataclass

import numpy as np

from . import pn_core
from .fourier_pilot_field import PilotInterpolator

TARGET_FORMAT = "pinndorama_pn_horizon_fourth_order_teacher_v1"


@dataclass(frozen=True)
class AxisMap:
    extent: float
    left: float
    right: float
    power: int

    def __post_init__(self):
        if (
            not 0 < self.extent
            or not 0 < self.left <= 1
            or not 0 < self.right <= 1
            or type(self.power) is not int
            or self.power < 2
        ):
            raise ValueError("invalid endpoint map parameters")

    def evaluate(self, computational):
        """Return the physical native coordinate and its first and second computational derivatives."""
        x = np.asarray(computational, dtype=float)
        if self.left == self.right == 1.0:
            return x, np.ones_like(x), np.zeros_like(x)
        z = x / self.extent

        def bump(v):
            k = self.power
            sin, cos = np.sin(np.pi * v), np.cos(np.pi * v)
            c = 0.5 * (1 + cos)
            cp, cpp = -0.5 * np.pi * sin, -0.5 * np.pi**2 * cos
            h = c**k
            hp = k * c ** (k - 1) * cp
            hpp = k * ((k - 1) * c ** (k - 2) * cp**2 + c ** (k - 1) * cpp)
            return (
                sin * h / np.pi,
                cos * h + sin * hp / np.pi,
                -np.pi * sin * h + 2 * cos * hp + sin * hpp / np.pi,
            )

        a, da, dda = bump(z)
        b, db, ddb = bump(1 - z)
        y = z - (1 - self.left) * a + (1 - self.right) * b
        dy = 1 - (1 - self.left) * da - (1 - self.right) * db
        ddy = (-(1 - self.left) * dda + (1 - self.right) * ddb) / self.extent
        return self.extent * y, dy, ddy

    def inverse(self, physical):
        value = np.asarray(physical, dtype=float)
        if self.left == self.right == 1.0:
            return value
        x = value.copy()
        lo, hi = value - self.extent, value + self.extent
        for _ in range(30):
            y, slope, _ = self.evaluate(x)
            residual = y - value
            if np.max(abs(residual), initial=0.0) <= 8 * np.finfo(float).eps * self.extent:
                return x
            lo = np.where(residual < 0, x, lo)
            hi = np.where(residual > 0, x, hi)
            new = x - residual / slope
            x = np.where((new >= lo) & (new <= hi), new, (lo + hi) / 2)
        raise ValueError("failed to invert monotone native sampling map")


def horizon_radii(case):
    return np.array(
        [
            pn_core.single_hole_horizon_radius(m, s)
            for m, s in zip(case.targets, (case.inputs[7], case.inputs[4]), strict=True)
        ]
    )


def axes(case, settings):
    radii = horizon_radii(case)
    ref = pn_core.single_hole_horizon_radius(0.5, settings["identity_spin"])
    heavy, light = np.minimum(1.0, np.sqrt(np.asarray(radii) / ref))
    power = settings["endpoint_power"]
    return AxisMap(1.0, min(heavy, light), 1.0, power), AxisMap(np.pi, heavy, light, power)


def maps_for_arm(case, settings, sampling):
    if sampling == "horizon":
        return axes(case, settings)
    if sampling == "uniform":
        return tuple(AxisMap(extent, 1.0, 1.0, settings["endpoint_power"]) for extent in (1.0, np.pi))
    raise ValueError("unknown native sampling arm")


def map_record(maps):
    return [asdict(axis) for axis in maps]


def spatial_pilots(raw, x, t, coordinate_map=None):
    maps = tuple(AxisMap(**record) for record in coordinate_map) if coordinate_map else None
    result = []
    for row in raw:
        field = dict(xx0=x, xx1=t, raw_modes=row)
        result.append(MappedPilot(field, maps) if maps else PilotInterpolator(field))
    return result


def grid_coefficients(grid, computational_x, computational_t, maps):
    """Transform a J_native-weighted physical operator and Robin functional to uniform computational knots."""
    xr, xp, xpp = maps[0].evaluate(computational_x)
    tr, tp, tpp = maps[1].evaluate(computational_t)
    np.testing.assert_allclose(xr, grid["xx0_1d"], atol=2e-15, rtol=0)
    np.testing.assert_allclose(tr, grid["xx1_1d"], atol=2e-15, rtol=0)
    ratio = (xp[:, None] * tp[None, :]).ravel()
    if np.min(ratio) <= 0:
        raise ValueError("nonpositive physical Jacobian in sampling map")
    coeff = dict(grid["pde"])
    rx, rxx = np.repeat(xp, len(tp)), np.repeat(xpp, len(tp))
    at, att = np.tile(tp, len(xp)), np.tile(tpp, len(xp))
    for drift, second, first, curvature in (("k0", "k00", rx, rxx), ("k1", "k11", at, att)):
        coeff[drift] = ratio * (coeff[drift] / first - coeff[second] * curvature / first**3)
        coeff[second] = ratio * coeff[second] / first**2
    for key in ("k_f", "k22", "J"):
        coeff[key] = ratio * coeff[key]
    robin = dict(grid["rob"])
    robin["rob_c0"] = robin["rob_c0"] / maps[0].evaluate(1.0)[1]
    robin["rob_c1"] = robin["rob_c1"] / tp
    return (
        dict(
            grid,
            xx0_1d=computational_x,
            xx1_1d=computational_t,
            pde=coeff,
            rob=robin,
            src_3d=ratio[:, None] * grid["src_3d"],
        ),
        ratio,
    )


class MappedPilot(PilotInterpolator):
    """Return fields and raw-field derivatives in the original native coordinates."""

    def __init__(self, archive, maps):
        super().__init__(archive)
        self.maps = maps

    def common_grid(self, x, t, maps):
        """Evaluate every channel at the common map's physical knots, including its outer ghost."""
        x = np.r_[x, x[-1] + (x[1] - x[0])]
        r = self.maps[0].inverse(maps[0].evaluate(x)[0])
        a = self.maps[1].inverse(maps[1].evaluate(t)[0])
        if r[-1] > self.bounds[1] + 8 * np.finfo(float).eps:
            raise ValueError("common outer ghost lies outside the sampled target field")
        return np.stack([spline(r, a, grid=True) for spline in self._splines])

    def modes(self, xx0, xx1, dx=0, dy=0):
        fx, ft = self.maps
        x, t = fx.inverse(xx0), ft.inverse(xx1)
        u = super().modes(x, t, dx, dy)
        if dx == dy == 0:
            return u
        _, xp, xpp = fx.evaluate(x)
        _, tp, tpp = ft.evaluate(t)
        shape = np.broadcast_shapes(x.shape, t.shape)
        xp, xpp, tp, tpp = [np.broadcast_to(v, shape).reshape(-1, 1) for v in (xp, xpp, tp, tpp)]
        if dx <= 1 and dy <= 1:
            return u / (xp**dx * tp**dy)
        if (dx, dy) == (2, 0):
            return u / xp**2 - super().modes(x, t, 1, 0) * xpp / xp**3
        if (dx, dy) == (0, 2):
            return u / tp**2 - super().modes(x, t, 0, 1) * tpp / tp**3
        raise ValueError("native sampling audit supports at most two derivatives")
