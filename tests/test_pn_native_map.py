"""Check the coordinate pullback on physical native fields of both parities."""

import numpy as np
import pytest

from pinndorama.solvers.punctures_3d import pn_native_map as mapped, pn_native_stencil


def errors(n, m):
    sx, st = (np.arange(n) + 0.5) / n, np.pi * (np.arange(n) + 0.5) / n
    fx, ft = mapped.AxisMap(1.0, 0.4264, 1.0, 8), mapped.AxisMap(np.pi, 0.87, 0.4264, 8)
    x, t = fx.evaluate(sx)[0], ft.evaluate(st)[0]
    # Include the nonuniform outer ghost as it is actually evaluated by the native solver.
    xx, tt = np.meshgrid(np.r_[x, fx.evaluate(1 + 0.5 / n)[0]], t, indexing="ij")

    def trig(x, t):
        k, l = 2.13, 3
        if m == 1:
            return (
                np.sin(k * x),
                k * np.cos(k * x),
                -k * k * np.sin(k * x),
                np.sin(l * t),
                l * np.cos(l * t),
                -l * l * np.sin(l * t),
            )
        return (
            np.cos(k * x),
            -k * np.sin(k * x),
            -k * k * np.cos(k * x),
            np.cos(l * t),
            -l * np.sin(l * t),
            -l * l * np.cos(l * t),
        )

    a, ax, axx, c, ct, ctt = trig(xx, tt)

    def flat(x):
        return x[:-1].ravel()

    coeff = dict(
        k00=flat(0.7 + 0.04 * xx),
        k11=flat(0.38 + 0.02 * np.cos(tt)),
        k0=flat(0.11 + 0.13 * xx),
        k1=flat(0.06 + 0.21 * np.cos(tt)),
        k_f=flat(-0.13 + 0.08 * xx),
        k22=flat(0.22 + 0.03 * xx),
        inv_s=flat(0.8 + 0.07 * xx),
        J=flat(1 + 0.01 * xx),
    )
    rob = dict(rob_cf=1 + 0.2 * np.sin(t), rob_c0=0.8 + 0.1 * np.sin(t), rob_c1=0.23 + 0.05 * np.cos(t))
    grid = dict(xx0_1d=x, xx1_1d=t, pde=coeff, rob=rob, src_3d=np.ones((n * n, 3)))
    computed, ratio = mapped.grid_coefficients(grid, sx, st, (fx, ft))
    reaction = flat(0.3 + 0.09 * xx)
    exact = ratio * (
        (coeff["k_f"] + reaction * coeff["inv_s"] - m * m * coeff["k22"]) * flat(a * c)
        + coeff["k00"] * flat(axx * c)
        + coeff["k11"] * flat(a * ctt)
        + coeff["k0"] * flat(ax * c)
        + coeff["k1"] * flat(a * ct)
    )
    v = pn_native_stencil.matrix(computed, 1 / n, np.pi / n, ratio * reaction, m) @ (a * c).ravel()
    a, ax, _, c, ct, _ = trig(1.0, t)
    boundary = rob["rob_cf"] * a * c + rob["rob_c0"] * ax * c + rob["rob_c1"] * a * ct
    local = (v[:-n] - exact).reshape(n, n)
    return np.array(
        [
            np.max(abs(local)),
            np.max(abs(local[:2])),
            np.max(abs(local[:, -2:])),
            np.max(abs(local[-1])),
            np.max(abs(v[-n:] - boundary)),
        ]
    )


@pytest.mark.parametrize("mode", [0, 1])
def test_mapped_operator_order_and_physical_robin(mode):
    e = np.array([errors(n, mode) for n in (48, 96, 192)])
    assert np.min(np.log2(e[1] / e[2])) > 3.65, e


def test_monotonic_inverse_reflections_and_native_spline_derivatives():
    fx, ft = mapped.AxisMap(1.0, 0.4264, 1.0, 8), mapped.AxisMap(np.pi, 0.83, 0.4264, 8)
    for f in (fx, ft, mapped.AxisMap(1.0, 1.0, 1.0, 8)):
        z = np.linspace(0, f.extent, 331)
        p, d, _ = f.evaluate(z)
        np.testing.assert_allclose(f.inverse(p), z, rtol=0, atol=5e-15)
        np.testing.assert_allclose(f.evaluate(-z[:9])[0], -p[:9], atol=4e-16)
        np.testing.assert_allclose(f.evaluate(2 * f.extent - z[-9:])[0], 2 * f.extent - p[-9:], atol=1e-15)
        assert d.min() >= min(f.left, f.right) - 1e-14
    n = 128
    x = (np.arange(n) + 0.5) / n
    t = x * np.pi
    xx, tt = np.meshgrid(fx.evaluate(np.r_[x, 1 + 0.5 / n])[0], ft.evaluate(t)[0], indexing="ij")
    raw = (np.cos(2.3 * xx) * np.cos(2 * tt))[None]
    p = mapped.MappedPilot(dict(xx0=x, xx1=t, raw_modes=raw), (fx, ft))
    a = np.array([0.018, 0.14, 0.38, 0.72])
    b = np.array([0.025, 0.62, 1.83, 2.94])
    for order, target, tol in [
        ((0, 0), np.cos(2.3 * a) * np.cos(2 * b), 2e-7),
        ((1, 0), -2.3 * np.sin(2.3 * a) * np.cos(2 * b), 1.5e-5),
        ((0, 2), -4 * np.cos(2.3 * a) * np.cos(2 * b), 0.006),
    ]:
        np.testing.assert_allclose(p.modes(a, b, *order)[:, 0], target, rtol=0, atol=tol)


def test_polar_sampling_tracks_each_target_mass_and_own_spin():
    from types import SimpleNamespace

    settings = dict(endpoint_power=8, identity_spin=0.9)

    def mapped_axes(masses, light_spin, heavy_spin):
        case = SimpleNamespace(targets=masses, inputs=(1.0, 10.0, 0.0, 0.0, light_spin, 0.0, 0.0, heavy_spin))
        return mapped.maps_for_arm(case, settings, "horizon")

    radial, polar = mapped_axes((10 / 11, 1 / 11), 0.9, -0.9)
    assert radial.left == polar.right
    assert radial.right == polar.left == 1.0
    assert polar.right == pytest.approx(np.sqrt(2 / 11))
    swapped_radial, swapped_polar = mapped_axes((1 / 11, 10 / 11), -0.9, 0.9)
    assert swapped_polar.left == polar.right and swapped_polar.right == polar.left
    assert swapped_radial == radial
    for axis in mapped_axes((0.5, 0.5), 0.9, -0.9):
        assert axis.left == axis.right == 1.0


def test_mapped_targets_mix_only_at_common_physical_coordinates():
    n = 64
    x = (np.arange(n) + .5) / n
    t = np.pi * x
    grid_x = np.r_[x, 1 + .5 / n]
    source_maps = (mapped.AxisMap(1., .88, 1., 8), mapped.AxisMap(np.pi, 1., .88, 8))
    common = (mapped.AxisMap(1., .4264, 1., 8), mapped.AxisMap(np.pi, 1., .4264, 8))

    def raw(u, v):
        return np.stack(np.broadcast_arrays(np.cos(2*u) * np.cos(v), np.sin(u) * np.sin(v),
                                            .3 * np.sin(3*u) * np.sin(2*v)))

    r, a = source_maps[0].evaluate(grid_x)[0], source_maps[1].evaluate(t)[0]
    target = mapped.MappedPilot(dict(xx0=x, xx1=t, raw_modes=raw(r[:, None], a[None, :])), source_maps)
    transferred = target.common_grid(x, t, common)
    r, a = common[0].evaluate(grid_x)[0], common[1].evaluate(t)[0]
    np.testing.assert_allclose(transferred, raw(r[:, None], a[None, :]), rtol=0, atol=6e-7)
    reference = raw(r[:, None], a[None, :])
    pilot, = mapped.spatial_pilots((.4 * transferred + .6 * reference)[None], x, t, mapped.map_record(common))
    check_x = np.r_[0., .031, .25, .84, 1.]
    check_t = np.r_[0., np.pi, 2.8, 1.03, .92]
    np.testing.assert_allclose(pilot.modes(check_x, check_t).T, raw(check_x, check_t), rtol=0, atol=1e-6)
