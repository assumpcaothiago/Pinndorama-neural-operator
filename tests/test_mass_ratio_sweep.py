"""A joint multi-case target with a known shared Fourier head."""

import jax
import numpy as np

from pinndorama.solvers.punctures_3d import config, mass_ratio_sweep


def test_shared_modal_update_thresholds_and_recovers_rank_three_head():
    config.enable_jax_x64()
    rng = np.random.default_rng(580)
    q = np.linspace(1., 2., 7)
    branch = np.column_stack((np.ones(len(q)), q, np.tanh(1.6 * (q - 1.5))))
    left, lift, _ = mass_ratio_sweep.branch_coordinates(branch)
    head = rng.normal(size=(3, 4, 2)) * .01
    target = np.einsum("bk,kfc->bfc", branch, head)

    def make_grid(n, shift):
        phi = (np.arange(12) + .5 + shift) * (2 * np.pi / 12)
        basis = tuple(rng.normal(size=(rows, 4)) for rows in (n, n, 5))
        phase = np.stack((np.cos(phi), np.sin(phi)))
        fields = tuple(np.einsum("nf,bfc->bnc", a, target) @ phase for a in basis)
        state = np.zeros_like(fields[0]), -fields[1], -fields[2]
        eq = (np.ones((len(q), n, 1)), np.zeros((n, len(phi))),
              np.ones((n, 1)) / np.sqrt(n), np.ones((5, 1)) / np.sqrt(5))
        return basis, phase, state, eq

    basis, phase, state, eq = make_grid(27, 0.)
    guard_basis, guard_phase, guard, guard_eq = make_grid(25, .5)
    initial_guard = mass_ratio_sweep.batch_residual(guard, *guard_eq)[2]
    args = jax.device_put((basis, guard_basis, state, guard, eq, guard_eq, phase, guard_phase,
                          np.zeros(12), left, lift, 1., 1., initial_guard, True))
    executable = mass_ratio_sweep.mode_step.lower(*args).compile()
    with jax.transfer_guard("disallow"):
        current, shifted, update, accepted = jax.block_until_ready(executable(*args))
    assert bool(accepted)
    np.testing.assert_allclose(update, head, rtol=2e-10, atol=1e-13)
    for result, equation in ((current, eq), (shifted, guard_eq)):
        norms = mass_ratio_sweep.batch_residual(result, *equation)[2]
        assert np.asarray(norms).max() < 1e-12

    # A lowered executable cannot retrace. Feed it a distinct same-shape
    # parameter batch and its corresponding residual from the same head.
    new_q = np.linspace(1.04, 1.98, len(q))
    new_branch = np.column_stack((np.ones(len(q)), new_q, np.tanh(1.6 * (new_q - 1.5))))
    new_target = np.einsum("bk,kfc->bfc", new_branch, head)
    new_left, new_lift, _ = mass_ratio_sweep.branch_coordinates(new_branch)

    def new_state(basis, phase, previous):
        return (previous[0], -(np.einsum("nf,bfc->bnc", basis[1], new_target) @ phase),
                -(np.einsum("nf,bfc->bnc", basis[2], new_target) @ phase))

    new_train = new_state(basis, phase, state)
    new_guard = new_state(guard_basis, guard_phase, guard)
    new_guard_norm = mass_ratio_sweep.batch_residual(new_guard, *guard_eq)[2]
    new_args = jax.device_put((*args[:2], new_train, new_guard, *args[4:9],
                               new_left, new_lift, *args[11:13], new_guard_norm, args[-1]))
    with jax.transfer_guard("disallow"):
        _, _, new_update, improved = jax.block_until_ready(executable(*new_args))
    assert bool(improved)
    np.testing.assert_allclose(new_update, head, rtol=2e-10, atol=1e-13)

    capped = (*args[:12], jax.device_put(0.), *args[13:])
    _, _, zero, accepted = mass_ratio_sweep.mode_step(*capped)
    assert not bool(accepted)
    np.testing.assert_array_equal(zero, 0.)
