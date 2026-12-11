/* Bounded target-ADM iteration using the pinned TwoPunctures Newton and
 * spectral endpoint routines. */
#include "BHaH_defines.h"
#include "TP_utilities.h"
#include "TwoPunctures.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* M_i = a_i m_i + m0*m1/(4b). Select the positive root without subtracting
 * nearly equal numbers. Both updates use the same spectrally evaluated u_i. */
static REAL mass_root(REAL target, REAL other, REAL a, REAL c) {
  REAL s = c + other - target;
  REAL h = hypot(s, 2. * sqrt(c * target));
  return (s >= 0. ? 2. * c * target / (s + h) : (h - s) / 2.) / a;
}

/* Evaluate the exact coupled equation for a trial field. The target ADM
 * identities determine trial bare masses before we measure the PDE. */
static REAL coupled_norm(ID_persist_struct trial, REAL *F, derivs u) {
  const int na = trial.npoints_A, nb = trial.npoints_B, np = trial.npoints_phi;
  const REAL b = trial.par_b;
  const REAL a0 = 1. + PunctIntPolAtArbitPosition(trial, 0, 1, na, nb, np, trial.v, b, 0., 0.);
  const REAL a1 = 1. + PunctIntPolAtArbitPosition(trial, 0, 1, na, nb, np, trial.v, -b, 0., 0.);
  if (!(isfinite(a0) && a0 > 0. && isfinite(a1) && a1 > 0.)) return INFINITY;
  const REAL c = 4. * b * a0 * a1;
  trial.mp = trial.par_m_plus = mass_root(trial.target_M_plus, trial.target_M_minus, a0, c);
  trial.mm = trial.par_m_minus = mass_root(trial.target_M_minus, trial.target_M_plus, a1, c);
  if (!(isfinite(trial.mp) && trial.mp > 0. && isfinite(trial.mm) && trial.mm > 0.)) return INFINITY;
  F_of_v(trial, 1, na, nb, np, trial.v, F, u);
  REAL norm = 0.;
  for (int j = 0; j < na * nb * np; j++) {
    if (!isfinite(F[j])) return INFINITY;
    norm = fmax(norm, fabs(F[j]));
  }
  return norm;
}

/* Anderson mixing with one previous residual of the target-conditioned
 * field map. Reject extrapolation if it worsens the nonlinear coupled
 * residual relative to the ordinary Newton proposal at its own ADM masses. */
static void mix_field(ID_persist_struct *par, int n, REAL *F, derivs u, REAL *old,
                      REAL *last_delta, REAL *last_proposal, int has_history) {
  REAL numerator = 0., denominator = 0.;
  for (int j = 0; j < n; j++) {
    const REAL delta = par->v.d0[j] - old[j];
    if (has_history) {
      const REAL difference = delta - last_delta[j];
      numerator += delta * difference;
      denominator += difference * difference;
    }
    last_delta[j] = delta;
  }
  const REAL gamma = denominator > 0. ? numerator / denominator : 0.;
  if (!isfinite(gamma) || gamma == 0.) {
    memcpy(last_proposal, par->v.d0, n * sizeof(REAL));
    return;
  }
  const REAL ordinary = coupled_norm(*par, F, u);
  const REAL bounded_gamma = fmax(-32., fmin(1., gamma));
  for (int j = 0; j < n; j++) {
    const REAL proposed = par->v.d0[j];
    par->v.d0[j] = proposed - bounded_gamma * (proposed - last_proposal[j]);
    last_proposal[j] = proposed;
  }
  const REAL mixed = coupled_norm(*par, F, u);
  if (!(mixed < ordinary))
    memcpy(par->v.d0, last_proposal, n * sizeof(REAL));
  if (par->verbose)
    fprintf(stderr, "ADM Anderson: gamma=%.6g ordinary=%.9e trial=%.9e accepted=%d\n",
            (double)bounded_gamma, (double)ordinary, (double)mixed, mixed < ordinary);
}

/* Normalized bare masses x_i=m_i/T_i and ADM errors e_i=M_i/T_i-1.
 * This outer map is only sampled after the field has converged at fixed
 * bare masses. Broyden's rank-one Jacobian update uses consecutive samples. */
typedef struct {
  REAL jac[2][2], previous_x[2], previous_error[2];
} mass_secant;

static void update_secant_masses(ID_persist_struct *par, mass_secant *state, int has_history) {
  const REAL target[2] = {par->target_M_plus, par->target_M_minus};
  const REAL x[2] = {par->mp / target[0], par->mm / target[1]};
  const REAL error[2] = {par->mp_adm / target[0] - 1., par->mm_adm / target[1] - 1.};
  REAL (*jac)[2] = state->jac;
  if (has_history) {
    REAL step[2] = {x[0] - state->previous_x[0], x[1] - state->previous_x[1]};
    const REAL length2 = step[0] * step[0] + step[1] * step[1];
    if (length2 > 0.)
      for (int i = 0; i < 2; i++) {
        const REAL mismatch = error[i] - state->previous_error[i] - jac[i][0] * step[0] - jac[i][1] * step[1];
        for (int j = 0; j < 2; j++) jac[i][j] += mismatch * step[j] / length2;
      }
  }
  REAL det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
  if (!isfinite(det) || det <= 1.e-12) {
    jac[0][0] = jac[1][1] = det = 1.;
    jac[0][1] = jac[1][0] = 0.;
  }
  const REAL change0 = (jac[0][1] * error[1] - jac[1][1] * error[0]) / det;
  const REAL change1 = (jac[1][0] * error[0] - jac[0][0] * error[1]) / det;
  /* Limit each change to half its current mass and preserve positivity. */
  const REAL scale = fmax(1., 2. * fmax(fabs(change0) / x[0], fabs(change1) / x[1]));
  memcpy(state->previous_x, x, sizeof(x));
  memcpy(state->previous_error, error, sizeof(error));
  par->mp = par->par_m_plus = (x[0] + change0 / scale) * target[0];
  par->mm = par->par_m_minus = (x[1] + change1 / scale) * target[1];
}

int tp_solve_target_masses(ID_persist_struct *par, int mass_maxit, int accelerate,
                           int outer_secant, const REAL *initial_values) {
  const int na = par->npoints_A, nb = par->npoints_B, np = par->npoints_phi;
  const int n = na * nb * np;
  const REAL b = par->par_b, target0 = par->target_M_plus, target1 = par->target_M_minus;
  REAL *F = dvector(0, n - 1);
  REAL *old = accelerate ? dvector(0, n - 1) : NULL;
  REAL *last_delta = accelerate ? dvector(0, n - 1) : NULL;
  REAL *last_proposal = accelerate ? dvector(0, n - 1) : NULL;
  derivs u;
  allocate_derivs(&u, n);
  allocate_derivs(&par->v, n);
  allocate_derivs(&par->cf_v, n);
  if (initial_values) memcpy(par->v.d0, initial_values, n * sizeof(REAL));
  else memset(par->v.d0, 0, n * sizeof(REAL));
  int status = 1, mass_updates = 0, newton_steps = 0;
  mass_secant secant = {.jac = {{1., 0.}, {0., 1.}}};
  while (true) {
    F_of_v(*par, 1, na, nb, np, par->v, F, u);
    REAL residual = 0.;
    for (int j = 0; j < n; j++) {
      if (!isfinite(F[j])) {
        residual = INFINITY;
        break;
      }
      residual = fmax(residual, fabs(F[j]));
    }
    if (!isfinite(residual)) break;
    const REAL a0 = 1. + PunctIntPolAtArbitPosition(*par, 0, 1, na, nb, np, par->v, b, 0., 0.);
    const REAL a1 = 1. + PunctIntPolAtArbitPosition(*par, 0, 1, na, nb, np, par->v, -b, 0., 0.);
    if (!(isfinite(a0) && a0 > 0. && isfinite(a1) && a1 > 0.)) break;
    const REAL interaction = par->mp * par->mm / (4. * b);
    par->mp_adm = a0 * par->mp + interaction;
    par->mm_adm = a1 * par->mm + interaction;
    const REAL mass_error = fmax(fabs(target0 - par->mp_adm), fabs(target1 - par->mm_adm));
    if (par->verbose)
      fprintf(stderr, "Target iteration: mass_updates=%d Newton_steps=%d ADM_error=%.9e residual=%.9e\n",
              mass_updates, newton_steps, (double)mass_error, (double)residual);
    if (mass_error <= par->adm_tol && residual <= par->Newton_tol) {
      SpecCoef(na, nb, np, 0, par->v.d0, par->cf_v.d0);
      par->E = par->mp + par->mm - 4. * b * PunctEvalAtArbitPosition(par->v.d0, 0, 1, 0, 0, 1, na, nb, np);
      status = !isfinite(par->E);
      break;
    }
    if (mass_error > par->adm_tol && (!outer_secant || residual <= par->Newton_tol)) {
      if (mass_updates >= mass_maxit) break;
      if (outer_secant) {
        update_secant_masses(par, &secant, mass_updates > 0);
      } else {
        const REAL c = 4. * b * a0 * a1;
        par->mp = par->par_m_plus = mass_root(target0, target1, a0, c);
        par->mm = par->par_m_minus = mass_root(target1, target0, a1, c);
      }
      if (!(isfinite(par->mp) && par->mp > 0. && isfinite(par->mm) && par->mm > 0.)) break;
      mass_updates++;
      /* The equation has changed. Recheck it before a Newton step, including
       * Brill-Lindquist data which needs only this algebraic mass update. */
      continue;
    }
    if (newton_steps >= par->Newton_maxit) break;
    if (accelerate) memcpy(old, par->v.d0, n * sizeof(REAL));
    TP_Newton(*par, 1, na, nb, np, par->v, par->Newton_tol, 1);
    if (accelerate)
      mix_field(par, n, F, u, old, last_delta, last_proposal, newton_steps > 0);
    newton_steps++;
  }
  if (accelerate) {
    free_dvector(old, 0, n - 1);
    free_dvector(last_delta, 0, n - 1);
    free_dvector(last_proposal, 0, n - 1);
  }
  free_derivs(&u, n);
  free_dvector(F, 0, n - 1);
  if (status)
    fprintf(stderr, "TwoPunctures target solve failed after %d ADM updates and %d field Newton steps\n",
            mass_updates, newton_steps);
  return status;
}
