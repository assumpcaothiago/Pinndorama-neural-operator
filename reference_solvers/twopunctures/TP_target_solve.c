/* Bounded target-ADM iteration using the pinned TwoPunctures Newton and
 * spectral endpoint routines. No field or bare-mass estimate is imported. */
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

int tp_solve_target_masses(ID_persist_struct *par, int mass_maxit, int accelerate) {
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
  for (int j = 0; j < n; j++) par->v.d0[j] = 0.;
  int status = 1, mass_updates = 0, newton_steps = 0;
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
    if (mass_error > par->adm_tol) {
      if (mass_updates >= mass_maxit) break;
      const REAL c = 4. * b * a0 * a1;
      par->mp = par->par_m_plus = mass_root(target0, target1, a0, c);
      par->mm = par->par_m_minus = mass_root(target1, target0, a1, c);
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
