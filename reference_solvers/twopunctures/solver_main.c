#include "BHaH_defines.h"
#include "TP_binary_format.h"
#include "TP_utilities.h"
#include "TwoPunctures.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void TP_solve(ID_persist_struct *par);
extern int tp_solve_target_masses(ID_persist_struct *par, int mass_maxit, int accelerate,
                                  int outer_secant, const REAL *initial_values);

typedef struct {
  const char *output_path;
  const char *initial_tp_binary;
  double bare_mass_0;
  double bare_mass_1;
  double target0, target1, adm_tol;
  int adm_maxit;
  double zPunc;
  double P0[3];
  double P1[3];
  double S0[3];
  double S1[3];
  int npoints_A;
  int npoints_B;
  int npoints_phi;
  double newton_tol;
  int newton_maxit;
  bool has_output;
  bool has_bare_mass_0;
  bool has_bare_mass_1;
  bool has_target0, has_target1, has_adm_option;
  bool adm_anderson, adm_secant;
  bool has_newton_maxit;
  bool has_zPunc;
  bool quiet;
} solver_cli_options;

static void print_usage(FILE *stream, const char *program) {
  fprintf(stream,
          "Usage: %s --output FILE --zPunc REAL [mass specification] [options]\n"
          "  --bare-mass-0 REAL --bare-mass-1 REAL  Prescribed bare puncture masses, or\n"
          "  --target-adm-0 REAL --target-adm-1 REAL  Prescribed individual puncture-end ADM masses\n"
          "\n"
          "Solve the conformally flat Bowen-York two-puncture Hamiltonian constraint\n"
          "with Ansorg's single-domain spectral method (TwoPunctures) and write a\n"
          "versioned TPSPEC01 spectral-coefficient binary.\n"
          "\n"
          "Coordinate convention (proper SO(3) cyclic rotation, det = +1):\n"
          "  Pinndorama (x, y, z) -> TwoPunctures (X, Y, Z) = (z, x, y)\n"
          "  Puncture 0 at (0, 0, +zPunc) -> TwoPunctures plus puncture at (+b, 0, 0)\n"
          "  Puncture 1 at (0, 0, -zPunc) -> TwoPunctures minus puncture at (-b, 0, 0)\n"
          "\n"
          "Options:\n"
          "  --P0-x REAL  --P0-y REAL  --P0-z REAL  Momentum of puncture 0 (default 0.0)\n"
          "  --P1-x REAL  --P1-y REAL  --P1-z REAL  Momentum of puncture 1 (default 0.0)\n"
          "  --S0-x REAL  --S0-y REAL  --S0-z REAL  Spin of puncture 0 (default 0.0)\n"
          "  --S1-x REAL  --S1-y REAL  --S1-z REAL  Spin of puncture 1 (default 0.0)\n"
          "  --npoints-A INT      Chebyshev collocation points in A (default 48, >= 4)\n"
          "  --npoints-B INT      Chebyshev collocation points in B (default 48, >= 4)\n"
          "  --npoints-phi INT    Fourier collocation points in phi (default 4, >= 4, even)\n"
          "  --newton-tol REAL    Newton max-residual tolerance (default 1e-12)\n"
          "  --newton-maxit INT   Maximum field Newton steps (default 15 bare, 25 target)\n"
          "  --adm-tol REAL       Absolute tolerance on each target ADM mass (default 1e-10)\n"
          "  --adm-maxit INT      Maximum bare-mass updates in target mode (default 40)\n"
          "  --adm-anderson       Try safeguarded field extrapolation during target-mass iteration\n"
          "  --adm-secant         Update target masses by a two-mass outer secant on converged fields\n"
          "  --initial-tp-binary FILE  Continue an independent target solve from same-physics TP coefficients\n"
          "  --quiet              Suppress TwoPunctures Newton/BiCGSTAB log output\n"
          "  -h, --help           Show this help message and exit\n",
          program);
}

static int parse_double_arg(const char *flag, const char *text, double *dest) {
  errno = 0;
  char *endptr = NULL;
  const double value = strtod(text, &endptr);
  if (errno != 0 || endptr == text || *endptr != '\0' || !isfinite(value)) {
    fprintf(stderr, "Invalid floating-point value for %s: '%s'\n", flag, text);
    return -1;
  }
  *dest = value;
  return 0;
}

static int parse_int_arg(const char *flag, const char *text, int *dest) {
  errno = 0;
  char *endptr = NULL;
  const long value = strtol(text, &endptr, 10);
  if (errno != 0 || endptr == text || *endptr != '\0' || value < -2147483647L || value > 2147483647L) {
    fprintf(stderr, "Invalid integer value for %s: '%s'\n", flag, text);
    return -1;
  }
  *dest = (int)value;
  return 0;
}

static int parse_cli(const int argc, const char *argv[], solver_cli_options *opts) {
  memset(opts, 0, sizeof(*opts));
  opts->npoints_A = 48;
  opts->npoints_B = 48;
  opts->npoints_phi = 4;
  opts->newton_tol = 1.0e-12;
  opts->newton_maxit = 15;
  opts->adm_tol = 1.e-10;
  opts->adm_maxit = 40;

  if (argc == 2 && (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0)) {
    print_usage(stdout, argv[0]);
    return 1;
  }

  for (int i = 1; i < argc; i++) {
    const char *arg = argv[i];
    if (strcmp(arg, "--quiet") == 0) {
      opts->quiet = true;
      continue;
    }
    if (strcmp(arg, "--adm-anderson") == 0) {
      opts->adm_anderson = true;
      opts->has_adm_option = true;
      continue;
    }
    if (strcmp(arg, "--adm-secant") == 0) {
      opts->adm_secant = true;
      opts->has_adm_option = true;
      continue;
    }
    if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
      print_usage(stdout, argv[0]);
      return 1;
    }
    if (i + 1 >= argc) {
      fprintf(stderr, "Missing value after %s\n", arg);
      return -1;
    }
    const char *val = argv[++i];
    if (strcmp(arg, "--output") == 0) {
      opts->output_path = val;
      opts->has_output = true;
    } else if (strcmp(arg, "--initial-tp-binary") == 0) {
      opts->initial_tp_binary = val;
      opts->has_adm_option = true;
    } else if (strcmp(arg, "--bare-mass-0") == 0) {
      if (parse_double_arg(arg, val, &opts->bare_mass_0) != 0)
        return -1;
      opts->has_bare_mass_0 = true;
    } else if (strcmp(arg, "--bare-mass-1") == 0) {
      if (parse_double_arg(arg, val, &opts->bare_mass_1) != 0)
        return -1;
      opts->has_bare_mass_1 = true;
    } else if (strcmp(arg, "--target-adm-0") == 0) {
      if (parse_double_arg(arg, val, &opts->target0) != 0) return -1;
      opts->has_target0 = true;
    } else if (strcmp(arg, "--target-adm-1") == 0) {
      if (parse_double_arg(arg, val, &opts->target1) != 0) return -1;
      opts->has_target1 = true;
    } else if (strcmp(arg, "--adm-tol") == 0) {
      if (parse_double_arg(arg, val, &opts->adm_tol) != 0) return -1;
      opts->has_adm_option = true;
    } else if (strcmp(arg, "--adm-maxit") == 0) {
      if (parse_int_arg(arg, val, &opts->adm_maxit) != 0) return -1;
      opts->has_adm_option = true;
    } else if (strcmp(arg, "--zPunc") == 0) {
      if (parse_double_arg(arg, val, &opts->zPunc) != 0)
        return -1;
      opts->has_zPunc = true;
    } else if (strcmp(arg, "--P0-x") == 0) {
      if (parse_double_arg(arg, val, &opts->P0[0]) != 0)
        return -1;
    } else if (strcmp(arg, "--P0-y") == 0) {
      if (parse_double_arg(arg, val, &opts->P0[1]) != 0)
        return -1;
    } else if (strcmp(arg, "--P0-z") == 0) {
      if (parse_double_arg(arg, val, &opts->P0[2]) != 0)
        return -1;
    } else if (strcmp(arg, "--P1-x") == 0) {
      if (parse_double_arg(arg, val, &opts->P1[0]) != 0)
        return -1;
    } else if (strcmp(arg, "--P1-y") == 0) {
      if (parse_double_arg(arg, val, &opts->P1[1]) != 0)
        return -1;
    } else if (strcmp(arg, "--P1-z") == 0) {
      if (parse_double_arg(arg, val, &opts->P1[2]) != 0)
        return -1;
    } else if (strcmp(arg, "--S0-x") == 0) {
      if (parse_double_arg(arg, val, &opts->S0[0]) != 0)
        return -1;
    } else if (strcmp(arg, "--S0-y") == 0) {
      if (parse_double_arg(arg, val, &opts->S0[1]) != 0)
        return -1;
    } else if (strcmp(arg, "--S0-z") == 0) {
      if (parse_double_arg(arg, val, &opts->S0[2]) != 0)
        return -1;
    } else if (strcmp(arg, "--S1-x") == 0) {
      if (parse_double_arg(arg, val, &opts->S1[0]) != 0)
        return -1;
    } else if (strcmp(arg, "--S1-y") == 0) {
      if (parse_double_arg(arg, val, &opts->S1[1]) != 0)
        return -1;
    } else if (strcmp(arg, "--S1-z") == 0) {
      if (parse_double_arg(arg, val, &opts->S1[2]) != 0)
        return -1;
    } else if (strcmp(arg, "--npoints-A") == 0) {
      if (parse_int_arg(arg, val, &opts->npoints_A) != 0)
        return -1;
    } else if (strcmp(arg, "--npoints-B") == 0) {
      if (parse_int_arg(arg, val, &opts->npoints_B) != 0)
        return -1;
    } else if (strcmp(arg, "--npoints-phi") == 0) {
      if (parse_int_arg(arg, val, &opts->npoints_phi) != 0)
        return -1;
    } else if (strcmp(arg, "--newton-tol") == 0) {
      if (parse_double_arg(arg, val, &opts->newton_tol) != 0)
        return -1;
    } else if (strcmp(arg, "--newton-maxit") == 0) {
      if (parse_int_arg(arg, val, &opts->newton_maxit) != 0)
        return -1;
      opts->has_newton_maxit = true;
    } else {
      fprintf(stderr, "Unknown argument: %s\n", arg);
      return -1;
    }
  }

  bool bare = opts->has_bare_mass_0 && opts->has_bare_mass_1 && !opts->has_target0 && !opts->has_target1;
  bool target = opts->has_target0 && opts->has_target1 && !opts->has_bare_mass_0 && !opts->has_bare_mass_1;
  if (!opts->has_output || !opts->has_zPunc || (!bare && !target)) {
    fprintf(stderr, "Supply output, zPunc, and exactly one complete pair of bare or target ADM masses.\n");
    return -1;
  }
  if (opts->adm_anderson && opts->adm_secant) {
    fprintf(stderr, "Choose one target-mass acceleration method\n");
    return -1;
  }
  if ((target && (opts->target0 <= 0. || opts->target1 <= 0. || opts->adm_tol <= 0. || opts->adm_maxit < 1))
      || (bare && opts->has_adm_option)) {
    fprintf(stderr, "ADM target masses, tolerance and update count must be positive and apply only in target mode.\n");
    return -1;
  }
  if (target && !opts->has_newton_maxit)
    opts->newton_maxit = 25;
  if (opts->bare_mass_0 < 0.0 || opts->bare_mass_1 < 0.0) {
    fprintf(stderr, "Bare masses must be non-negative.\n");
    return -1;
  }
  if (!(opts->zPunc > 0.0)) {
    fprintf(stderr, "--zPunc must be strictly positive.\n");
    return -1;
  }
  if (opts->npoints_A < 4 || opts->npoints_B < 4 || opts->npoints_phi < 4 || (opts->npoints_phi % 2) != 0) {
    fprintf(stderr, "Spectral grid requires npoints-A >= 4, npoints-B >= 4, and even npoints-phi >= 4.\n");
    return -1;
  }
  if (!(opts->newton_tol > 0.0) || opts->newton_maxit < 1) {
    fprintf(stderr, "--newton-tol must be positive and --newton-maxit must be >= 1.\n");
    return -1;
  }
  return 0;
}

int main(const int argc, const char *argv[]) {
  solver_cli_options opts;
  const int parse_status = parse_cli(argc, argv, &opts);
  if (parse_status > 0)
    return 0;
  if (parse_status < 0) {
    print_usage(stderr, argv[0]);
    return 1;
  }

  ID_persist_struct par;
  memset(&par, 0, sizeof(par));

  par.npoints_A = opts.npoints_A;
  par.npoints_B = opts.npoints_B;
  par.npoints_phi = opts.npoints_phi;
  par.Newton_maxit = opts.newton_maxit;
  par.Newton_tol = opts.newton_tol;
  par.adm_tol = opts.adm_tol;
  par.TP_epsilon = 0.0;
  par.TP_Tiny = 0.0;
  par.TP_Extend_Radius = 0.0;
  par.give_bare_mass = !opts.has_target0;
  par.verbose = !opts.quiet;
  par.keep_u_around = false;
  par.use_sources = false;
  par.rescale_sources = false;
  par.do_residuum_debug_output = false;
  par.do_initial_debug_output = false;
  par.multiply_old_lapse = false;
  par.solve_momentum_constraint = false;
  snprintf(par.grid_setup_method, sizeof(par.grid_setup_method), "evaluation");
  snprintf(par.initial_lapse, sizeof(par.initial_lapse), "psi^n");
  par.initial_lapse_psi_exponent = -2.0;

  /* Right-handed cyclic SO(3) rotation (det = +1):
   *   Pinndorama (x, y, z) -> TwoPunctures (X, Y, Z) = (z, x, y).
   * Puncture 0 at (0, 0, +zPunc) -> TwoPunctures plus at (+b, 0, 0).
   * Puncture 1 at (0, 0, -zPunc) -> TwoPunctures minus at (-b, 0, 0). */
  par.par_b = opts.zPunc;
  par.target_M_plus = opts.target0;
  par.target_M_minus = opts.target1;
  par.mp = par.par_m_plus = par.give_bare_mass ? opts.bare_mass_0 : opts.target0;
  par.mm = par.par_m_minus = par.give_bare_mass ? opts.bare_mass_1 : opts.target1;

  par.par_P_plus[0] = opts.P0[2];
  par.par_P_plus[1] = opts.P0[0];
  par.par_P_plus[2] = opts.P0[1];
  par.par_P_minus[0] = opts.P1[2];
  par.par_P_minus[1] = opts.P1[0];
  par.par_P_minus[2] = opts.P1[1];

  par.par_S_plus[0] = opts.S0[2];
  par.par_S_plus[1] = opts.S0[0];
  par.par_S_plus[2] = opts.S0[1];
  par.par_S_minus[0] = opts.S1[2];
  par.par_S_minus[1] = opts.S1[0];
  par.par_S_minus[2] = opts.S1[1];

  const int n1 = par.npoints_A;
  const int n2 = par.npoints_B;
  const int n3 = par.npoints_phi;
  const int64_t ntotal64 = (int64_t)n1 * (int64_t)n2 * (int64_t)n3;
  if (ntotal64 <= 0 || ntotal64 > INT32_MAX) {
    fprintf(stderr, "Spectral grid size overflow.\n");
    return 1;
  }
  const int ntotal = (int)ntotal64;

  /* Guard zero-source (Brill-Lindquist) cases so TP_Newton never enters
   * bicgstab with tol == 0 when v == 0 already satisfies |F|_inf <= tol. */
  if (par.give_bare_mass) {
    REAL *F_init = dvector(0, ntotal - 1);
    derivs v_init, u_init;
    allocate_derivs(&v_init, ntotal);
    allocate_derivs(&u_init, ntotal);
    for (int j = 0; j < ntotal; j++) {
      v_init.d0[j] = 0.0;
    }
    F_of_v(par, 1, n1, n2, n3, v_init, F_init, u_init);
    REAL init_inf = 0.0;
    for (int j = 0; j < ntotal; j++) {
      const REAL a = fabs(F_init[j]);
      if (a > init_inf)
        init_inf = a;
    }
    free_dvector(F_init, 0, ntotal - 1);
    free_derivs(&v_init, ntotal);
    free_derivs(&u_init, ntotal);
    if (isfinite(init_inf) && init_inf <= par.Newton_tol) {
      par.Newton_maxit = 0;
    }
    TP_solve(&par);
  } else {
    double *initial_values = NULL;
    if (opts.initial_tp_binary) {
      tp_binary_header previous;
      double *coeffs = NULL;
      if (!strcmp(opts.output_path, opts.initial_tp_binary) ||
          tp_read_binary(opts.initial_tp_binary, &previous, &coeffs) != 0) return 1;
      const double previous_vectors[] = {previous.P0_x, previous.P0_y, previous.P0_z, previous.P1_x, previous.P1_y, previous.P1_z,
                                         previous.S0_x, previous.S0_y, previous.S0_z, previous.S1_x, previous.S1_y, previous.S1_z};
      const double *vectors[] = {opts.P0, opts.P1, opts.S0, opts.S1};
      bool same = previous.zPunc == opts.zPunc && previous.residual_inf <= previous.newton_tol &&
                  previous.bare_mass_0 > 0. && previous.bare_mass_1 > 0. &&
                  fabs(previous.mp_adm - opts.target0) <= opts.adm_tol &&
                  fabs(previous.mm_adm - opts.target1) <= opts.adm_tol;
      for (int j = 0; j < 12; j++) same = same && previous_vectors[j] == vectors[j / 3][j % 3];
      if (same) initial_values = tp_refined_collocation(&previous, coeffs, n1, n2, n3);
      free(coeffs);
      if (!initial_values) {
        fprintf(stderr, "TP continuation requires matching physics, converged targets and nondecreasing resolution.\n");
        return 1;
      }
      par.mp = par.par_m_plus = previous.bare_mass_0;
      par.mm = par.par_m_minus = previous.bare_mass_1;
    }
    int failed = tp_solve_target_masses(&par, opts.adm_maxit, opts.adm_anderson, opts.adm_secant, initial_values);
    free(initial_values);
    if (failed) {
      free_derivs(&par.v, ntotal);
      free_derivs(&par.cf_v, ntotal);
      return 1;
    }
  }

  /* Measure final spectral residual directly after TP_solve. */
  REAL *F_final = dvector(0, ntotal - 1);
  derivs u_final;
  allocate_derivs(&u_final, ntotal);
  F_of_v(par, 1, n1, n2, n3, par.v, F_final, u_final);
  REAL residual_inf = 0.0;
  for (int j = 0; j < ntotal; j++) {
    const REAL a = fabs(F_final[j]);
    if (!isfinite(a)) {
      residual_inf = a;
      break;
    }
    if (a > residual_inf)
      residual_inf = a;
  }
  const REAL residual_l2 = norm2(F_final, ntotal) / sqrt((double)ntotal);
  free_dvector(F_final, 0, ntotal - 1);
  free_derivs(&u_final, ntotal);

  if (!isfinite(residual_inf) || !isfinite(residual_l2) || residual_inf > par.Newton_tol) {
    fprintf(stderr, "TwoPunctures failed to reach Newton tolerance: |F|_inf=%.17e > tol=%.17e (|F|_l2=%.17e)\n", (double)residual_inf, (double)par.Newton_tol, (double)residual_l2);
    free_derivs(&par.v, ntotal);
    free_derivs(&par.cf_v, ntotal);
    return 1;
  }

  tp_binary_header header;
  memset(&header, 0, sizeof(header));
  header.version = TP_BINARY_VERSION;
  header.npoints_A = n1;
  header.npoints_B = n2;
  header.npoints_phi = n3;
  header.total_coeffs = ntotal;
  header.bare_mass_0 = par.mp;
  header.bare_mass_1 = par.mm;
  header.zPunc = opts.zPunc;
  header.P0_x = opts.P0[0];
  header.P0_y = opts.P0[1];
  header.P0_z = opts.P0[2];
  header.P1_x = opts.P1[0];
  header.P1_y = opts.P1[1];
  header.P1_z = opts.P1[2];
  header.S0_x = opts.S0[0];
  header.S0_y = opts.S0[1];
  header.S0_z = opts.S0[2];
  header.S1_x = opts.S1[0];
  header.S1_y = opts.S1[1];
  header.S1_z = opts.S1[2];
  header.newton_tol = par.Newton_tol;
  header.residual_inf = residual_inf;
  header.residual_l2 = residual_l2;
  header.mp_adm = par.mp_adm;
  header.mm_adm = par.mm_adm;
  header.adm_mass = par.E;

  const int write_status = tp_write_binary_atomic(opts.output_path, &header, par.cf_v.d0);
  free_derivs(&par.v, ntotal);
  free_derivs(&par.cf_v, ntotal);
  if (write_status != 0) {
    return 1;
  }

  printf("TwoPunctures converged: grid=%dx%dx%d |F|_inf=%.17e |F|_l2=%.17e M0_ADM=%.17e M1_ADM=%.17e M_ADM=%.17e\n", n1, n2, n3, (double)header.residual_inf, (double)header.residual_l2,
         (double)header.mp_adm, (double)header.mm_adm, (double)header.adm_mass);
  return 0;
}
