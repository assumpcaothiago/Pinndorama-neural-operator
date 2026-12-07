#define _POSIX_C_SOURCE 200809L

#include "BHaH_defines.h"
#include "TP_binary_format.h"
#include "TP_utilities.h"
#include "TwoPunctures.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  const char *binary_path;
  const char *coords_path;
  const char *output_path;
} reader_cli_options;

static void print_usage(FILE *stream, const char *program) {
  fprintf(stream,
          "Usage: %s --binary FILE --coords FILE --output FILE\n"
          "\n"
          "Spectrally evaluate a TwoPunctures TPSPEC01 coefficient binary at\n"
          "Pinndorama Cartesian coordinates (z-axis puncture separation).\n"
          "The coordinate file contains whitespace-separated x y z triples\n"
          "(optional '#' comment lines are ignored).\n"
          "The output is a text table with columns: x y z uu.\n",
          program);
}

static int parse_cli(const int argc, const char *argv[], reader_cli_options *options) {
  memset(options, 0, sizeof(*options));
  if (argc == 2 && (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0)) {
    print_usage(stdout, argv[0]);
    return 1;
  }

  for (int i = 1; i < argc; i++) {
    const char **destination = NULL;
    if (strcmp(argv[i], "--binary") == 0)
      destination = &options->binary_path;
    else if (strcmp(argv[i], "--coords") == 0)
      destination = &options->coords_path;
    else if (strcmp(argv[i], "--output") == 0)
      destination = &options->output_path;
    else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
      print_usage(stdout, argv[0]);
      return 1;
    } else {
      fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      return -1;
    }

    if (*destination != NULL) {
      fprintf(stderr, "Argument specified more than once: %s\n", argv[i]);
      return -1;
    }
    if (++i >= argc) {
      fprintf(stderr, "Missing value after %s\n", argv[i - 1]);
      return -1;
    }
    *destination = argv[i];
  }

  if (options->binary_path == NULL || options->coords_path == NULL || options->output_path == NULL) {
    fprintf(stderr, "--binary, --coords, and --output are all required.\n");
    return -1;
  }
  return 0;
}

static int read_coords_file(const char *path, double **x_out, double **y_out, double **z_out, size_t *count_out) {
  *x_out = NULL;
  *y_out = NULL;
  *z_out = NULL;
  *count_out = 0;

  FILE *fp = fopen(path, "r");
  if (fp == NULL) {
    fprintf(stderr, "Could not open coordinate file '%s': %s\n", path, strerror(errno));
    return -1;
  }

  size_t cap = 1024;
  size_t n_pts = 0;
  double *x_arr = (double *)malloc(cap * sizeof(double));
  double *y_arr = (double *)malloc(cap * sizeof(double));
  double *z_arr = (double *)malloc(cap * sizeof(double));
  if (!x_arr || !y_arr || !z_arr) {
    perror("malloc");
    fclose(fp);
    free(x_arr);
    free(y_arr);
    free(z_arr);
    return -1;
  }

  char line[4096];
  size_t line_no = 0;
  while (fgets(line, (int)sizeof(line), fp) != NULL) {
    line_no++;
    char *p = line;
    while (*p != '\0' && isspace((unsigned char)*p))
      p++;
    if (*p == '\0' || *p == '#')
      continue;

    double xv = 0.0, yv = 0.0, zv = 0.0;
    char extra[2];
    const int got = sscanf(p, "%lf %lf %lf %1s", &xv, &yv, &zv, extra);
    if (got != 3 || !isfinite(xv) || !isfinite(yv) || !isfinite(zv)) {
      fprintf(stderr, "Malformed coordinate line %zu in '%s'\n", line_no, path);
      fclose(fp);
      free(x_arr);
      free(y_arr);
      free(z_arr);
      return -1;
    }

    if (n_pts == cap) {
      if (cap > SIZE_MAX / (2 * sizeof(double))) {
        fprintf(stderr, "Coordinate file is too large.\n");
        fclose(fp);
        free(x_arr);
        free(y_arr);
        free(z_arr);
        return -1;
      }
      cap *= 2;
      double *new_x = (double *)realloc(x_arr, cap * sizeof(double));
      double *new_y = (double *)realloc(y_arr, cap * sizeof(double));
      double *new_z = (double *)realloc(z_arr, cap * sizeof(double));
      if (!new_x || !new_y || !new_z) {
        perror("realloc");
        fclose(fp);
        free(new_x ? new_x : x_arr);
        free(new_y ? new_y : y_arr);
        free(new_z ? new_z : z_arr);
        return -1;
      }
      x_arr = new_x;
      y_arr = new_y;
      z_arr = new_z;
    }

    x_arr[n_pts] = xv;
    y_arr[n_pts] = yv;
    z_arr[n_pts] = zv;
    n_pts++;
  }

  if (ferror(fp)) {
    fprintf(stderr, "I/O error while reading '%s': %s\n", path, strerror(errno));
    fclose(fp);
    free(x_arr);
    free(y_arr);
    free(z_arr);
    return -1;
  }
  fclose(fp);

  if (n_pts == 0) {
    fprintf(stderr, "Coordinate file '%s' contains no coordinate rows.\n", path);
    free(x_arr);
    free(y_arr);
    free(z_arr);
    return -1;
  }

  *x_out = x_arr;
  *y_out = y_arr;
  *z_out = z_arr;
  *count_out = n_pts;
  return 0;
}

static int write_table_atomic(const char *path, const double *x_arr, const double *y_arr, const double *z_arr, const double *uu_arr, const size_t n_pts) {
  const size_t tmp_len = strlen(path) + 64;
  char *tmp_path = (char *)malloc(tmp_len);
  if (tmp_path == NULL) {
    perror("malloc");
    return -1;
  }
  snprintf(tmp_path, tmp_len, "%s.tmp.%ld", path, (long)getpid());

  FILE *fp = fopen(tmp_path, "w");
  if (fp == NULL) {
    fprintf(stderr, "Could not open temporary output '%s': %s\n", tmp_path, strerror(errno));
    free(tmp_path);
    return -1;
  }

  int ok = (fprintf(fp, "# x y z uu\n") > 0);
  for (size_t i = 0; ok && i < n_pts; i++) {
    if (fprintf(fp, "%.17e %.17e %.17e %.17e\n", x_arr[i], y_arr[i], z_arr[i], uu_arr[i]) < 0) {
      ok = 0;
    }
  }
  if (ok && fflush(fp) != 0)
    ok = 0;
  if (ok && fsync(fileno(fp)) != 0)
    ok = 0;
  if (fclose(fp) != 0)
    ok = 0;

  if (!ok) {
    fprintf(stderr, "Failed writing output table '%s': %s\n", tmp_path, strerror(errno));
    unlink(tmp_path);
    free(tmp_path);
    return -1;
  }
  if (rename(tmp_path, path) != 0) {
    fprintf(stderr, "Failed renaming '%s' to '%s': %s\n", tmp_path, path, strerror(errno));
    unlink(tmp_path);
    free(tmp_path);
    return -1;
  }
  free(tmp_path);
  return 0;
}

int main(const int argc, const char *argv[]) {
  reader_cli_options options;
  const int parse_status = parse_cli(argc, argv, &options);
  if (parse_status > 0)
    return 0;
  if (parse_status < 0) {
    print_usage(stderr, argv[0]);
    return 1;
  }

  tp_binary_header header;
  double *coeffs = NULL;
  if (tp_read_binary(options.binary_path, &header, &coeffs) != 0) {
    return 1;
  }

  double *x_arr = NULL, *y_arr = NULL, *z_arr = NULL;
  size_t n_pts = 0;
  if (read_coords_file(options.coords_path, &x_arr, &y_arr, &z_arr, &n_pts) != 0) {
    free(coeffs);
    return 1;
  }

  double *uu_arr = (double *)malloc(n_pts * sizeof(double));
  if (uu_arr == NULL) {
    perror("malloc");
    free(coeffs);
    free(x_arr);
    free(y_arr);
    free(z_arr);
    return 1;
  }

  ID_persist_struct par;
  memset(&par, 0, sizeof(par));
  par.par_b = header.zPunc;
  par.npoints_A = header.npoints_A;
  par.npoints_B = header.npoints_B;
  par.npoints_phi = header.npoints_phi;
  par.cf_v.d0 = coeffs;

  const int n1 = header.npoints_A;
  const int n2 = header.npoints_B;
  const int n3 = header.npoints_phi;
  int non_finite = 0;

#pragma omp parallel for schedule(static) reduction(| : non_finite)
  for (size_t i = 0; i < n_pts; i++) {
    /* Right-handed cyclic SO(3) rotation: (X_TP, Y_TP, Z_TP) = (z, x, y). */
    const double val = PunctIntPolAtArbitPositionFast(par, 0, 1, n1, n2, n3, par.cf_v, z_arr[i], x_arr[i], y_arr[i]);
    uu_arr[i] = val;
    if (!isfinite(val)) {
      non_finite = 1;
    }
  }

  if (non_finite) {
    fprintf(stderr, "Spectral interpolation produced a non-finite uu value.\n");
    free(uu_arr);
    free(coeffs);
    free(x_arr);
    free(y_arr);
    free(z_arr);
    return 1;
  }

  const int write_status = write_table_atomic(options.output_path, x_arr, y_arr, z_arr, uu_arr, n_pts);
  free(uu_arr);
  free(coeffs);
  free(x_arr);
  free(y_arr);
  free(z_arr);
  return write_status == 0 ? 0 : 1;
}
