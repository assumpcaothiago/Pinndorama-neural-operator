#define _POSIX_C_SOURCE 200809L

#include "TP_binary_format.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void pack_header_arrays(const tp_binary_header *h, int32_t ints[TP_BINARY_INT_COUNT], double doubles[TP_BINARY_DOUBLE_COUNT]) {
  ints[0] = h->version;
  ints[1] = h->npoints_A;
  ints[2] = h->npoints_B;
  ints[3] = h->npoints_phi;
  ints[4] = h->total_coeffs;

  doubles[0] = h->bare_mass_0;
  doubles[1] = h->bare_mass_1;
  doubles[2] = h->zPunc;
  doubles[3] = h->P0_x;
  doubles[4] = h->P0_y;
  doubles[5] = h->P0_z;
  doubles[6] = h->P1_x;
  doubles[7] = h->P1_y;
  doubles[8] = h->P1_z;
  doubles[9] = h->S0_x;
  doubles[10] = h->S0_y;
  doubles[11] = h->S0_z;
  doubles[12] = h->S1_x;
  doubles[13] = h->S1_y;
  doubles[14] = h->S1_z;
  doubles[15] = h->newton_tol;
  doubles[16] = h->residual_inf;
  doubles[17] = h->residual_l2;
  doubles[18] = h->mp_adm;
  doubles[19] = h->mm_adm;
  doubles[20] = h->adm_mass;
}

static void unpack_header_arrays(const int32_t ints[TP_BINARY_INT_COUNT], const double doubles[TP_BINARY_DOUBLE_COUNT], tp_binary_header *h) {
  h->version = ints[0];
  h->npoints_A = ints[1];
  h->npoints_B = ints[2];
  h->npoints_phi = ints[3];
  h->total_coeffs = ints[4];

  h->bare_mass_0 = doubles[0];
  h->bare_mass_1 = doubles[1];
  h->zPunc = doubles[2];
  h->P0_x = doubles[3];
  h->P0_y = doubles[4];
  h->P0_z = doubles[5];
  h->P1_x = doubles[6];
  h->P1_y = doubles[7];
  h->P1_z = doubles[8];
  h->S0_x = doubles[9];
  h->S0_y = doubles[10];
  h->S0_z = doubles[11];
  h->S1_x = doubles[12];
  h->S1_y = doubles[13];
  h->S1_z = doubles[14];
  h->newton_tol = doubles[15];
  h->residual_inf = doubles[16];
  h->residual_l2 = doubles[17];
  h->mp_adm = doubles[18];
  h->mm_adm = doubles[19];
  h->adm_mass = doubles[20];
}

int tp_validate_header(const tp_binary_header *header) {
  if (header == NULL) {
    fprintf(stderr, "Internal error: NULL header pointer.\n");
    return -1;
  }
  if (header->version != TP_BINARY_VERSION) {
    fprintf(stderr, "Unsupported TPSPEC01 binary version %d (expected %d).\n", (int)header->version, TP_BINARY_VERSION);
    return -1;
  }
  if (header->npoints_A < 4 || header->npoints_B < 4 || header->npoints_phi < 4 || (header->npoints_phi % 2) != 0) {
    fprintf(stderr, "Invalid TwoPunctures spectral grid (%d, %d, %d): need nA>=4, nB>=4, nphi>=4 and even.\n", (int)header->npoints_A, (int)header->npoints_B, (int)header->npoints_phi);
    return -1;
  }
  const int64_t expected_total = (int64_t)header->npoints_A * (int64_t)header->npoints_B * (int64_t)header->npoints_phi;
  if (expected_total <= 0 || expected_total > INT32_MAX || (int64_t)header->total_coeffs != expected_total) {
    fprintf(stderr, "Invalid TwoPunctures coefficient count %d (expected %lld).\n", (int)header->total_coeffs, (long long)expected_total);
    return -1;
  }

  double doubles[TP_BINARY_DOUBLE_COUNT];
  int32_t ints[TP_BINARY_INT_COUNT];
  pack_header_arrays(header, ints, doubles);
  for (int i = 0; i < TP_BINARY_DOUBLE_COUNT; i++) {
    if (!isfinite(doubles[i])) {
      fprintf(stderr, "Non-finite header value at double index %d.\n", i);
      return -1;
    }
  }
  if (header->bare_mass_0 < 0.0 || header->bare_mass_1 < 0.0) {
    fprintf(stderr, "Bare masses must be non-negative (got %.17g, %.17g).\n", header->bare_mass_0, header->bare_mass_1);
    return -1;
  }
  if (!(header->zPunc > 0.0)) {
    fprintf(stderr, "zPunc must be strictly positive (got %.17g).\n", header->zPunc);
    return -1;
  }
  if (!(header->newton_tol > 0.0) || header->residual_inf < 0.0 || header->residual_l2 < 0.0) {
    fprintf(stderr, "Invalid solver tolerance or residual diagnostics in header.\n");
    return -1;
  }
  return 0;
}

int tp_write_binary_atomic(const char *path, const tp_binary_header *header, const double *coeffs) {
  if (path == NULL || coeffs == NULL || tp_validate_header(header) != 0) {
    return -1;
  }
  for (int32_t i = 0; i < header->total_coeffs; i++) {
    if (!isfinite(coeffs[i])) {
      fprintf(stderr, "Refusing to write non-finite spectral coefficient at index %d.\n", (int)i);
      return -1;
    }
  }

  const size_t tmp_len = strlen(path) + 64;
  char *tmp_path = (char *)malloc(tmp_len);
  if (tmp_path == NULL) {
    perror("malloc");
    return -1;
  }
  snprintf(tmp_path, tmp_len, "%s.tmp.%ld", path, (long)getpid());

  FILE *fp = fopen(tmp_path, "wb");
  if (fp == NULL) {
    fprintf(stderr, "Could not open temporary binary '%s': %s\n", tmp_path, strerror(errno));
    free(tmp_path);
    return -1;
  }

  int32_t ints[TP_BINARY_INT_COUNT];
  double doubles[TP_BINARY_DOUBLE_COUNT];
  pack_header_arrays(header, ints, doubles);

  const size_t ncoeffs = (size_t)header->total_coeffs;
  int ok = 1;
  if (fwrite(TP_BINARY_MAGIC, 1, TP_BINARY_MAGIC_LEN, fp) != TP_BINARY_MAGIC_LEN)
    ok = 0;
  if (ok && fwrite(ints, sizeof(int32_t), TP_BINARY_INT_COUNT, fp) != TP_BINARY_INT_COUNT)
    ok = 0;
  if (ok && fwrite(doubles, sizeof(double), TP_BINARY_DOUBLE_COUNT, fp) != TP_BINARY_DOUBLE_COUNT)
    ok = 0;
  if (ok && fwrite(coeffs, sizeof(double), ncoeffs, fp) != ncoeffs)
    ok = 0;
  if (ok && fflush(fp) != 0)
    ok = 0;
  if (ok && fsync(fileno(fp)) != 0)
    ok = 0;
  if (fclose(fp) != 0)
    ok = 0;

  if (!ok) {
    fprintf(stderr, "Failed writing TwoPunctures binary '%s': %s\n", tmp_path, strerror(errno));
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

int tp_read_binary(const char *path, tp_binary_header *header, double **coeffs_out) {
  if (path == NULL || header == NULL || coeffs_out == NULL) {
    return -1;
  }
  *coeffs_out = NULL;

  FILE *fp = fopen(path, "rb");
  if (fp == NULL) {
    fprintf(stderr, "Could not open TwoPunctures binary '%s': %s\n", path, strerror(errno));
    return -1;
  }

  char magic[TP_BINARY_MAGIC_LEN];
  int32_t ints[TP_BINARY_INT_COUNT];
  double doubles[TP_BINARY_DOUBLE_COUNT];

  if (fread(magic, 1, TP_BINARY_MAGIC_LEN, fp) != TP_BINARY_MAGIC_LEN || memcmp(magic, TP_BINARY_MAGIC, TP_BINARY_MAGIC_LEN) != 0) {
    fprintf(stderr, "'%s' does not begin with TPSPEC01 magic.\n", path);
    fclose(fp);
    return -1;
  }
  if (fread(ints, sizeof(int32_t), TP_BINARY_INT_COUNT, fp) != TP_BINARY_INT_COUNT || fread(doubles, sizeof(double), TP_BINARY_DOUBLE_COUNT, fp) != TP_BINARY_DOUBLE_COUNT) {
    fprintf(stderr, "'%s' has a truncated TPSPEC01 header.\n", path);
    fclose(fp);
    return -1;
  }

  unpack_header_arrays(ints, doubles, header);
  if (tp_validate_header(header) != 0) {
    fclose(fp);
    return -1;
  }

  const size_t ncoeffs = (size_t)header->total_coeffs;
  double *coeffs = (double *)malloc(ncoeffs * sizeof(double));
  if (coeffs == NULL) {
    perror("malloc");
    fclose(fp);
    return -1;
  }
  if (fread(coeffs, sizeof(double), ncoeffs, fp) != ncoeffs) {
    fprintf(stderr, "'%s' has a truncated coefficient payload.\n", path);
    free(coeffs);
    fclose(fp);
    return -1;
  }
  if (fgetc(fp) != EOF) {
    fprintf(stderr, "'%s' contains unexpected trailing bytes after spectral coefficients.\n", path);
    free(coeffs);
    fclose(fp);
    return -1;
  }
  fclose(fp);

  for (size_t i = 0; i < ncoeffs; i++) {
    if (!isfinite(coeffs[i])) {
      fprintf(stderr, "'%s' contains a non-finite spectral coefficient at index %zu.\n", path, i);
      free(coeffs);
      return -1;
    }
  }

  *coeffs_out = coeffs;
  return 0;
}
