#ifndef TP_BINARY_FORMAT_H
#define TP_BINARY_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#define TP_BINARY_MAGIC "TPSPEC01"
#define TP_BINARY_MAGIC_LEN 8
#define TP_BINARY_VERSION 1
#define TP_BINARY_INT_COUNT 5
#define TP_BINARY_DOUBLE_COUNT 21
#define TP_BINARY_HEADER_BYTES (TP_BINARY_MAGIC_LEN + TP_BINARY_INT_COUNT * 4 + TP_BINARY_DOUBLE_COUNT * 8)

typedef struct {
  int32_t version;
  int32_t npoints_A;
  int32_t npoints_B;
  int32_t npoints_phi;
  int32_t total_coeffs;

  /* 15 Bowen-York parameters in Pinndorama canonical PHYSICS_KEYS order */
  double bare_mass_0;
  double bare_mass_1;
  double zPunc;
  double P0_x;
  double P0_y;
  double P0_z;
  double P1_x;
  double P1_y;
  double P1_z;
  double S0_x;
  double S0_y;
  double S0_z;
  double S1_x;
  double S1_y;
  double S1_z;

  /* 6 solver tolerance and diagnostic fields */
  double newton_tol;
  double residual_inf;
  double residual_l2;
  double mp_adm;
  double mm_adm;
  double adm_mass;
} tp_binary_header;

int tp_validate_header(const tp_binary_header *header);
int tp_write_binary_atomic(const char *path, const tp_binary_header *header, const double *coeffs);
int tp_read_binary(const char *path, tp_binary_header *header, double **coeffs_out);
double *tp_refined_collocation(const tp_binary_header *source, const double *coeffs,
                               int npoints_A, int npoints_B, int npoints_phi);

#endif /* TP_BINARY_FORMAT_H */
