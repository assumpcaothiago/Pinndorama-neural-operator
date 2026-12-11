#include "BHaH_defines.h"
#include "TP_binary_format.h"
#include "TP_utilities.h"

/* Evaluate the old v(A,B,phi) interpolant at the new cell centers using
 * the same inverse spectral transforms as the original TP representation. */
double *tp_refined_collocation(const tp_binary_header *src, const double *coeffs,
                               int na, int nb, int np) {
  const int old_a = src->npoints_A, old_b = src->npoints_B, old_p = src->npoints_phi;
  if (na < old_a || nb < old_b || np < old_p) return NULL;
  double *values = calloc((size_t)na * nb * np, sizeof(double));
  if (!values) return NULL;
  int line_len = na > nb ? na : nb;
  if (line_len < np) line_len = np;
  double *line = dvector(0, line_len - 1);
  for (int k = 0; k < old_p; k++) {
    /* TP packs cos(0..N/2), then sin(1..N/2-1). A former Nyquist cosine
     * has half weight when it becomes an ordinary cosine on the new grid. */
    int dest_k = k <= old_p/2 ? k : k - old_p/2 + np/2;
    double scale = np != old_p && k == old_p/2 ? .5 : 1.;
    for (int j = 0; j < old_b; j++)
      for (int i = 0; i < old_a; i++)
        values[(dest_k*nb+j)*na+i] = scale * coeffs[(k*old_b+j)*old_a+i];
  }
  for (int j = 0; j < nb; j++)
    for (int i = 0; i < na; i++) {
      for (int k = 0; k < np; k++) line[k] = values[(k*nb+j)*na+i];
      fourft(line, np, 1);
      for (int k = 0; k < np; k++) values[(k*nb+j)*na+i] = line[k];
    }
  for (int k = 0; k < np; k++) {
    for (int i = 0; i < na; i++) {
      for (int j = 0; j < nb; j++) line[j] = values[(k*nb+j)*na+i];
      chebft_Zeros(line, nb, 1);
      for (int j = 0; j < nb; j++) values[(k*nb+j)*na+i] = line[j];
    }
    for (int j = 0; j < nb; j++) chebft_Zeros(values+(k*nb+j)*na, na, 1);
  }
  free_dvector(line, 0, line_len - 1);
  return values;
}
