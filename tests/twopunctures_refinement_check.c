#include "TP_binary_format.h"

#include <math.h>
#include <stdlib.h>

/* Include the source Nyquist cosine, a sine with an index that moves on
 * refinement, and both Chebyshev directions with nonzero odd modes. */
int main(void) {
  const tp_binary_header source = {.npoints_A=4, .npoints_B=6, .npoints_phi=6};
  double c[6*6*4] = {0};
  c[0] = 8.;
  c[(3*6+1)*4+2] = 2.;
  c[(5*6+0)*4+1] = 2.;
  const int na=7, nb=9, np=10;
  double *v = tp_refined_collocation(&source, c, na, nb, np);
  if (!v) return 1;
  const double pi = acos(-1.);
  for (int k=0; k<np; k++)
    for (int j=0; j<nb; j++)
      for (int i=0; i<na; i++) {
        const double a = -cos(pi*(i+.5)/na), b = -cos(pi*(j+.5)/nb), p = 2.*pi*k/np;
        const double expected = 1.+(2.*a*a-1.)*b*cos(3.*p)+a*sin(2.*p);
        if (fabs(v[(k*nb+j)*na+i]-expected) > 5.e-14) return 1;
      }
  free(v);
  return 0;
}
