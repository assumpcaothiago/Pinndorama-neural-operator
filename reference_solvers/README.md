# Reference solvers

This directory contains standalone reference applications used to validate
Pinndorama checkpoint predictions. They are not part of the installable Python
package and build independently from their own source trees.

The active reference implementations are:

- [`nrpyelliptic/`](nrpyelliptic/) — canonical finite-difference `NRPyElliptic`
  axisymmetric and three-dimensional workflows plus the fixed 9-point reader;
- [`twopunctures/`](twopunctures/) — standalone Ansorg--Brügmann--Tichy
  single-domain spectral solver (`tp_solver`) and spectral interpolator
  (`tp_reader`) generated verbatim from `vendor/nrpy/`.
