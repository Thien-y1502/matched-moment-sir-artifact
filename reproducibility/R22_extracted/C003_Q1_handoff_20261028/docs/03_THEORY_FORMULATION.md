# C003 definitions, equations, and discrete properties

## Continuous prospective model

On the periodic one-dimensional habitat `Omega=[0,1)`, the type-I variable-order Caputo derivative is

`D_t^{alpha(t)} u(t) = 1/Gamma(1-alpha(t)) integral_0^t (t-s)^(-alpha(t)) u'(s) ds`,

with `0<alpha_min<=alpha(t)<=alpha_max<1`.

The SIR system is

`D_t^{alpha(t)} S = d_S L_S S + A(x) - beta(x) S I - mu S`,

`D_t^{alpha(t)} I = D_I Delta I + beta(x) S I - (mu+gamma+delta)I`,

`D_t^{alpha(t)} R = d_R L_R R + gamma I - mu R`.

In the mixed arm, `L_S=L_R=J*u-u` and infected mobility remains local. In the matched-local arm,

`d L u` is replaced by `D_eq Delta u`, where `D_eq=d m2(J)/2` and `m2(J)` is the discrete kernel second moment. Both arms use identical reaction parameters, initial conditions, mean order, horizon, and numerical budget.

The spatial birth and transmission profiles are normalized localized bumps, so their spatial means equal the declared base rates. The model is a controlled mathematical experiment, not a calibrated disease forecast.

## L1 variable-order discretization

At time `t_n`, define

`a_k^(n)=(k+1)^(1-alpha_n)-k^(1-alpha_n)` and `c_n=Gamma(2-alpha_n) dt^(alpha_n)`.

The L1 approximation is

`D_t^{alpha_n}u^n ~= [sum_{k=0}^{n-1} a_k^(n)(u^{n-k}-u^{n-k-1})]/c_n`.

Linear dispersal and losses are implicit; births, recovery input, and infection production are evaluated from the previous state. The implementation solves three sparse linear systems at every step.

## Positivity argument for the executed scheme

For fixed `alpha_n in (0,1]`, the L1 weights are positive and decreasing. Rearranging the known history term expresses it as a nonnegative weighted combination of prior states. The periodic local and compact nonlocal generators have nonnegative off-diagonal entries and zero column sums. After adding nonnegative diagonal losses, each implicit matrix is an M-matrix. Therefore a nonnegative history and nonnegative explicit source yield a nonnegative next state, subject to floating-point solution error. The executed tolerance requires every state to be at least `-1e-10`.

This is a discrete property of the stated scheme. It is not a proof of global stability or positivity for every variable-order definition.

## Factorial interaction

For observable `Y`,

`Delta_int(Y)=[Y_VO,mixed-Y_CO,mixed]-[Y_VO,local-Y_CO,local]`.

The primary observable is time-integrated spatial mean infected density. Secondary observables are peak mean infection, final mean infection, hotspot distance, and hotspot dwell fraction.

## Limiting and independent checks

- Both mobility generators must have discrete mass defect below numerical tolerance.
- At `alpha=1`, the history formula reduces to the previous-state backward-Euler form.
- A homogeneous integer-order run is compared with SciPy `solve_ivp` at tight tolerance; maximum final-state error must not exceed `5e-4`.
- The interaction sign must agree on the two finest grids and relative change must not exceed `30%`.
