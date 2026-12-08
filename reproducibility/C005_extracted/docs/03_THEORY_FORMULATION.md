# Theory formulation

Let \(K_G\) and \(K_L\) be periodic discrete convolution kernels with weights
normalized to one and matched second moment

\[
 m_2(K)=\sum_j w_j(j\Delta x)^2,
 \qquad m_2(K_G)=m_2(K_L).
\]

The nonlocal operator is \(\mathcal L_K u=K*u-u\). For Fourier mode \(q\),
its symbol is

\[
 \widehat{\mathcal L_K}(q)=\sum_jw_j\cos(2\pi qj/N)-1.
\]

The epidemic solver uses the same reaction terms and initial state for constant
and variable order \(\alpha(t)\), while only the kernel family changes. The
primary factorial estimand at grid \(N\) is

\[
 I_B(N)=B_{v,G}-B_{c,G}-B_{v,L}+B_{c,L},
\]

where \(B\) is integrated mean infection. The secondary mode-6 estimand uses
the same contrast on the time-integrated Fourier amplitude.

The operational rule requires matched-moment defect ≤\(10^{-10}\), stable sign,
relative grid change ≤0.30, and either relative burden interaction ≥0.002 or
absolute mode-6 interaction ≥5×10⁻⁶. These thresholds are screening rules,
not theoretical significance levels.
