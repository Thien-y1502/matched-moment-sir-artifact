# Executive summary

## Scientific question

Does temporal variable-order memory interact with the finite-scale spectral
shape of a nonlocal infection/mobility kernel even when the kernels have the
same discrete second moment?

## Obstruction → object → mechanism → prediction

Moment matching removes the leading diffusion-scale confounder, but it does not
make two nonlocal operators spectrally identical. The technical object is the
factorial interaction of order factor and kernel family, supplemented by the
Fourier mode-6 burden and operator symbol. The mechanism is that memory weights
history while the residual kernel spectrum redistributes spatial modes. The
prediction is a nonzero, sign-stable interaction under matched second moment
and grid refinement.

## Frozen result

The official CPU run used Gaussian/Laplace kernels, constant/variable order,
and nx=64,96,128. The finest-grid relative burden interaction is 0.0025536;
the mode-6 interaction is 2.0705×10⁻⁵; grid change is 0.00153; and moment
defect is below 9×10⁻¹⁹. All diagnostics and raw time series are included.

## Release status

The package supports a bounded candidate manuscript. It does not establish
universal kernel-shape effects, real-world epidemic prediction, or guaranteed
Q1 placement. The prior smoke failure with a short horizon/weak parameter
contract is preserved as development negative evidence, not silently erased.
