# C003 two-pass adversarial review

## Pass 1: novelty and mechanism

1. **“This is merely fractional plus nonlocal module composition.”** The
   factorial contrast subtracts both main effects and matches the local control
   by the kernel second moment; a simple combined-vs-baseline comparison is not
   used.
2. **“The interaction is too small.”** It is small (`about -0.77%`) but crosses
   the predeclared burden threshold and is grid-stable. The manuscript must
   report magnitude, not call it a large or universal effect.
3. **“Hotspot evidence is cherry-picked.”** Hotspot dwell is reported and fails
   its own threshold; it is negative evidence, not omitted.
4. **“The scheme is not an epidemic forecast.”** Correct. The model is a
   controlled mathematical experiment with normalized synthetic profiles.

## Pass 2: implementation and claim discipline

- Source hash, configuration hash, downloaded result ZIP, manifest, and every
  internal file hash were checked.
- Unit tests passed `5/5`; mass conservation, positivity, integer-order limit,
  and independent solver checks passed.
- The result is limited to one periodic 1D geometry, one kernel family, one
  parameter contract, and the stated variable-order definition.
- A reviewer should request additional kernel widths and temporal profiles
  before any broad generalization. Failure there would demote the claim to a
  single-model numerical observation.
