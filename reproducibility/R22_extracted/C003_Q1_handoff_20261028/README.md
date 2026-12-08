# C003 Q1 handoff package

This package is an evidence-traceable handoff for writing the C003 manuscript.
It contains the prospective model, derivation and discrete checks, closest-work
boundary, exact executable runner, tests, frozen experiment contract, official
Colab execution log, raw and processed results, editable vector figures,
negative evidence, and reproduction instructions.

## Result in one sentence

The matched 2x2 memory--mobility factorial contrast is `-0.007668` at
`nx=128` (about `-0.77%` relative burden), has stable sign over `nx=64,96,128`,
and passes positivity, mass-conservation, and independent integer-order checks;
hotspot-dwell interaction remains below its threshold and is reported as
negative evidence.

## Status

- Implementation/result: `PASS` for the frozen bounded experiment.
- Novelty: `CANDIDATE`, not proven and not submission-ready.
- Scope: controlled periodic 1D mathematical SIR experiment; not a calibrated
  real-world epidemic forecast or a correction of either published foundation.

Start with `docs/00_EXECUTIVE_SUMMARY.md`, `docs/05_RESULTS_AND_CLAIMS.md`, and
`docs/06_ADVERSARIAL_REVIEW.md`. Do not strengthen the permitted claims beyond
the claim ledger.
