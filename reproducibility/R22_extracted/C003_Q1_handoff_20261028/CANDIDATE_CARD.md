candidate_id: C003
working_title: Memory-mobility interaction in a variable-order local-nonlocal SIR reaction-diffusion model
source_article_ids: 10.1016/j.padiff.2026.101373; 10.1016/j.idm.2024.12.003
required_citations: Both supplied foundations plus verified closest structure-preserving and mixed-dispersal works
source_workstream_ids: P003_epidemic_lineage; reusable temporal solver evidence from historical C001
inherited_model_or_code: SIR formulation, variable-order temporal weights, mixed-dispersal model definitions and solver diagnostics
prospective_repairs: Explicit variable-order definition; conservative kernel; positivity-preserving spatial-temporal scheme
new_technical_delta: Matched-budget non-additive memory-mobility hotspot interaction
non_contribution_boundary: No novelty from fractional plus nonlocal module composition, disease relabeling, ANN, or parameter sweep
closest_work_boundary: Variable-order local diffusion, mixed local-nonlocal SIR, positivity-preserving nonlocal epidemic solvers and fractional NSFD-AI are prior art
decisive_falsifier: Interaction collapses under matched controls or is grid-dependent/nonpositive
theory_burden: Discrete positivity/conservation and limiting-case consistency; no large global-stability program initially
experiment_burden: Small one-dimensional smoke then moderate grid study; no GPU required
novelty_state: CANDIDATE
implementation_state: CONDITIONAL_PASS (bounded smoke tests only)
user_decision: User requested development of the epidemic model track on 2026-10-28
