# MAGI-2 experiments - how this folder works
- `assumptions/`   inputs we adopt to be able to model or plan. Each says how risky it is and how it will be confirmed.
- `suppositions/`  hypotheses we believe might be true and intend to test. Each names the experiment that decides it.
- `conclusions/`   statements we are prepared to rely on. Each carries its basis.
- `planned/`       experiment list (nothing run yet).
Entry format: front matter with id, title, kind, basis, status, date, depends_on; then the evidence.
`basis` values:
  established-fact  read in source/data we hold (state file+line or revision), or an upstream spec; not run by us unless stated
  reasoning         derived from facts + listed assumptions; breaks if a dependency changes
  experiment        measured by us on this hardware; must cite raw data under results/
Rules: a suppositon becomes a conclusion only through an experiment or a code/data read, never by repetition. If a dependency (A00x) is refuted, mark dependants `revisit`.
Related: ../SOURCES.md (registry), ../RESEARCH.md (narrative log), ../PLAN.md.
