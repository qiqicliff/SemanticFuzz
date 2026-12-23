# RQ1 — Comparison with prior work

Artifacts behind Table 3 (Python code coverage) and Figure 6 (coverage over
time).

```
results/<library>/<method>.result.json          per-leg run summary
results/<library>/<method>.coverage_series.csv  coverage trajectory
results/freefuzz/*.json                         archived legacy result files
summary_comparison.md                           batch report (self-tests included)
figures/make_figs.py                            final per-method totals (Table 3)
figures/make_fig_rq1_curve.py                   regenerates Figure 6
figures/fig_rq1_curve.pdf                       submitted figure
```

Methods: `sf` (SemanticFuzz), `freefuzz`, `titanfuzz`, `dfuzz`, `mirrorfuzz`.
Libraries: PyTorch 2.4.0 (1,988 APIs, 12.5 h budget, 274,742 statements) and
TensorFlow 2.17.0 (4,403 APIs, 15 h budget, 284,790 statements). Coverage is
measured on replay with coverage.py over the same API list for every method,
random seed 42, LLM temperature 0.

Reproduce one leg with the pipeline in `code/semanticfuzz`:

```
python r2.py run --method mirrorfuzz --lib pytorch --tag full
```

The final table values are the constants in `figures/make_figs.py`
(FreeFuzz 38,119/57,329; TitanFuzz 39,207/92,670; DFuzz 47,517/102,468;
MirrorFuzz 81,154/115,890; SemanticFuzz 93,252/123,072 for PyTorch/TensorFlow
covered lines). The per-leg JSON files are the archived run snapshots of the
same experiments.
