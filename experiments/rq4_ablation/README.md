# RQ4 — Contribution of key components

Artifacts behind Table 7 (component ablation) and the direct-LLM comparison.

```
results/sf/<library>/result.json                 full SemanticFuzz baseline
results/sf-direct/<library>/result.json          SF w/o recomposition
results/sf-no_boundary/<library>/result.json     SF w/o boundary mutation
results/sf-direct/<library>/coverage_series.csv  coverage trajectory
results/sf-no_boundary/<library>/coverage_series.csv
results/sf/tensorflow/rerun_coverage_series.jsonl  TF baseline trajectory
llm_ablation/{pytorch.glm,oneflow.glm,tensorflow}/ result.json + llm_abl_model.json
code/run_sf_ablation_full.py                     orchestrator (resumable)
code/collect_ablation.py, code/collect_rq4.py    collectors
code/*.log                                       archived run logs
```

Coverage reported in Table 7 (covered lines / percentage):

| Variant | PyTorch | TensorFlow | OneFlow |
|---|---|---|---|
| SF | 85,423 (31.09%) | 123,072 (43.22%) | 10,864 (53.05%) |
| SF w/o Recomposition | 82,723 (30.11%) | 111,926 (39.31%) | 10,665 (52.08%) |
| SF w/o Boundary Mutation | 76,837 (27.97%) | 99,779 (35.04%) | 8,863 (43.28%) |

All arms share the API list and the upstream semantic artifacts
(help/extract/decompose/combos/partition/seeds) with the baseline; the only
difference is the ablated component. `run_sf_ablation_full.py` implements
`sf-direct` as `mode=no_recombine` and `sf-no_boundary` as `mode=no_boundary`,
and resumes from `state.json`.

Reproduce:

```
python scripts/run_sf_ablation_full.py --dry-run
python scripts/run_sf_ablation_full.py            # resumes / runs all legs
python scripts/collect_rq4.py                     # summary table
```

Direct-LLM comparison: the `llm_ablation` legs generate one program per API
with a single LLM call (no decomposition, recomposition, or mutation), using
the same API list and execution/coverage harness. `llm_abl_model.json` pins
the backend and token limits; `result.json` records coverage and token use
(PyTorch 12.96%/2.84M tokens, TensorFlow 34.16%/6.47M, OneFlow 36.93%/1.11M
with GLM-5.3-flash).
