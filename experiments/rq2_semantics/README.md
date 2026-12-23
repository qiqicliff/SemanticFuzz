# RQ2 — Distribution of semantic units and combinations

Artifacts behind Tables 4-5 and Figure 5.

```
stats/<library>/combos_stats.json        aggregate |C_full| and |U| statistics
intermediate/<library>/combos.jsonl      per-API full_count / valid_count
intermediate/<library>/extract.jsonl     extracted semantic units (S_d,S_c,S_p,S_f,S_e)
intermediate/<library>/decompose.jsonl   decomposed value spaces
intermediate/<library>/partition.jsonl   partitions of the combination space
intermediate/<library>/seed.jsonl        seed records
intermediate/<library>/apis.json         API list used for the leg
intermediate/<library>/run_meta.json     stage timings and combination sums
figures/make_figs.py                     regenerates Figure 5 from combos.jsonl
```

Combination sums reproduce the paper:

| Library | APIs | \|C_full\| | \|U\| |
|---|---|---|---|
| PyTorch | 1,988 | 13,117 | 7,399 |
| TensorFlow | 4,403 | 113,171 | 53,885 |
| OneFlow | 904 | 3,542 | 2,427 |

The semantic-unit table (mean/median/max of S_p, S_f, S_e and the count of
APIs with a nonempty S_c) is computed from `extract.jsonl` by counting the
`parameters`, `functionality`, `example`, and `constraint` fields per API
record.

Reproduce the upstream stages:

```
python r2.py run --method sf --lib pytorch --tag full   # help -> ... -> combos
```

Result: 8.73 valid combinations per API on average after pruning (17.80
before), 63,711 valid combinations over 7,295 APIs.
