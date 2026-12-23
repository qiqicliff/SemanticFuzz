# RQ3 — Bug discovery

Artifacts behind Table 6 and Figure 7.

```
bug_audit_77_new.csv   per-bug audit (77 bugs)
bug_audit_75_new.csv   earlier audit snapshot (75 rows)
bug.pdf                defect-type distribution figure
```

`bug_audit_77_new.csv` columns:

| column | meaning |
|---|---|
| issue / repo / issue_url | upstream issue identifier and link |
| library / version_reported / api | target library, tested version, API |
| new_category | Confirmed / Fixed / Rejected / Pending |
| confirmation_basis | developer acknowledgement, merged patch, or behavioural verification |
| input_validity | documented-valid / documented-invalid / n.a. |
| defect_type | Crash, Segfault, Aborted, Inconsistent Results, ... |
| fix_kind | merged patch vs. newer-version/upstream fix |
| sf_unique_finding / previously_reported | relation to prior work |
| trigger_condition | minimal condition that exposes the defect |
| maintainer_response / closing_reason / linked_patch | triage evidence |
| repro_* / repro_evidence | reproduction on reported and latest versions |
| audit_date | date of the audit |

Totals: 77 bugs (PyTorch 49, TensorFlow 26, OneFlow 2); 20 previously reported,
57 new; 39 developer-validated (8 Confirmed, 31 Fixed), 16 Rejected, 22
Pending. Each row carries exactly one status, following the paper's priority
rules. The 31 Fixed bugs split into 15 merged patches and 16 newer-version or
upstream fixes (`fix_kind`).

Bug discovery uses the same pipeline as RQ1; candidate crashes come from the
`crash`/`timeout`/`exception` records in each leg's `fuzz_results` and are
deduplicated by API name, error location, and key parameters before the audit.
