"""
SF/evaluate/unit — systematic evaluation of API semantic-unit combination counts.

Pipeline (each stage resumable, intermediate results recorded in output/):
    step1  help-msg collection
    step2  5-category semantic extraction (LLM)
    step3  value-space decomposition + compatibility-constraint annotation (LLM)
    step4  full Cartesian recombination -> C_full
    step5  syntax-error pruning (deterministic Phi) -> U
    analyze/report -> distribution + final report
"""
