import json

base = "/path/to/work/2026/SF/r2/work/full/"
A = json.load(open(base + "sf2/tensorflow/cov_fresh/coverage_partial1.json"))
B = json.load(open(base + "sf2/tensorflow/cov_fresh/coverage.json"))
C = json.load(open(base + "sf/tensorflow/coverage/coverage.json"))


def cov(d):
    return {f: set(v.get("executed_lines", v.get("covered_lines", []))) for f, v in d["files"].items()}


ca, cb, cc = cov(A), cov(B), cov(C)
fa = set(ca) | set(cb)
fu = fa | set(cc)


def g(d, f):
    return d.get(f, set())


fresh_lines = sum(len(g(ca, f) | g(cb, f)) for f in fa)
union_lines = sum(len(g(ca, f) | g(cb, f) | g(cc, f)) for f in fu)
overlap = sum(len(g(ca, f) & g(cb, f)) for f in fa)

print("A(段1):", sum(len(s) for s in ca.values()), "files", len(ca))
print("B(段2):", sum(len(s) for s in cb.values()), "files", len(cb))
print("A与B重叠行:", overlap)
print("FRESH_final |A∪B| =", fresh_lines, "/ 284790 =", round(100 * fresh_lines / 284790, 4), "%")
print("UNION_final |A∪B∪C| =", union_lines, "/ 284790 =", round(100 * union_lines / 284790, 4), "%")
print("Mirror: 115890 / 284717 =", round(100 * 115890 / 284717, 4), "%")
print("fresh - mirror =", fresh_lines - 115890, "行")
print("round1 C 单独:", sum(len(s) for s in cc.values()))
