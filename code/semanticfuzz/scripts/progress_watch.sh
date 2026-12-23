#!/bin/bash
# r2 四方法实时进度看板（只读文件，绝不影响运行中的实验）
# 用法:  watch -n 5 -d bash scripts/progress_watch.sh
cd /path/to/work/2026/SF/r2 || exit 1
date '+%F %T'
echo "----------------------------------------------------------------"
for m in titanfuzz freefuzz mirrorfuzz dfuzz; do
python3 - "$m" <<'PYEOF'
import json, os, sys, time
m = sys.argv[1]
d = f"work/full/{m}/pytorch"
# 已完成：显示程序总数 / 成功数 / 覆盖率
try:
    r = json.load(open(f"{d}/result.json"))
    cat = r.get("categories") or {}
    att, pla = r.get("apis_attempted", 0) or r.get("apis_attempted", 0), r.get("apis_planned", 0)
    mark = "✅" if isinstance(att, int) and att >= pla else "⚠️部分"
    print(f"{m:<11} {mark} {r['status']:<9} att={att}/{pla} programs={r.get('programs')} "
          f"success={cat.get('success')} cov={r['coverage']['percent']}%")
    raise SystemExit
except FileNotFoundError:
    pass
except SystemExit:
    raise
try:
    p = json.load(open(f"{d}/progress.json"))
except Exception:
    print(f"{m:<11} (无 progress)"); raise SystemExit
phase = (p.get("phase") or "")[:26]
if m == "dfuzz" and phase.startswith("dfuzz_run_prompts"):
    done, total, unit = p.get("prompts_done", 0), p.get("prompts_total", "?"), "prompts"
else:
    done, total, unit = p.get("apis_done", 0), p.get("apis_total", "?"), "apis"
line = f"{m:<11} {phase:<26} {done}/{total} {unit}"
j = f"{d}/coverage/journal.jsonl"
totals = {"titanfuzz": 10022, "mirrorfuzz": 8491}
if os.path.exists(j):
    try:
        n = sum(1 for _ in open(j, errors="ignore"))
        line += f"  回放={n}" + (f"/{totals[m]}" if m in totals else "")
    except Exception:
        pass
try:
    if "coverage" not in phase and time.time() - os.path.getmtime(f"{d}/progress.json") > 180:
        line += "  [停滞?]"
except OSError:
    pass
print(line)
PYEOF
done
echo "----------------------------------------------------------------"
pgrep -af 'r2.py run --method' 2>/dev/null | grep -v grep | grep -oE '\-\-method [a-z]+' | sort | uniq -c | sed 's/--method //;s/^/存活: /'
