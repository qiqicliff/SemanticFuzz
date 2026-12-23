#!/bin/bash
# 片段融合：四个已死腿的 programs → 每 API 单个 __merged__.py
cd /path/to/work/2026/SF/r2 || exit 1
P=/path/to/.conda/envs/FreeFuzz/bin/python
ORIG=/path/to/work/2026/SF/r2/references/completed/prog_orig

fuse() {
  echo "[fuse] $1/$2 start $(date '+%T')"
  $P - "$1" "$2" "$3" "$ORIG/${1}_${2}" <<'PYEOF'
import sys, os
sys.path.insert(0, '/path/to/work/2026/SF/r2')
from r2data import merge_programs
m, l, imp, orig = sys.argv[1:5]
merge_programs.build(m, l, import_line=imp, orig_root=orig)
# 清理残留非合并 .py（原件已存 ff_orig/prog_orig）
root = f"work/full/{m}/{l}/programs"
n = 0
for base, dirs, files in os.walk(root):
    for fn in files:
        if fn.endswith(".py") and fn != "__merged__.py":
            try:
                os.unlink(os.path.join(base, fn)); n += 1
            except OSError:
                pass
print(f"[merge-sweep] removed {n} residual .py")
PYEOF
  echo "[fuse] $1/$2 done $(date '+%T')"
}

fuse dfuzz tensorflow "import tensorflow as tf"
fuse dfuzz pytorch "import torch"
fuse titanfuzz pytorch "import torch"
fuse mirrorfuzz pytorch "import torch"
echo "ALL_FUSED $(date '+%T')"
