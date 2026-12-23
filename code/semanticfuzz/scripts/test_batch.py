"""批次执行器功能测试：从 vtest leg 取若干目录，按批执行，验证结果与覆盖率。"""
import os, sys, json, glob, time

WORK = '/path/to/work/2026/SF/r2/work'
os.environ['SF_BATCH_DIRS'] = '4'      # 每批 4 目录
os.environ.pop('SF_COV_DIR', None)      # 功能测试：无覆盖率
sys.path.insert(0, '/path/to/work/2026/SF/src')
sys.path.insert(0, '/path/to/work/2026/SF/r2')

import fused_fuzz

dirs = sorted(glob.glob(os.path.join(WORK, 'vtest/sf/pytorch/mutated_codes_pytorch/*__c0')))[:8]
print(f"选取目录: {len(dirs)}")
for d in dirs:
    print("  ", os.path.basename(d), "变体:", len([f for f in os.listdir(d) if f.endswith('.py') and f != '__fused__.py']))

t0 = time.time()
for d in dirs:
    fused_fuzz.submit_fused(d, WORK + '/vtest/sf/pytorch')
out = fused_fuzz.wait_all()
print(f"[批次] wait_all: {len(out)} 目录, 耗时 {time.time()-t0:.1f}s")

# 验证结果
ok = 0
for d in dirs:
    rj = os.path.join(d, 'fused_results.jsonl')
    if os.path.exists(rj):
        n = sum(1 for _ in open(rj))
        n_var = len([f for f in os.listdir(d) if f.endswith('.py') and f != '__fused__.py'])
        print(f"  {os.path.basename(d)}: results={n}/{n_var} {'✓' if n >= n_var else '⚠️'}")
        ok += 1
print(f"BATCH_TEST_DONE 有结果目录={ok}/{len(dirs)}")
