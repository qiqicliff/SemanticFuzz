"""种子/变体重复度量化：骨架哈希（去字面量/空白）→ 目录内唯一率。"""
import os, re, sys

def skeleton(code):
    code = re.sub(r'"""[\s\S]*?"""', ' "" "', code)
    code = re.sub(r"'''\s*[\s\S]*?'''", " '' ", code)
    code = re.sub(r'#.*', '', code)
    code = re.sub(r'"[^"\n]*"', '"S"', code)
    code = re.sub(r"'[^'\n]*'", "s", code)
    code = re.sub(r'\b\d+\.?\d*(?:[eE][+-]?\d+)?j?\b', 'N', code)
    code = re.sub(r'\s+', ' ', code)
    return code.strip()

def analyze(base, label, limit=None):
    n_dirs = 0; total = 0; uniq = 0; dups = 0
    per_dir_ratio = []
    for d in os.listdir(base):
        p = os.path.join(base, d)
        if not os.path.isdir(p):
            continue
        n_dirs += 1
        if limit and n_dirs > limit:
            break
        skels = []
        for fn in os.listdir(p):
            if fn.endswith('.py'):
                skels.append(skeleton(open(os.path.join(p, fn), encoding='utf-8',
                                          errors='replace').read()))
        if not skels:
            continue
        u = len(set(skels))
        total += len(skels); uniq += u
        dups += len(skels) - u
        per_dir_ratio.append(u / len(skels))
    print(f"[{label}] 目录={n_dirs} 总种子={total} 唯一={uniq} 重复={dups} "
          f"重复率={dups/max(1,total)*100:.1f}% 均值唯一率={sum(per_dir_ratio)/max(1,len(per_dir_ratio))*100:.1f}%", flush=True)
    return dups / max(1, total)

if __name__ == '__main__':
    W = '/path/to/work/2026/SF/r2/work'
    # TF 种子（采样 600 个目录，控制时间）
    analyze(W + '/full/sf/tensorflow/seeds', 'TF 种子', limit=600)
    analyze(W + '/full/sf/pytorch/seeds', 'PT 种子', limit=300)
    # 已变异目录（mutated_codes 内的变体文件）
    import random
    random.seed(1)
    def analyze_mut(base, label, k=40):
        dirs = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
        random.shuffle(dirs)
        t = u = 0
        for d in dirs[:k]:
            p = os.path.join(base, d)
            skels = []
            for fn in os.listdir(p):
                if fn.endswith('.py') and fn != '__fused__.py':
                    skels.append(skeleton(open(os.path.join(p, fn), encoding='utf-8',
                                              errors='replace').read()))
            if skels:
                t += len(skels); u += len(set(skels))
        print(f"[{label}] 采样{k}目录 变体={t} 唯一={u} 重复率={(t-u)/max(1,t)*100:.1f}%", flush=True)
    analyze_mut(W + '/full/sf/pytorch/mutated_codes_pytorch', 'PT 变异变体')
    analyze_mut(W + '/full/sf/tensorflow/mutated_codes_tensorflow', 'TF 变异变体')
    print("DUP_ANALYZE_DONE", flush=True)
