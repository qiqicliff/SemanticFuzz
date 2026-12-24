"""数据集：MirrorFuzz CrawlerAPIs 标准 API 清单（PT 1992 / TF 4403 / OF 907）。

r2 内置一份快照（r2/datasets/*.jsonl），并记录 sha256，保证实验可复现。
采样策略：
    --limit N      取前 N 个（与 exp 兼容）
    --sample N     按步长均匀抽样（默认；比前缀更能覆盖 API 类型多样性）
    --apis-file F  显式清单（每行一个 API 名）
"""

import os

from . import config
from .util import ensure_dir, load_json, read_lines, read_jsonl, save_json, sha256_file, write_lines


class Dataset:
    def __init__(self, lib):
        self.lib = lib
        self.path = config.DATASETS[lib]
        if not os.path.exists(self.path):
            raise SystemExit(f"数据集不存在: {self.path}")
        self.records = read_jsonl(self.path)
        self.names = [r["api_name"] for r in self.records if r.get("api_name")]
        self.sha256 = sha256_file(self.path)

    def meta(self):
        return {"lib": self.lib, "path": self.path, "n": len(self.names),
                "sha256": self.sha256}

    def select(self, limit=None, sample=None, apis_file=None):
        """返回选中的 API 名列表（保持数据集顺序）。"""
        if apis_file:
            wanted = set(read_lines(apis_file))
            # 数据集 jsonl 内有 4 个重复 api_name（如 torch.nn.utils.spectral_norm）；
            # 指定列表按名匹配时去重，避免同一 API 被计划两次（并发重复生成）。
            picked = list(dict.fromkeys(a for a in self.names if a in wanted))
            missing = sorted(wanted - set(picked))
            if missing:
                print(f"[dataset] 警告: {len(missing)} 个指定 API 不在数据集，例如 "
                      f"{missing[:3]}")
            return picked
        if limit:
            return self.names[:int(limit)]
        if sample:
            n = min(int(sample), len(self.names))
            if n <= 0:
                return []
            if n == len(self.names):
                return list(self.names)
            # 均匀步长抽样（含首尾），确定性
            step = (len(self.names) - 1) / max(1, n - 1)
            idx = sorted({min(len(self.names) - 1, round(i * step))
                          for i in range(n)})
            return [self.names[i] for i in idx]
        return list(self.names)


def intersect_selection(apis, universe_file):
    """按方法自身宇宙（如 FreeFuzz 挖矿交集）过滤，返回 (picked, skipped)。"""
    uni = read_lines(universe_file)
    usize = set(uni)
    kept = [a for a in apis if a in usize]
    skipped = [a for a in apis if a not in usize]
    return kept, skipped


def write_selection(leg_dir, apis, meta):
    ensure_dir(leg_dir)
    write_lines(os.path.join(leg_dir, "apis_planned.txt"), apis)
    save_json(os.path.join(leg_dir, "apis_planned.json"),
              {"apis": apis, "n": len(apis), **meta})
    return apis


def load_selection(leg_dir):
    data = load_json(os.path.join(leg_dir, "apis_planned.json"), {}) or {}
    apis = data.get("apis")
    if not apis:
        apis = read_lines(os.path.join(leg_dir, "apis_planned.txt"))
    return apis
