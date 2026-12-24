"""方法注册表。"""

from .dfuzz import DFuzzDriver
from .freefuzz import FreeFuzzDriver
from .mirrorfuzz import MirrorFuzzDriver
from .sf import SFDriver
from .titanfuzz import TitanFuzzDriver

DRIVERS = {
    "sf": SFDriver,
    "sf-no_boundary": SFDriver,
    "sf-no_recombine": SFDriver,
    "sf-direct": SFDriver,
    "sf-combos": SFDriver,
    "sf-random": SFDriver,
    "LLM_abl": SFDriver,
    "gpt": SFDriver,
    "llm-gpt": SFDriver,
    "llm-glm": SFDriver,
    "llm-ds41": SFDriver,
    "al-dsv4": SFDriver,
    "al-glm": SFDriver,
    "al-gpt": SFDriver,
    "titanfuzz": TitanFuzzDriver,
    "freefuzz": FreeFuzzDriver,
    "dfuzz": DFuzzDriver,
    "mirrorfuzz": MirrorFuzzDriver,
}


def get_driver(method):
    if method not in DRIVERS:
        raise SystemExit(f"未知方法 {method}；可选: {', '.join(DRIVERS)}")
    return DRIVERS[method]
