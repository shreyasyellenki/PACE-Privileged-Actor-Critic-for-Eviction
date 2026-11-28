"""Generate synthetic traces, compute next_use[t], save/load .npz.

Usage:
    trace = make_trace(n=2_000_000, cache_size=64, seed=0)
    save_trace(trace_path(64), trace)
    trace = load_trace(trace_path(64))
"""
from dataclasses import dataclass

import numpy as np

TRAIN_FRACTION = 0.8  # first 80% of a trace = train, last 20% = eval


@dataclass(frozen=True)
class Trace:
    reqs: np.ndarray      # int64 [N], page IDs
    next_use: np.ndarray  # int64 [N], index of the next request for reqs[t]; N means never
    cache_size: int       # the C this trace was generated for (pattern sizes scale with C)
    seed: int

    def __len__(self) -> int:
        return len(self.reqs)

    def split_range(self, split: str) -> tuple[int, int]:
        """(lo, hi) request indices for split in {"train", "eval"}."""
        cut = int(len(self) * TRAIN_FRACTION)
        if split == "train":
            return 0, cut
        if split == "eval":
            return cut, len(self)
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")


def generate(n: int, cache_size: int, seed: int, hot_frac: float = 1.0,
             p_hot: float = 0.6, p_scan: float = 0.25, p_loop: float = 0.15,
             phase_mult: int = 100) -> np.ndarray:
    """Synthetic trace of n page IDs: three INTERLEAVED streams (like several clients at once).

    Each request comes from one stream, chosen at random:
      hot  (p_hot):  Zipf over a hot set of hot_frac*C pages; the hot set is redrawn every
                     phase_mult*C requests (default 100C)
      scan (p_scan): sequential pages, mostly used once; jumps to a new spot every ~2C requests
      loop (p_loop): cycles over 0.5C to 2C pages, 2 to 5 times, then starts a new loop

    Interleaving matters: scans and loops constantly push hot pages out of an LRU cache, so a
    past-only policy that uses history (e.g. ARC) clearly beats LRU. There is room to learn
    without seeing the future. All sizes scale with C, so only the reward delay changes with C.
    """
    C = cache_size
    rng = np.random.default_rng(seed)
    n_pages = 40 * C                   # footprint well above 10C
    hot_size = int(hot_frac * C)
    phase_len = phase_mult * C

    zipf_p = 1.0 / np.arange(1, hot_size + 1)
    zipf_p /= zipf_p.sum()
    stream = rng.choice(3, size=n, p=[p_hot, p_scan, p_loop])
    zipf_draw = rng.choice(hot_size, size=n, p=zipf_p)

    out = np.empty(n, dtype=np.int64)
    hot = None
    scan_pos = int(rng.integers(n_pages))
    loop_base = loop_size = loop_i = loop_left = 0
    for t in range(n):
        if t % phase_len == 0:                         # phase shift: new hot set
            hot = rng.choice(n_pages, size=hot_size, replace=False)
        s = stream[t]
        if s == 0:                                     # hot
            out[t] = hot[zipf_draw[t]]
        elif s == 1:                                   # scan
            out[t] = scan_pos % n_pages
            scan_pos += 1
            if rng.random() < 1 / (2 * C):
                scan_pos = int(rng.integers(n_pages))
        else:                                          # loop
            if loop_left == 0:
                loop_size = int(rng.integers(C // 2, 2 * C + 1))
                loop_base = int(rng.integers(0, n_pages - loop_size))
                loop_left, loop_i = loop_size * int(rng.integers(2, 6)), 0
            out[t] = loop_base + loop_i % loop_size
            loop_i += 1
            loop_left -= 1
    return out


def compute_next_use(reqs: np.ndarray) -> np.ndarray:
    """next_use[t] = next index of reqs[t], or len(reqs) if never requested again."""
    reqs = np.asarray(reqs)
    n = len(reqs)
    nxt = np.full(n, n, dtype=np.int64)
    order = np.argsort(reqs, kind="stable")          # groups each page's requests, in time order
    same = reqs[order[1:]] == reqs[order[:-1]]
    nxt[order[:-1][same]] = order[1:][same]
    return nxt


# Named workloads for train/test-shift evaluation: generate() kwargs. "base" is what every run trains on.
# A "seed" entry is an offset added to the trace seed (same distribution, different sample).
WORKLOADS: dict[str, dict] = {
    "base":       {},
    "base_s1":    {"seed": 1},                                     # control: same mix, new sample
    "scan_heavy": {"p_hot": 0.30, "p_scan": 0.55, "p_loop": 0.15},
    "loop_heavy": {"p_hot": 0.30, "p_scan": 0.15, "p_loop": 0.55},
    "hot_heavy":  {"p_hot": 0.85, "p_scan": 0.10, "p_loop": 0.05},
    "fast_phase": {"phase_mult": 25},                              # hot set changes 4x as often
    "slow_phase": {"phase_mult": 400},                             # 4x less often
    "small_hot":  {"hot_frac": 0.5},
}


def make_trace(n: int, cache_size: int, seed: int = 0, workload: str = "base") -> Trace:
    """generate() + compute_next_use() bundled into a Trace. workload: a WORKLOADS key."""
    kw = dict(WORKLOADS[workload])
    gen_seed = seed + kw.pop("seed", 0)
    reqs = generate(n, cache_size, gen_seed, **kw)
    return Trace(reqs, compute_next_use(reqs), cache_size, gen_seed)


def trace_path(cache_size: int, seed: int = 0, workload: str = "base") -> str:
    """Standard file name, so every script finds the same trace: data/trace_c{C}_s{seed}.npz for
    "base" (the training trace), data/trace_{workload}_c{C}_s{seed}.npz otherwise."""
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload {workload!r}; choose from {sorted(WORKLOADS)}")
    prefix = "trace" if workload == "base" else f"trace_{workload}"
    return f"data/{prefix}_c{cache_size}_s{seed}.npz"


def save_trace(path: str, trace: Trace) -> None:
    np.savez_compressed(path, reqs=trace.reqs, next_use=trace.next_use,
                        cache_size=trace.cache_size, seed=trace.seed)


def load_trace(path: str) -> Trace:
    d = np.load(path)
    return Trace(d["reqs"].astype(np.int64), d["next_use"].astype(np.int64),
                 int(d["cache_size"]), int(d["seed"]))
