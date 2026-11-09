"""Overlap analysis for Nsight Systems sqlite exports.

Reads one or more nsys sqlite databases (``nsys profile --export sqlite``
or the auto-exported ``*.sqlite`` next to a ``*.nsys-rep``), rebuilds the
per-device kernel timeline, and reports where GPU time went:

- wall / union-busy / true idle (interval union — de-duplicated)
- concurrency-depth histogram (how often ≥2 kernels were resident)
- per-category busy split into SOLO vs OVERLAPPED time

This is the tool behind the RESULTS.md overlap analyses (GB200 26.08 vs
26.10 version diff): kernel-sum alone double-counts concurrent kernels,
so wall decomposition must use the sweep-line union.

Usage:
    python overlap_analysis.py TRACE1.sqlite [TRACE2.sqlite ...]
        [--device N] [--steps N] [--top K]

Multiple traces are printed sequentially; pass the same number of
``--steps`` values (comma-separated) to additionally normalize buckets
per step.

Requires only stdlib (sqlite3).
"""

import argparse
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

# Order matters: first match wins.
CATEGORIZERS = [
    ("hybrid_ep", lambda n: "hybrid_ep" in n),
    ("nccl", lambda n: "ncclDevKernel" in n),
    ("cutlass_gemm", lambda n: "cutlass::device_kernel" in n),
    (
        "attention",
        lambda n: "flash_attncuteflash" in n
        or "flex_attention" in n
        or "fmha" in n.lower(),
    ),
    ("nvjet_gemm", lambda n: "nvjet" in n),
    ("triton", lambda n: "triton_" in n),
    ("elementwise", lambda n: "elementwise" in n),
    ("memcpy_kind", lambda n: "memcpy" in n.lower() or "memset" in n.lower()),
]


def categorize(name: str) -> str:
    for label, match in CATEGORIZERS:
        if match(name):
            return label
    return "other"


def load_kernels(db_path: str, device: int | None):
    """Return {deviceId: [(start_ns, end_ns, category)]} plus string-id cache."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    tables = {
        r[0]
        for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise SystemExit(
            f"{db_path}: no CUPTI_ACTIVITY_KIND_KERNEL table — "
            "is this an nsys sqlite export with CUDA tracing?"
        )
    if device is None:
        rows = cur.execute(
            "SELECT k.deviceId, k.start, k.end, k.demangledName "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k"
        )
    else:
        rows = cur.execute(
            "SELECT k.deviceId, k.start, k.end, k.demangledName "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k WHERE k.deviceId = ?",
            (device,),
        )
    per_dev = defaultdict(list)
    for dev, start, end, name_id in rows:
        per_dev[dev].append((start, end, name_id))
    con.close()
    return per_dev


def resolve_categories(db_path: str, per_dev):
    """Map demangledName string-ids to categories via StringIds."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cache = {}
    needed = {nid for ivs in per_dev.values() for _, _, nid in ivs}
    # StringIds lookups in chunks to avoid giant IN clauses.
    ids = sorted(needed)
    for i in range(0, len(ids), 500):
        chunk = ids[i : i + 500]
        q = ",".join("?" * len(chunk))
        for nid, name in cur.execute(
            f"SELECT id, value FROM StringIds WHERE id IN ({q})", chunk
        ):
            cache[nid] = categorize(name)
    con.close()
    out = defaultdict(list)
    for dev, ivs in per_dev.items():
        for s, e, nid in ivs:
            out[dev].append((s, e, cache.get(nid, "other")))
    return out


def sweep(ivs):
    """Sweep-line over one device's intervals.

    Returns (wall_ns, union_ns, depth_hist, cat_busy, cat_overlapped):
    - depth_hist[d] = time with exactly d kernels resident
    - cat_busy[c]   = wall time with ≥1 kernel of category c resident
    - cat_overlapped[c] = subset of cat_busy where ≥2 kernels (any cat) resident
    """
    events = []
    for s, e, c in ivs:
        events.append((s, 1, c))
        events.append((e, -1, c))
    # Ends before starts at the same timestamp: process ends first so that
    # zero-length gaps / abutting kernels don't inflate depth.
    events.sort(key=lambda x: (x[0], x[1]))
    depth_hist = defaultdict(int)
    cat_busy = defaultdict(int)
    cat_overlapped = defaultdict(int)
    active = defaultdict(int)
    depth = 0
    prev = ivs[0][0]
    for t, delta, cat in events:
        dt = t - prev
        if dt > 0:
            depth_hist[depth] += dt
            if depth >= 1:
                for c, n in active.items():
                    if n > 0:
                        cat_busy[c] += dt
                        if depth >= 2:
                            cat_overlapped[c] += dt
        prev = t
        depth += delta
        active[cat] += delta
        if active[cat] < 0:
            active[cat] = 0
    wall = ivs[-1][1] - ivs[0][0]
    union = sum(v for d, v in depth_hist.items() if d >= 1)
    return wall, union, depth_hist, cat_busy, cat_overlapped


def analyze(db_path: str, device: int | None, steps: float | None, top: int):
    per_dev = load_kernels(db_path, device)
    per_dev = resolve_categories(db_path, per_dev)
    label = Path(db_path).name
    agg = None
    for dev in sorted(per_dev):
        wall, union, depth_hist, cat_busy, cat_ovl = sweep(per_dev[dev])
        idle = wall - union
        print(
            f"{label} dev{dev}: wall {wall/1e9:8.1f}s | union-busy {union/1e9:8.1f}s "
            f"({union/wall*100:5.1f}%) | true idle {idle/1e9:6.1f}s ({idle/wall*100:4.1f}%)"
        )
        d2 = sum(v for d, v in depth_hist.items() if d >= 2)
        hist = "  ".join(
            f"d{d}:{v/1e9:.1f}s" for d, v in sorted(depth_hist.items()) if v > 0
        )
        print(f"    depth histogram: {hist}")
        if dev != 0:
            continue
        agg = (wall, union, cat_busy, cat_ovl)
    if agg is None:
        return
    wall, union, cat_busy, cat_ovl = agg
    if steps:
        div = f" (per step, {steps:.2f} captured)"
    else:
        div = " (window totals)"
    print(f"  per-category breakdown, dev0{div}:")
    print(f"    {'category':16} {'busy':>9} {'solo':>9} {'overlapped':>10} {'ovl%':>6}")
    for c in sorted(cat_busy, key=lambda x: -cat_busy[x])[:top]:
        b = cat_busy[c] / 1e9
        o = cat_ovl.get(c, 0) / 1e9
        solo = b - o
        if steps:
            b, o, solo = b / steps, o / steps, solo / steps
        print(
            f"    {c:16} {b:9.1f} {solo:9.1f} {o:10.1f} {o/b*100 if b else 0:5.1f}%"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("databases", nargs="+", help="nsys sqlite export path(s)")
    ap.add_argument(
        "--device",
        type=int,
        default=None,
        help="restrict to one deviceId (default: all, dev0 breakdown)",
    )
    ap.add_argument(
        "--steps",
        type=str,
        default=None,
        help="comma-separated captured-step counts, one per database, "
        "to normalize per step (e.g. '1.981,2.185')",
    )
    ap.add_argument("--top", type=int, default=12, help="rows per table")
    args = ap.parse_args()
    steps_list = None
    if args.steps:
        steps_list = [float(x) for x in args.steps.split(",")]
        if len(steps_list) != len(args.databases):
            ap.error(f"--steps needs {len(args.databases)} values")
    for i, db in enumerate(args.databases):
        if not Path(db).exists():
            print(f"skip {db}: not found", file=sys.stderr)
            continue
        steps = steps_list[i] if steps_list else None
        analyze(db, args.device, steps, args.top)
        print()


if __name__ == "__main__":
    main()
