"""Pure-CPU micro-benchmarks for ducksupport v0.1.0.

Measures wall-clock runtime and peak Python memory (tracemalloc) for:
  1. Exact areal interpolation across regular polygon grids (source -> target).
  2. Barrier-constrained Tobler pycnophylactic convergence on 2D raster grids.
"""

from __future__ import annotations

import json
import time
import tracemalloc

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from ducksupport import (
    BarrierPycnophylactic,
    DuckArealInterpolator,
    verify_mass_conservation,
)


def _grid(nx: int, ny: int, width: float = 10000.0, height: float = 10000.0) -> gpd.GeoDataFrame:
    dx = width / nx
    dy = height / ny
    geoms = [
        box(i * dx, j * dy, (i + 1) * dx, (j + 1) * dy)
        for i in range(nx)
        for j in range(ny)
    ]
    return gpd.GeoDataFrame(
        {"zone_id": np.arange(len(geoms), dtype=np.int64)},
        geometry=geoms,
        crs="EPSG:3857",
    )


def bench_areal(src_n: int, tgt_n: int) -> dict[str, float | int | bool | str]:
    rng = np.random.default_rng(42)
    src = _grid(src_n, src_n)
    src["pop"] = rng.uniform(50.0, 5000.0, size=len(src))
    src["rate"] = rng.uniform(0.05, 0.95, size=len(src))
    tgt = _grid(tgt_n, tgt_n)

    interp = DuckArealInterpolator(backend="geopandas")

    tracemalloc.start()
    t0 = time.perf_counter()
    out = interp.interpolate(src, tgt, extensive=["pop"], intensive=["rate"], weight="total")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    mc = verify_mass_conservation(src, out, ["pop"], rtol=1e-10)
    return {
        "benchmark": f"areal_{src_n}x{src_n}_to_{tgt_n}x{tgt_n}",
        "source_polygons": len(src),
        "target_polygons": len(tgt),
        "elapsed_ms": round(elapsed_ms, 2),
        "peak_mem_mb": round(peak_bytes / (1024 * 1024), 3),
        "mass_rel_err": mc.columns["pop"].rel_error,
        "mass_conserved": mc.passed,
    }


def bench_barrier_pycno(size: int) -> dict[str, float | int | bool | str]:
    zone_grid = np.zeros((size, size), dtype=np.int32)
    mid = size // 2
    zone_grid[:mid, :mid] = 1
    zone_grid[mid:, :mid] = 2
    zone_grid[:mid, mid:] = 3
    zone_grid[mid:, mid:] = 4

    barrier = np.zeros((size, size), dtype=bool)
    barrier[:, mid - 1 : mid + 1] = True  # 2-cell vertical water barrier

    zone_values = {1: 50000.0, 2: 12000.0, 3: 4000.0, 4: 8000.0}
    pycno = BarrierPycnophylactic(max_iter=1500, tol=1e-5, relaxation=0.8)

    tracemalloc.start()
    t0 = time.perf_counter()
    res = pycno.interpolate(zone_grid, zone_values, barrier_mask=barrier)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "benchmark": f"barrier_pycno_{size}x{size}",
        "grid_cells": size * size,
        "iterations": res.iterations,
        "converged": res.converged,
        "elapsed_ms": round(elapsed_ms, 2),
        "peak_mem_mb": round(peak_bytes / (1024 * 1024), 3),
        "max_rel_err": res.max_rel_error,
        "barrier_leakage": res.barrier_leakage,
    }


def main() -> None:
    results = [
        bench_areal(15, 20),
        bench_areal(30, 35),
        bench_barrier_pycno(64),
        bench_barrier_pycno(128),
    ]
    print("=== ducksupport v0.1.0 Micro-Benchmark Results ===")
    for row in results:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
