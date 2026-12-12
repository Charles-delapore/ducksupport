# ducksupport

**Spatial contract guardrails, DuckDB 2.0 areal interpolation, barrier-constrained dasymetric/pycnophylactic disaggregation, and MAUP sensitivity auditing for Python.**

> Renamed from `geosupport` to `ducksupport` to avoid PyPI import collisions with `python-geosupport`.

## Why `ducksupport`?

Change-of-support workflows silently break in four classic ways:
1. **Unchecked spatial contracts** — computing planar areas in `EPSG:4326`, guessing extensive vs. intensive semantics, or mixing pixel-center and pixel-corner rasters.
2. **Coordinate axis-order drift** — DuckDB Spatial / GeoParquet pipelines without explicit `SET geometry_always_xy = true;`.
3. **Cross-barrier leakage** — unconstrained dasymetric or Tobler pycnophylactic smoothing bleeding urban density across rivers, coastlines, or restricted corridors.
4. **Unreported MAUP instability** — publishing a spatial correlation or slope without decomposing Scale Effect vs. Zonation Effect variance.

`ducksupport` enforces deterministic fail-fast contracts (`DS001`–`DS014`) before executing any change-of-support operator, compiles production DuckDB 2.0 Spatial SQL (`GEOPARQUET_VERSION 'V2'`) alongside an exact offline GeoPandas/Shapely engine, implements zero-flux Neumann barrier pycnophylactic smoothing, and audits MAUP sensitivity in a few lines of Python.

## Modules

| Module | Public API | Responsibility |
|---|---|---|
| `ducksupport.contract` | `SupportContract`, `ContractViolationError`, `ContractReport`, `RasterGridSpec` | 14 fail-fast spatial contract rules (`DS001`–`DS014`) + JSON audit reports |
| `ducksupport.areal` | `DuckArealInterpolator`, `verify_mass_conservation` | Dual-backend (`auto` / `duckdb` / `geopandas`) areal interpolation, DuckDB 2.0 SQL compiler, R `areal::aw_verify` parity |
| `ducksupport.barrier` | `BarrierDasymetric`, `BarrierPycnophylactic` | Binary/multi-class dasymetric redistribution and Neumann zero-flux barrier Tobler pycnophylactic smoothing |
| `ducksupport.maup` | `MAUPAuditor`, `MAUPAuditReport`, `ScaleSummary` | Multi-scale + origin-shift/rotation MAUP variance decomposition (JSON & Markdown reports) |

## Quickstart

```python
from ducksupport import (
    DuckArealInterpolator,
    BarrierPycnophylactic,
    MAUPAuditor,
    verify_mass_conservation,
)

# 1. Contract-guarded areal interpolation (extensive + intensive)
interp = DuckArealInterpolator(backend="auto")
target_out = interp.interpolate(
    source_gdf,
    target_gdf,
    extensive=["population"],
    intensive=["median_income"],
    weight="total",
)
assert verify_mass_conservation(source_gdf, target_out, ["population"]).passed

# 2. Compile production DuckDB 2.0 Spatial SQL with GeoParquet V2 export
sql = interp.compile_duckdb_sql(
    source_table="read_parquet('source.parquet')",
    target_table="read_parquet('target.parquet')",
    extensive=["population"],
    intensive=["median_income"],
    output_parquet="interpolated_v2.parquet",
)

# 3. Barrier-constrained Tobler pycnophylactic smoothing (zero cross-water leakage)
pycno = BarrierPycnophylactic(max_iter=400, tol=1e-8)
res = pycno.interpolate(zone_grid, zone_values, barrier_mask=water_mask)
assert res.barrier_leakage == 0.0
```

## Contract Rules (`DS001`–`DS014`)

- `DS001`: Explicit `extensive` vs. `intensive` variable declaration (no heuristic guessing, no overlap).
- `DS002`: Declared columns exist in source and are numeric.
- `DS003`: Source and target CRS must both be defined.
- `DS004`: Geographic CRS (`EPSG:4326` / `is_geographic`) hard block for planar area operations.
- `DS005`: Exact source/target CRS match (no silent reprojection).
- `DS006`: No null or empty geometries.
- `DS007`: Topological geometry validity (`is_valid`).
- `DS008`: Polygonal geometry type enforcement (`Polygon` / `MultiPolygon`).
- `DS009`: Finite, non-negative extensive values (configurable opt-out).
- `DS010`: Source-to-target spatial coverage error and warning thresholds.
- `DS011`: Unique, non-null zone identifiers when specified.
- `DS012`: DuckDB 2.0 `LOAD spatial;` and `SET geometry_always_xy = true;` SQL guard (+ optional `GEOPARQUET_VERSION 'V2'`).
- `DS013`: Raster pixel-center vs. pixel-corner alignment and sub-pixel origin phase check.
- `DS014`: Physical barrier mask & auxiliary raster mass-conservation feasibility check.

## Testing & Benchmarks

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python benchmarks/bench_areal_and_barrier.py
```

## License

MIT License — `@Charles-delapore`.
