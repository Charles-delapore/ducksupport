"""Comprehensive unit test suite for ducksupport v0.1.0 (unittest & pytest compatible)."""

from __future__ import annotations

import json
import unittest

import geopandas as gpd
import numpy as np
from shapely.geometry import Point, Polygon, box

from ducksupport import (
    BarrierDasymetric,
    BarrierPycnophylactic,
    ContractViolationError,
    DuckArealInterpolator,
    MAUPAuditor,
    RasterGridSpec,
    SupportContract,
    __version__,
    verify_mass_conservation,
)


def _make_grid_gdf(
    nx: int,
    ny: int,
    *,
    x0: float = 0.0,
    y0: float = 0.0,
    dx: float = 100.0,
    dy: float = 100.0,
    crs: str = "EPSG:3857",
) -> gpd.GeoDataFrame:
    geoms = []
    ids = []
    idx = 0
    for i in range(nx):
        for j in range(ny):
            geoms.append(box(x0 + i * dx, y0 + j * dy, x0 + (i + 1) * dx, y0 + (j + 1) * dy))
            ids.append(idx)
            idx += 1
    return gpd.GeoDataFrame({"zone_id": ids}, geometry=geoms, crs=crs)


class TestSupportContract(unittest.TestCase):
    """Test fail-fast spatial contract guardrails (DS001-DS014)."""

    def setUp(self) -> None:
        self.src = _make_grid_gdf(2, 2, dx=100.0, dy=100.0, crs="EPSG:3857")
        self.src["pop"] = [100.0, 200.0, 300.0, 400.0]
        self.src["rate"] = [0.25, 0.25, 0.25, 0.25]
        self.tgt = _make_grid_gdf(4, 4, dx=50.0, dy=50.0, crs="EPSG:3857")
        self.contract = SupportContract()

    def test_undeclared_variable_fails_fast(self) -> None:
        with self.assertRaises(ContractViolationError) as ctx:
            self.contract.validate_areal(
                self.src,
                self.tgt,
                extensive=["pop"],
                requested_columns=["pop", "rate"],
            )
        rule_ids = {v.rule_id for v in ctx.exception.report.violations}
        self.assertIn("DS001", rule_ids)

    def test_empty_declaration_fails_fast(self) -> None:
        with self.assertRaises(ContractViolationError) as ctx:
            self.contract.validate_areal(self.src, self.tgt)
        rule_ids = {v.rule_id for v in ctx.exception.report.violations}
        self.assertIn("DS001", rule_ids)

    def test_geographic_crs_epsg4326_blocked(self) -> None:
        src_geo = self.src.set_crs("EPSG:4326", allow_override=True)
        tgt_geo = self.tgt.set_crs("EPSG:4326", allow_override=True)
        with self.assertRaises(ContractViolationError) as ctx:
            self.contract.validate_areal(src_geo, tgt_geo, extensive=["pop"])
        rule_ids = {v.rule_id for v in ctx.exception.report.violations}
        self.assertIn("DS004", rule_ids)

    def test_crs_mismatch_fails_fast(self) -> None:
        tgt_utm = self.tgt.set_crs("EPSG:32611", allow_override=True)
        with self.assertRaises(ContractViolationError) as ctx:
            self.contract.validate_areal(self.src, tgt_utm, extensive=["pop"])
        rule_ids = {v.rule_id for v in ctx.exception.report.violations}
        self.assertIn("DS005", rule_ids)

    def test_invalid_self_intersecting_polygon_blocked(self) -> None:
        bowtie = Polygon([(0, 0), (100, 100), (100, 0), (0, 100), (0, 0)])
        bad_src = gpd.GeoDataFrame({"pop": [50.0]}, geometry=[bowtie], crs="EPSG:3857")
        with self.assertRaises(ContractViolationError) as ctx:
            self.contract.validate_areal(bad_src, self.tgt, extensive=["pop"])
        rule_ids = {v.rule_id for v in ctx.exception.report.violations}
        self.assertIn("DS007", rule_ids)

    def test_negative_extensive_value_blocked(self) -> None:
        bad_src = self.src.copy()
        bad_src.loc[0, "pop"] = -5.0
        with self.assertRaises(ContractViolationError) as ctx:
            self.contract.validate_areal(bad_src, self.tgt, extensive=["pop"])
        rule_ids = {v.rule_id for v in ctx.exception.report.violations}
        self.assertIn("DS009", rule_ids)

    def test_low_coverage_warning_and_error(self) -> None:
        # 75% overlap triggers warning (<0.95) but passes (>=0.50)
        partial_tgt = gpd.GeoDataFrame(
            {"zone_id": [0]}, geometry=[box(0.0, 0.0, 150.0, 200.0)], crs="EPSG:3857"
        )
        report_warn = self.contract.validate_areal(
            self.src, partial_tgt, extensive=["pop"], raise_on_error=True
        )
        self.assertTrue(report_warn.passed)
        self.assertEqual([w.rule_id for w in report_warn.warnings], ["DS010"])
        self.assertAlmostEqual(report_warn.metrics["coverage_ratio"], 0.75, places=6)

        # 25% overlap triggers hard error (<0.50)
        tiny_tgt = gpd.GeoDataFrame(
            {"zone_id": [0]}, geometry=[box(0.0, 0.0, 100.0, 100.0)], crs="EPSG:3857"
        )
        with self.assertRaises(ContractViolationError) as ctx:
            self.contract.validate_areal(self.src, tiny_tgt, extensive=["pop"])
        self.assertIn("DS010", {v.rule_id for v in ctx.exception.report.violations})

    def test_raster_pixel_center_vs_corner_alignment_mismatch(self) -> None:
        corner_grid = RasterGridSpec(
            crs="EPSG:3857",
            shape=(50, 50),
            origin_x=0.0,
            origin_y=500.0,
            pixel_size_x=10.0,
            pixel_size_y=10.0,
            pixel_convention="corner",
        )
        center_grid = RasterGridSpec(
            crs="EPSG:3857",
            shape=(50, 50),
            origin_x=0.0,
            origin_y=500.0,
            pixel_size_x=10.0,
            pixel_size_y=10.0,
            pixel_convention="center",
        )
        with self.assertRaises(ContractViolationError) as ctx:
            self.contract.validate_raster_alignment(corner_grid, center_grid)
        self.assertIn("DS013", {v.rule_id for v in ctx.exception.report.violations})

        # Sub-pixel half-cell origin shift also fails fast
        shifted_grid = RasterGridSpec(
            crs="EPSG:3857",
            shape=(50, 50),
            origin_x=5.0,
            origin_y=500.0,
            pixel_size_x=10.0,
            pixel_size_y=10.0,
            pixel_convention="corner",
        )
        with self.assertRaises(ContractViolationError) as ctx2:
            self.contract.validate_raster_alignment(corner_grid, shifted_grid)
        self.assertIn("DS013", {v.rule_id for v in ctx2.exception.report.violations})

        # Valid JSON audit serialization
        parsed = json.loads(ctx2.exception.report.to_json())
        self.assertFalse(parsed["passed"])
        self.assertEqual(parsed["error_count"], 1)


class TestDuckArealInterpolator(unittest.TestCase):
    """Test exact areal interpolation mass conservation, intensive rates, and DuckDB 2.0 SQL."""

    def setUp(self) -> None:
        self.src = _make_grid_gdf(3, 3, dx=100.0, dy=100.0, crs="EPSG:3857")
        self.src["pop"] = np.arange(1, 10, dtype=np.float64) * 100.0
        self.src["jobs"] = np.arange(9, 0, -1, dtype=np.float64) * 50.0
        self.src["const_rate"] = 0.42
        self.tgt = _make_grid_gdf(4, 4, dx=75.0, dy=75.0, crs="EPSG:3857")
        self.interp = DuckArealInterpolator(backend="auto")

    def test_mass_conservation_weight_total_and_sum(self) -> None:
        for mode in ("total", "sum"):
            out = self.interp.interpolate(
                self.src,
                self.tgt,
                extensive=["pop", "jobs"],
                intensive=["const_rate"],
                weight=mode,  # type: ignore[arg-type]
            )
            mc = verify_mass_conservation(self.src, out, ["pop", "jobs"], rtol=1e-12)
            self.assertTrue(mc.passed, msg=f"Mass conservation failed for weight={mode}: {mc}")
            for col in ("pop", "jobs"):
                self.assertLess(mc.columns[col].rel_error, 1e-12)

            # Constant intensive field must be preserved identically across every covered cell
            np.testing.assert_allclose(out["const_rate"].to_numpy(), 0.42, rtol=0.0, atol=1e-12)

    def test_partial_coverage_sum_vs_total_semantics(self) -> None:
        # Target covers 75% of source; weight='sum' preserves 100% of overlapping source zones' mass
        # whereas weight='total' preserves only the covered fraction.
        partial_tgt = _make_grid_gdf(3, 3, x0=0.0, y0=0.0, dx=75.0, dy=100.0, crs="EPSG:3857")
        contract = SupportContract(min_coverage_error=0.5, min_coverage_warn=0.95)
        interp = DuckArealInterpolator(backend="geopandas", contract=contract)

        out_total = interp.interpolate(self.src, partial_tgt, extensive=["pop"], weight="total")
        out_sum = interp.interpolate(self.src, partial_tgt, extensive=["pop"], weight="sum")

        self.assertLess(out_total["pop"].sum(), self.src["pop"].sum())
        mc_sum = verify_mass_conservation(self.src, out_sum, ["pop"], rtol=1e-12)
        self.assertTrue(mc_sum.passed)

    def test_duckdb_2_0_sql_compiler_guardrails(self) -> None:
        sql = self.interp.compile_duckdb_sql(
            source_table="read_parquet('source.parquet')",
            target_table="read_parquet('target.parquet')",
            extensive=["pop"],
            intensive=["const_rate"],
            weight="sum",
            output_parquet="out_v2.parquet",
        )
        self.assertIn("LOAD spatial;", sql)
        self.assertIn("SET geometry_always_xy = true;", sql)
        self.assertIn("ST_Intersection", sql)
        self.assertIn("ST_Area", sql)
        self.assertIn("GEOPARQUET_VERSION 'V2'", sql)

        # Contract rule DS012 rejects SQL missing geometry_always_xy
        with self.assertRaises(ContractViolationError) as ctx:
            SupportContract().validate_duckdb_sql("LOAD spatial; SELECT 1;")
        self.assertIn("DS012", {v.rule_id for v in ctx.exception.report.violations})


class TestBarrierInterpolation(unittest.TestCase):
    """Test BarrierDasymetric and BarrierPycnophylactic zero-leakage guarantees."""

    def test_barrier_dasymetric_multiclass_and_zero_leakage(self) -> None:
        zone_grid = np.ones((10, 10), dtype=np.int32)
        zone_grid[:, 5:] = 2
        barrier_mask = np.zeros((10, 10), dtype=bool)
        barrier_mask[:, 4:6] = True  # 2-cell river barrier

        landcover = np.full((10, 10), 1, dtype=np.int32)
        landcover[:5, :] = 2  # High-density urban north half
        class_weights = {1: 1.0, 2: 4.0}
        zone_values = {1: 1000.0, 2: 200.0}

        res = BarrierDasymetric().disaggregate(
            zone_grid,
            zone_values,
            barrier_mask=barrier_mask,
            landcover_grid=landcover,
            class_weights=class_weights,
        )
        self.assertEqual(res.barrier_leakage, 0.0)
        self.assertTrue(np.all(res.surface[barrier_mask] == 0.0))
        self.assertLess(res.max_rel_error, 1e-12)
        # Urban half should carry 4x density of non-urban half inside Zone 1
        self.assertAlmostEqual(res.surface[0, 0] / res.surface[9, 0], 4.0, places=10)

    def test_barrier_pycnophylactic_river_zero_cross_water_leakage(self) -> None:
        """2-cell-wide water barrier separating asymmetric Left vs Right riverbanks."""
        h, w = 20, 22
        zone_grid = np.zeros((h, w), dtype=np.int32)
        # Left bank: two zones (North=1, South=2) with high population (10000 total)
        zone_grid[:10, :10] = 1
        zone_grid[10:, :10] = 2
        # 2-cell-wide river barrier at cols 10..11 (assigned to zone 1/3 in raw polygon overlap)
        zone_grid[:, 10] = 1
        zone_grid[:, 11] = 3
        # Right bank: two zones (North=3, South=4) with low population (200 total)
        zone_grid[:10, 12:] = 3
        zone_grid[10:, 12:] = 4

        river_barrier = np.zeros((h, w), dtype=bool)
        river_barrier[:, 10:12] = True

        zone_values = {1: 8000.0, 2: 2000.0, 3: 100.0, 4: 100.0}

        # Barrier-constrained Tobler Pycnophylactic
        pycno = BarrierPycnophylactic(max_iter=400, tol=1e-9, relaxation=0.5)
        res_barrier = pycno.interpolate(zone_grid, zone_values, barrier_mask=river_barrier)

        # Unconstrained baseline (no barrier mask)
        res_unconstrained = pycno.interpolate(zone_grid, zone_values, barrier_mask=None)

        # 1. Strict 0.0 density inside water barrier
        self.assertEqual(res_barrier.barrier_leakage, 0.0)
        self.assertTrue(np.all(res_barrier.surface[:, 10:12] == 0.0))

        # 2. Exact volume conservation (< 1e-10) on each bank and zone
        self.assertLess(res_barrier.max_rel_error, 1e-10)
        left_total = float(res_barrier.surface[:, :10].sum())
        right_total = float(res_barrier.surface[:, 12:].sum())
        self.assertAlmostEqual(left_total, 10000.0, places=8)
        self.assertAlmostEqual(right_total, 200.0, places=8)

        # 3. Zero cross-barrier distortion on the uniform right bank:
        # Zones 3 and 4 have identical uniform density (100 / 100 = 1.0 per cell).
        # With the barrier, right-bank density stays flat at 1.0 (zero pull from the 80.0/cell left bank).
        # Without the barrier, diffusion across the river pulls the right-bank shoreline far above 1.0!
        true_right_density = 1.0
        barrier_right_rmse = float(
            np.sqrt(np.mean((res_barrier.surface[:, 12:] - true_right_density) ** 2))
        )
        unconstrained_right_rmse = float(
            np.sqrt(np.mean((res_unconstrained.surface[:, 12:] - true_right_density) ** 2))
        )
        self.assertLess(barrier_right_rmse, 1e-10)
        self.assertGreater(unconstrained_right_rmse, 0.1)
        self.assertLess(barrier_right_rmse, unconstrained_right_rmse)


class TestMAUPAuditor(unittest.TestCase):
    """Test MAUPAuditor scale & zonation variance decomposition."""

    def test_maup_scale_and_zonation_decomposition(self) -> None:
        rng = np.random.default_rng(123)
        n = 400
        xs = rng.uniform(0.0, 1000.0, size=n)
        ys = rng.uniform(0.0, 1000.0, size=n)
        # Spatially structured variables: linear east-west gradient + local noise
        x_val = 0.01 * xs + rng.normal(0.0, 2.5, size=n)
        y_val = 0.01 * xs + rng.normal(0.0, 2.5, size=n)

        pts = gpd.GeoDataFrame(
            {"x_val": x_val, "y_val": y_val},
            geometry=[Point(x, y) for x, y in zip(xs, ys)],
            crs="EPSG:3857",
        )

        def pearson_r(df: gpd.GeoDataFrame) -> float:
            xv = df["x_val"].to_numpy(dtype=np.float64)
            yv = df["y_val"].to_numpy(dtype=np.float64)
            if len(xv) < 3 or np.std(xv) == 0.0 or np.std(yv) == 0.0:
                return float("nan")
            return float(np.corrcoef(xv, yv)[0, 1])

        auditor = MAUPAuditor(seed=7)
        report = auditor.audit(
            pts,
            pearson_r,
            scales=[125.0, 250.0, 500.0],
            intensive=["x_val", "y_val"],
            n_zonations=6,
            include_rotation=True,
            stat_name="pearson_r",
        )

        self.assertEqual(len(report.scale_curve), 3)
        # Law of total variance identity: scale_variance + zonation_variance == total_variance
        self.assertAlmostEqual(
            report.scale_variance + report.zonation_variance,
            report.total_variance,
            places=12,
        )
        self.assertAlmostEqual(
            report.scale_variance_share + report.zonation_variance_share,
            1.0,
            places=12,
        )
        # Ecological aggregation amplifies spatial correlation as grid scale coarsens
        self.assertGreater(report.scale_curve[-1].mean, report.scale_curve[0].mean)

        # JSON & Markdown report exports
        md = report.to_markdown()
        self.assertIn("MAUP Sensitivity Audit", md)
        parsed = json.loads(report.to_json())
        self.assertEqual(parsed["stat_name"], "pearson_r")
        self.assertEqual(__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
