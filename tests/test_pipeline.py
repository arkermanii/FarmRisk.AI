"""
FarmRisk.AI — End-to-end pipeline test suite (native ``unittest``).

Validates the local data environment built by the ingestion + analytics layers:

  * Schema integrity        — every table initialises cleanly with FK enforcement.
  * Referential integrity   — a bad ``unit_id`` violates the foreign key and the
                              surrounding transaction rolls back atomically.
  * Idempotency             — running the OMAFRA and weather loaders twice does
                              not duplicate rows (provenance-scoped replace).
  * Physical boundaries     — soil moisture stays in [0, 1] and GDD is >= 0.

Each test runs against a fresh temporary SQLite database, so the suite never
touches ``data/farmrisk.db``. Run from the repo root with either:

    python -m unittest tests.test_pipeline
    python tests/test_pipeline.py
"""

from __future__ import annotations

import csv
import io
import shutil
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

# Make the repo root importable so ``src.*`` resolves regardless of CWD.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion import database_initializer as dbinit          # noqa: E402
from src.ingestion import omafra_parser                            # noqa: E402
from src.analytics.weather_extractor import WeatherExtractor       # noqa: E402

PANEL_YEARS = range(dbinit.PANEL_START_YEAR, dbinit.PANEL_END_YEAR + 1)
EXPECTED_COUNTIES = 3
EXPECTED_COUNTY_YEARS = EXPECTED_COUNTIES * len(list(PANEL_YEARS))   # 3 x 21 = 63


def _write_sample_omafra_csv(path: Path) -> None:
    """Write a realistic imperial OMAFRA CSV (bu/ac) for the three pilot counties.

    Uses mixed real-world name spellings so the parser's county resolver is
    exercised end-to-end.
    """
    display_names = {
        "Huron": "Huron County",
        "Chatham-Kent": "Municipality of Chatham-Kent",
        "Perth": "Perth",
    }
    base_bu = {"Huron": 82.0, "Chatham-Kent": 90.0, "Perth": 86.0}
    rows = [["Year", "County", "Seeded Acres", "Harvested Acres", "Yield (bu/ac)"]]
    for year in PANEL_YEARS:
        k = year - dbinit.PANEL_START_YEAR
        for canon, disp in display_names.items():
            # Deterministic: tech-trend up, gentle interannual wobble (no RNG).
            yld = base_bu[canon] + 0.6 * k + 4.0 * ((k % 3) - 1)
            seeded = 60_000 + 500 * k
            harvested = int(seeded * 0.96)
            rows.append([year, disp, f"{seeded:,}", f"{harvested:,}", round(yld, 1)])
    with open(path, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)


class PipelineTestCase(unittest.TestCase):
    """Base fixture: a fresh MOCK-seeded database and a sample OMAFRA CSV."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="farmrisk_test_"))
        self.db_path = self.tmpdir / "farmrisk.db"
        self.csv_path = self.tmpdir / "omafra_sample.csv"
        dbinit.build_database(db_path=self.db_path, overwrite=True)
        _write_sample_omafra_csv(self.csv_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # -- helpers ------------------------------------------------------- #

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _count(self, conn: sqlite3.Connection, table: str, where: str = "") -> int:
        sql = f"SELECT COUNT(*) FROM {table}"
        if where:
            sql += f" WHERE {where}"
        return conn.execute(sql).fetchone()[0]

    def _load_omafra(self) -> int:
        """Run the OMAFRA loader with stdout (the QA report) suppressed."""
        with redirect_stdout(io.StringIO()):
            inserted, _ = omafra_parser.run(self.csv_path, self.db_path)
        return inserted

    def _load_weather(self) -> int:
        return WeatherExtractor(db_path=self.db_path).run()


class TestSchemaIntegrity(PipelineTestCase):

    def test_all_tables_created(self) -> None:
        conn = self._connect()
        try:
            present = {
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        finally:
            conn.close()
        for table in dbinit.TABLE_ORDER:
            self.assertIn(table, present, f"missing table: {table}")

    def test_mock_seed_rowcounts(self) -> None:
        conn = self._connect()
        try:
            self.assertEqual(self._count(conn, "spatial_units"), EXPECTED_COUNTIES)
            self.assertEqual(
                self._count(conn, "historical_yields", "data_source='MOCK'"),
                EXPECTED_COUNTY_YEARS,
            )
            self.assertEqual(
                self._count(conn, "climate_indices_historical", "data_source='MOCK'"),
                EXPECTED_COUNTY_YEARS,
            )
        finally:
            conn.close()

    def test_no_foreign_key_violations_on_fresh_build(self) -> None:
        conn = self._connect()
        try:
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        finally:
            conn.close()

    def test_climate_composite_key_enforced(self) -> None:
        """The widened key permits MOCK+ERA5-Land but blocks duplicate MOCK."""
        conn = self._connect()
        try:
            # Inserting a second MOCK row for an existing (unit_id, crop_year)
            # must violate UNIQUE(unit_id, crop_year, data_source).
            existing = conn.execute(
                "SELECT unit_id, crop_year FROM climate_indices_historical "
                "WHERE data_source='MOCK' LIMIT 1"
            ).fetchone()
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO climate_indices_historical "
                    "(unit_id, crop_year, gdd_base0_c, gdd_flowering_c, total_precip_mm, "
                    " precip_anomaly_mm, max_consecutive_dry_days, frost_days, "
                    " heat_stress_days_gt30, mean_soil_moisture_vol, min_soil_moisture_vol, "
                    " spei_3month, overwinter_min_temp_c, snow_cover_days, data_source) "
                    "VALUES (?, ?, 1,1,1,1,1,1,1,0.3,0.2,0,-10,30,'MOCK')",
                    existing,
                )
        finally:
            conn.close()


class TestReferentialIntegrity(PipelineTestCase):

    def test_bad_unit_id_violates_fk_and_rolls_back(self) -> None:
        """A bad unit_id inside a transaction raises and rolls the WHOLE tx back."""
        conn = self._connect()
        try:
            before_mock = self._count(conn, "historical_yields", "data_source='MOCK'")

            # Atomic transaction: a legitimate delete followed by an FK-violating
            # insert. The insert must raise and the delete must NOT persist.
            with self.assertRaises(sqlite3.IntegrityError):
                with conn:  # commits on success, rolls back on exception
                    conn.execute("DELETE FROM historical_yields WHERE data_source='MOCK'")
                    conn.execute(
                        "INSERT INTO historical_yields "
                        "(unit_id, crop_year, crop_type, planted_area_ha, harvested_area_ha, "
                        " yield_t_ha, production_t, detrended_yield_t_ha, yield_anomaly_pct, "
                        " data_source) "
                        "VALUES (99999, 2024, 'winter_wheat', 1,1,1,1,1,1,'OMAFRA')"
                    )

            after_mock = self._count(conn, "historical_yields", "data_source='MOCK'")
            # Rollback proof: the delete was undone, the bad row never landed.
            self.assertEqual(before_mock, after_mock)
            self.assertEqual(
                self._count(conn, "historical_yields", "unit_id=99999"), 0
            )
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        finally:
            conn.close()


class TestIdempotency(PipelineTestCase):

    def test_omafra_loader_is_idempotent(self) -> None:
        first = self._load_omafra()
        second = self._load_omafra()
        self.assertEqual(first, second)
        conn = self._connect()
        try:
            self.assertEqual(
                self._count(conn, "historical_yields", "data_source='OMAFRA'"),
                EXPECTED_COUNTY_YEARS,
            )
            # MOCK baseline is untouched by the OMAFRA load (provenance split).
            self.assertEqual(
                self._count(conn, "historical_yields", "data_source='MOCK'"),
                EXPECTED_COUNTY_YEARS,
            )
        finally:
            conn.close()

    def test_weather_loader_is_idempotent(self) -> None:
        first = self._load_weather()
        second = self._load_weather()
        self.assertEqual(first, second)
        conn = self._connect()
        try:
            self.assertEqual(
                self._count(conn, "climate_indices_historical", "data_source='ERA5-Land'"),
                EXPECTED_COUNTY_YEARS,
            )
            # MOCK climate baseline survives the ERA5-Land refresh.
            self.assertEqual(
                self._count(conn, "climate_indices_historical", "data_source='MOCK'"),
                EXPECTED_COUNTY_YEARS,
            )
        finally:
            conn.close()

    def test_provenances_coexist_after_full_load(self) -> None:
        self._load_omafra()
        self._load_weather()
        conn = self._connect()
        try:
            self.assertEqual(
                self._count(conn, "historical_yields"), 2 * EXPECTED_COUNTY_YEARS
            )
            self.assertEqual(
                self._count(conn, "climate_indices_historical"), 2 * EXPECTED_COUNTY_YEARS
            )
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        finally:
            conn.close()


class TestPhysicalBoundaries(PipelineTestCase):

    def test_weather_variables_within_physical_bounds(self) -> None:
        self._load_weather()
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT mean_soil_moisture_vol, min_soil_moisture_vol, "
                "gdd_base0_c, gdd_flowering_c, heat_stress_days_gt30, frost_days "
                "FROM climate_indices_historical WHERE data_source='ERA5-Land'"
            ).fetchall()
        finally:
            conn.close()

        self.assertEqual(len(rows), EXPECTED_COUNTY_YEARS)
        for mean_sm, min_sm, gdd, gdd_flower, heat, frost in rows:
            # Soil moisture is a volumetric fraction: must stay in [0, 1].
            self.assertGreaterEqual(mean_sm, 0.0)
            self.assertLessEqual(mean_sm, 1.0)
            self.assertGreaterEqual(min_sm, 0.0)
            self.assertLessEqual(min_sm, 1.0)
            self.assertLessEqual(min_sm, mean_sm)
            # GDD is an accumulation of non-negative degree-days.
            self.assertGreaterEqual(gdd, 0.0)
            self.assertGreaterEqual(gdd_flower, 0.0)
            self.assertLessEqual(gdd_flower, gdd)  # flowering window is a subset
            # Day counters are non-negative and bounded by the season length.
            self.assertGreaterEqual(heat, 0)
            self.assertGreaterEqual(frost, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
