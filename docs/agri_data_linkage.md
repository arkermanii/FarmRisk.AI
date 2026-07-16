# Linking the Intelligence Hub to authoritative data (StatCan & OMAFRA)

The hub (`src/dashboard/streamlit_dashboard.py`) separates **live** data (read from
`farmrisk.db` — exact) from **reference** statistics (curated public figures in the
`GLOBAL_PRODUCTION_MT`, `ONTARIO_PRODUCTION_T`, `ONTARIO_SHARE_OF_CANADA_PCT`,
`EXPORT_SHARE_PCT`, and `CANADA_GLOBAL_RANK` dicts). This guide shows how to turn
each reference figure into a live feed.

Golden rule (same as the climate adapter): **fetch during an explicit refresh
step, cache to disk/DB, and let the dashboard read only the cache.** Never issue a
network call inside a Streamlit render — it makes the UI slow and flaky and can hit
rate limits. Build a small `ingestion/agstats_loader.py` that refreshes a
`reference_stats` table on demand (or on a schedule) and have the dashboard read
that table via a cached loader.

## 1. Statistics Canada — the Web Data Service (WDS)

StatCan exposes every table through a free JSON API (no key). The two most useful
tables for this hub:

| Table (PID) | What it gives you | Hub fields it replaces |
|---|---|---|
| **32-10-0359-01** — Estimated areas, yield, production of principal field crops | Corn, soybean, wheat area/yield/production by province & year | `ONTARIO_PRODUCTION_T`, Canada totals, `ONTARIO_SHARE_OF_CANADA_PCT` |
| **32-10-0456-01** — Greenhouse vegetables | Greenhouse area/production by province | Greenhouse share |
| **12-10-0011 / trade tables** — International merchandise trade | Export/import values by commodity | `EXPORT_SHARE_PCT`, exporter ranking |

Pattern for a full table pull (cache the CSV, then compute shares):

```python
# ingestion/agstats_loader.py  (run on refresh, NOT inside the dashboard)
import io, zipfile, json, urllib.request, pandas as pd

WDS = "https://www150.statcan.gc.ca/t1/wds/rest"

def fetch_statcan_table(pid: str, cache_dir="data/agstats_cache") -> pd.DataFrame:
    # 1) ask WDS for the full-table CSV download URL
    url = f"{WDS}/getFullTableDownloadCSV/{pid}/en"
    meta = json.loads(urllib.request.urlopen(url, timeout=60).read())
    csv_zip_url = meta["object"]
    # 2) download the zipped CSV to cache, then read it
    raw = urllib.request.urlopen(csv_zip_url, timeout=120).read()
    zf = zipfile.ZipFile(io.BytesIO(raw))
    name = next(n for n in zf.namelist() if n.endswith(".csv"))
    df = pd.read_csv(zf.open(name))
    return df

def ontario_share(df: pd.DataFrame, crop: str, year: int) -> float:
    sub = df[(df["Type of crop"].str.contains(crop, case=False)) &
             (df["REF_DATE"] == year) &
             (df["Estimates"] == "Production (metric tonnes)")]
    ont = sub.loc[sub["GEO"] == "Ontario", "VALUE"].sum()
    can = sub.loc[sub["GEO"] == "Canada", "VALUE"].sum()
    return 100.0 * ont / can if can else float("nan")
```

(The exact column labels — `GEO`, `REF_DATE`, `Estimates`, `Type of crop`, `VALUE`
— are StatCan's standard vectorised-CSV schema; confirm against the downloaded
header, which can shift slightly year to year.)

Persist the computed numbers to a `reference_stats(metric, crop, geo, year, value,
source, refreshed_utc)` table in `farmrisk.db`, then add a cached dashboard
loader:

```python
@st.cache_data(ttl=86400)
def load_reference_stats(db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as c:
        return pd.read_sql("SELECT * FROM reference_stats", c)
```

and swap the hard-coded dicts for lookups against that frame. The provenance
column keeps the audit trail the model-risk story (OSFI E-23) needs.

## 2. OMAFRA / data.ontario.ca — county granularity

County-level area/yield/production (the layer below the province) comes from
Ontario's open-data portal, not StatCan:

- **Ontario field-crop area & production estimates by county** —
  https://data.ontario.ca/dataset/ontario-field-crop-area-and-production-estimates-by-county
  (CSV; corn, soybeans, winter wheat by county, 2004–present). This is the exact
  source that replaces the representative `CROP_REFERENCE` corn/soy figures and
  extends the live winter-wheat panel to corn and soybeans.
- **Aggregated Ontario greenhouse vegetable production** —
  https://data.ontario.ca/dataset/aggregated-ontario-greenhouse-vegetable-production

Load pattern mirrors the existing `ingestion/omafra_parser.py`: read the CSV,
normalise county names to `spatial_units.unit_code`, convert imperial → metric
with the fixed factors already defined there, tag a provenance
(`data_source = 'OMAFRA-county'`), and write scoped/transactional so nothing else
is disturbed. Then the regional page's corn/soy bars become live, exactly like
winter wheat is today.

## 3. Global context (FAO / USDA)

`GLOBAL_PRODUCTION_MT` and the exporter ranking are best refreshed from:

- **FAOSTAT** (https://www.fao.org/faostat/) — world production by crop (bulk CSV
  or API).
- **USDA FAS PSD** (https://apps.fas.usda.gov/psdonline/) — world production &
  trade, updated monthly.

These change slowly (annual), so a quarterly manual refresh into `reference_stats`
is sufficient; a live call is unnecessary.

## Recommended wiring order

1. `reference_stats` table + `agstats_loader.py` (StatCan WDS) → national/global
   numbers become sourced and dated.
2. OMAFRA county CSV loader → regional corn/soy go live (biggest analytical win).
3. FAO/USDA quarterly refresh → global ring of the sunburst becomes authoritative.

Each step removes one curated dict from the dashboard and replaces it with a
provenance-tagged, refreshable feed — without changing the UI.
