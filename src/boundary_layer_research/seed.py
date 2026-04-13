"""Extract wind farm + turbine seed data from Supabase for research context."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


@dataclass
class TurbineSpec:
    """Aggregated turbine specification from the turbine database."""
    turbine_type: str | None = None
    manufacturer: str | None = None
    rated_power_mw: float | None = None
    rotor_diameter_m: float | None = None
    hub_height_m: float | None = None
    count: int = 0
    commissioning_dates: list[str] = field(default_factory=list)


@dataclass
class TurbineSample:
    id: str
    turbine_type: str | None = None
    manufacturer: str | None = None
    rated_power_mw: float | None = None
    rotor_diameter_m: float | None = None
    hub_height_m: float | None = None
    commissioning_date: str | None = None


@dataclass
class ResearchSeed:
    id: str
    name: str
    status: str | None = None
    country: str | None = None
    total_capacity_mw: float | None = None
    turbine_count: int | None = None
    centroid_lng: float | None = None
    centroid_lat: float | None = None
    geometry_wkt: str | None = None
    created_at: str | None = None
    turbine_samples: list[TurbineSample] = field(default_factory=list)
    turbine_specs: list[TurbineSpec] = field(default_factory=list)
    turbine_db_name: str | None = None  # matched name from turbine database
    turbine_db_total: int = 0  # total rows found in turbine database

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "country": self.country,
            "total_capacity_mw": self.total_capacity_mw,
            "turbine_count": self.turbine_count,
            "centroid_lng": self.centroid_lng,
            "centroid_lat": self.centroid_lat,
            "geometry_wkt": self.geometry_wkt,
            "created_at": self.created_at,
            "turbine_database": self._turbine_db_dict(),
        }
        return d

    def _turbine_db_dict(self) -> dict | None:
        """Serialize turbine database info for prompt context."""
        if not self.turbine_specs:
            return None
        return {
            "matched_name": self.turbine_db_name,
            "total_turbines": self.turbine_db_total,
            "distinct_specs": [
                {
                    "turbine_type": s.turbine_type,
                    "manufacturer": s.manufacturer,
                    "rated_power_mw": s.rated_power_mw,
                    "rotor_diameter_m": s.rotor_diameter_m,
                    "hub_height_m": s.hub_height_m,
                    "count": s.count,
                    "commissioning_dates": s.commissioning_dates,
                }
                for s in self.turbine_specs
            ],
        }


def _get_connection_string() -> str:
    load_dotenv()
    for var in ("DATABASE_URL", "POSTGRES_URL", "DIRECT_URL"):
        val = os.environ.get(var)
        if val:
            return val
    raise RuntimeError(
        "No Postgres connection string found. "
        "Set DATABASE_URL, POSTGRES_URL, or DIRECT_URL in .env"
    )


def _connect():
    dsn = _get_connection_string()
    return psycopg2.connect(dsn)


def _table_names() -> tuple[str, str]:
    """Return (windfarm_table, turbine_table) from env or defaults."""
    load_dotenv()
    wf = os.environ.get("WINDFARM_TABLE", "windfarm_database")
    tb = os.environ.get("TURBINE_TABLE", "turbine_database")
    return wf, tb


def get_research_seed(wind_farm_id: int | str) -> ResearchSeed | None:
    """Fetch a single wind farm + turbine samples as a research seed."""
    wf_table, tb_table = _table_names()
    conn = _connect()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                f"""
                SELECT
                    id::text AS id,
                    name,
                    status,
                    country,
                    power_mw AS total_capacity_mw,
                    n_turbines AS turbine_count,
                    ST_X(ST_Centroid(ST_Force2D(geometry))) AS centroid_lng,
                    ST_Y(ST_Centroid(ST_Force2D(geometry))) AS centroid_lat,
                    ST_AsText(ST_Force2D(geometry)) AS geometry_wkt,
                    ingested_at::text AS created_at
                FROM public.{wf_table}
                WHERE id = %s::bigint
                LIMIT 1
                """,
                (str(wind_farm_id),),
            )
            row = cur.fetchone()
            if not row:
                return None

            seed = ResearchSeed(
                id=row["id"],
                name=row["name"],
                status=row.get("status"),
                country=row.get("country"),
                total_capacity_mw=_to_float(row.get("total_capacity_mw")),
                turbine_count=_to_int(row.get("turbine_count")),
                centroid_lng=_to_float(row.get("centroid_lng")),
                centroid_lat=_to_float(row.get("centroid_lat")),
                geometry_wkt=row.get("geometry_wkt"),
                created_at=row.get("created_at"),
            )

            # --- Fetch aggregated turbine specs from turbine_database ---
            seed.turbine_specs, seed.turbine_db_name, seed.turbine_db_total = \
                _fetch_turbine_specs(cur, tb_table, seed.name)
            if seed.turbine_specs:
                logger.info(
                    "Turbine DB match: '%s' → %d turbines, %d distinct spec(s)",
                    seed.turbine_db_name, seed.turbine_db_total, len(seed.turbine_specs),
                )
            else:
                logger.info("No turbine DB match for '%s'", seed.name)

            return seed
    finally:
        conn.close()


def list_wind_farm_ids(limit: int = 250, offset: int = 0) -> list[str]:
    """Return wind farm IDs for batch processing."""
    wf_table, _ = _table_names()
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id::text AS id
                FROM public.{wf_table}
                WHERE geometry IS NOT NULL
                ORDER BY id ASC
                LIMIT %s OFFSET %s
                """,
                (limit, offset),
            )
            return [row[0] for row in cur.fetchall()]
    finally:
        conn.close()


# Words to ignore when building fuzzy name variants
_NOISE_WORDS = {
    "offshore", "wind", "farm", "windfarm", "project", "phase", "osp",
    "array", "zone", "development", "extension", "i", "ii", "iii", "iv",
    "1", "2", "3", "4", "a", "b", "the",
}


def _name_variants(name: str) -> list[str]:
    """Generate ILIKE patterns for fuzzy wind-farm name matching.

    Returns candidates in order of specificity:
      1. Exact match
      2. Starts-with the full name (catches 'Seagreen' vs 'Seagreen Phase 1')
      3. Each significant word as a starts-with pattern
    """
    patterns: list[str] = [name]  # exact first

    # Strip parenthetical suffixes like "(Mona)" and trailing Roman numerals
    base = re.sub(r"\s*\(.*?\)", "", name).strip()
    if base != name:
        patterns.append(base)

    # Individual significant words, longest first
    words = [w for w in re.split(r"[\s\-/]+", base) if w.lower() not in _NOISE_WORDS and len(w) > 1]
    words.sort(key=len, reverse=True)
    for w in words:
        patterns.append(f"{w}%")

    return patterns


def _fetch_turbine_specs(
    cur,
    tb_table: str,
    wf_name: str,
) -> tuple[list[TurbineSpec], str | None, int]:
    """Fetch aggregated turbine specs matched by wind farm name.

    Tries progressively fuzzier name patterns until a match is found.
    Returns (specs, matched_name, total_count).
    """
    matched_name: str | None = None
    total_count = 0
    specs: list[TurbineSpec] = []

    for pattern in _name_variants(wf_name):
        cur.execute(
            f"SELECT DISTINCT wind_farm FROM public.{tb_table} WHERE wind_farm ILIKE %s LIMIT 5",
            (pattern,),
        )
        matches = [r["wind_farm"] for r in cur.fetchall()]
        if matches:
            # Prefer exact, then shortest name (most specific)
            matched_name = min(matches, key=len)
            break

    if not matched_name:
        return specs, None, 0

    # Total turbine count
    cur.execute(
        f"SELECT COUNT(*) FROM public.{tb_table} WHERE wind_farm = %s",
        (matched_name,),
    )
    total_count = cur.fetchone()["count"]

    # Aggregate by distinct spec
    cur.execute(
        f"""
        SELECT
            turbine_type,
            oem_manufacturer AS manufacturer,
            rated_power AS rated_power_mw,
            rotor_diameter AS rotor_diameter_m,
            hub_height AS hub_height_m,
            COUNT(*) AS cnt,
            ARRAY_AGG(DISTINCT commissioning_date::text ORDER BY commissioning_date::text)
                FILTER (WHERE commissioning_date IS NOT NULL) AS dates
        FROM public.{tb_table}
        WHERE wind_farm = %s
        GROUP BY turbine_type, oem_manufacturer, rated_power, rotor_diameter, hub_height
        ORDER BY cnt DESC
        """,
        (matched_name,),
    )
    for row in cur.fetchall():
        specs.append(TurbineSpec(
            turbine_type=row["turbine_type"],
            manufacturer=row["manufacturer"],
            rated_power_mw=_to_float(row["rated_power_mw"]),
            rotor_diameter_m=_to_float(row["rotor_diameter_m"]),
            hub_height_m=_to_float(row["hub_height_m"]),
            count=row["cnt"],
            commissioning_dates=row["dates"] or [],
        ))

    return specs, matched_name, total_count


def _to_float(v: object) -> float | None:
    if v is None:

        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _to_int(v: object) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
