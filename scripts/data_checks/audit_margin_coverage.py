"""Print retrospective margin coverage of an explicitly selected modeling Universe as CSV."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import duckdb


def detail_inventory(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.glob("year=*/month=*/*.parquet")):
        with path.open("rb") as handle:
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def run(universe: Path, manifest_hash: str, calendar: Path, detail: Path) -> None:
    if hashlib.sha256((universe / "_manifest.json").read_bytes()).hexdigest() != manifest_hash:
        raise ValueError("modeling Universe manifest mismatch")
    fingerprint = detail_inventory(detail)
    result = []
    with duckdb.connect(config={"threads": 2, "memory_limit": "512MB"}) as db:
        for table, path in (("u", universe), ("c", calendar), ("d", detail)):
            db.read_parquet(
                str(path / "year=*/month=*/*.parquet"), hive_partitioning=True
            ).create_view(table)
        db.execute("""
            CREATE TEMP TABLE sessions AS SELECT cal_date, pretrade_date FROM c
            WHERE exchange='SSE' AND CAST(is_open AS INTEGER)=1
        """)
        if db.sql("SELECT count(*) != count(DISTINCT cal_date) FROM sessions").fetchone()[0]:
            raise ValueError("ambiguous open sessions")
        if db.sql("""
            SELECT EXISTS (
              SELECT 1 FROM (
                SELECT *, lag(cal_date) OVER (ORDER BY cal_date) AS last_open FROM sessions
              ) WHERE try_strptime(pretrade_date, '%Y%m%d') IS NULL OR pretrade_date >= cal_date
                 OR (last_open IS NOT NULL AND pretrade_date <> last_open)
            )
        """).fetchone()[0]:
            raise ValueError("inconsistent previous session in frozen calendar")
        if db.sql("""
            SELECT EXISTS (SELECT 1 FROM d GROUP BY trade_date, ts_code HAVING count(*)>1)
        """).fetchone()[0]:
            raise ValueError("ambiguous detail key")
        for (year,) in db.sql("SELECT DISTINCT year FROM u ORDER BY year").fetchall():
            db.execute("SET VARIABLE y = ?", [year])
            rows = db.sql("""
                WITH joined AS (
                  SELECT u.exchange, u.trade_date, u.ts_code, s.cal_date, s.pretrade_date,
                         same.ts_code IS NOT NULL same_hit, prev.ts_code IS NOT NULL lag_hit,
                         prev.rzmre, prev.rzche, prev.rzye, prev.rqye
                  FROM u LEFT JOIN sessions s ON u.trade_date=s.cal_date
                  LEFT JOIN d same ON same.trade_date=u.trade_date AND same.ts_code=u.ts_code
                    AND same.year=getvariable('y')
                  LEFT JOIN d prev ON prev.trade_date=s.pretrade_date AND prev.ts_code=u.ts_code
                    AND prev.year BETWEEN getvariable('y')-1 AND getvariable('y')
                  WHERE u.year=getvariable('y') AND u.in_model_universe
                ), daily AS (
                  SELECT exchange, trade_date, pretrade_date, count(*) n, sum(same_hit::INT) hits,
                         sum(lag_hit::INT) lag_hits, count(*) FILTER (WHERE rzmre IS NOT NULL
                           AND rzche IS NOT NULL) net, count(rzye) fin, count(rqye) short_bal,
                         count(*) FILTER (WHERE rqye=0) zeros, count(cal_date)=count(*) mapped,
                         count(DISTINCT ts_code)=count(*) uniq
                  FROM joined GROUP BY exchange, trade_date, pretrade_date
                ), changes AS (
                  SELECT *, CASE WHEN lag(trade_date) OVER w = pretrade_date
                            THEN 100 * (lag_hits/n - lag(lag_hits/n) OVER w) END AS change_pp
                  FROM daily WINDOW w AS (PARTITION BY exchange ORDER BY trade_date)
                )
                SELECT getvariable('y'), exchange, sum(n), sum(hits), sum(lag_hits), sum(net),
                       sum(fin), sum(short_bal), sum(zeros), round(100 * sum(lag_hits)/sum(n), 3),
                       first(trade_date ORDER BY change_pp, trade_date) FILTER (WHERE change_pp<0),
                       round(min(change_pp) FILTER (WHERE change_pp<0), 3),
                       bool_and(mapped), bool_and(uniq)
                FROM changes GROUP BY exchange ORDER BY exchange
            """).fetchall()
            for *metrics, valid_calendar, unique_keys in rows:
                if not valid_calendar or not unique_keys:
                    raise ValueError("unmapped signal session or duplicated modeling key")
                result.append(metrics)
    if detail_inventory(detail) != fingerprint:
        raise ValueError("margin partitions changed during diagnostic; discard results")
    print(f"detail_inventory_sha256={fingerprint}", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "year",
            "exchange",
            "model_keys",
            "same_day_rows",
            "prev_session_rows",
            "prev_net_buy_inputs",
            "prev_fin_balance",
            "prev_short_balance",
            "prev_short_zero",
            "prev_match_pct",
            "largest_within_year_drop_date",
            "largest_within_year_drop_pp",
        ]
    )
    writer.writerows(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--universe-manifest-sha256", required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--detail", type=Path, required=True)
    args = parser.parse_args()
    run(args.universe, args.universe_manifest_sha256, args.calendar, args.detail)
