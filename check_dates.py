import duckdb

print(duckdb.sql("""
    SELECT
        MIN(timestamp) AS start_date,
        MAX(timestamp) AS end_date,
        COUNT(DISTINCT CAST(timestamp AS DATE)) AS total_days
    FROM read_parquet(
        'data/processed/features/ais_features.parquet'
    )
""").df())