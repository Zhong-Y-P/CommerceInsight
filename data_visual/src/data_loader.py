from pathlib import Path
import duckdb

def connect(mode='full'):
    c=duckdb.connect();c.execute("SET memory_limit='1GB';SET threads=2;SET temp_directory='outputs/tmp'")
    c.execute(f"create view events as select * from read_parquet('data/processed/{mode}/behavior_enriched.parquet')")
    return c
