import duckdb

con = duckdb.connect()
path = "data/ga4_sessions.csv"
print(con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{path}')").df())
print(con.execute(f"SELECT * FROM read_csv_auto('{path}') LIMIT 5").df().to_string())
print(con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{path}')").fetchone())