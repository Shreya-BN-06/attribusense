import duckdb

def test_journeys():
    con = duckdb.connect("data/attribution.duckdb", read_only=True)
    users, conv = con.execute(
        "SELECT COUNT(*), SUM(converted::INT) FROM journeys").fetchone()
    assert users == 50_000
    assert conv == 4_573
    late = con.execute("""
        SELECT COUNT(*) FROM touchpoints t
        JOIN conversions c USING (user_id) WHERE t.ts > c.ts
    """).fetchone()[0]
    assert late == 0