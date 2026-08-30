"""Store extracted metrics in SQLite."""

import sqlite3


CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS metrics (
    company                  TEXT    NOT NULL,
    year                     INTEGER NOT NULL,
    revenue                  INTEGER,
    cost_of_sales            INTEGER,
    gross_margin             INTEGER,
    operating_income         INTEGER,
    net_income               INTEGER,
    research_and_development INTEGER,
    eps_basic                REAL,
    eps_diluted              REAL,
    PRIMARY KEY (company, year)
)
"""


def get_connection(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row      # makes rows behave like dicts
    return conn


def create_table(conn):
    conn.execute(CREATE_TABLE)
    conn.commit()


def save_metrics(conn, company, year, metrics):
    """Insert one company-year, replacing it if already present."""
    data = metrics.model_dump()
    columns = ["company", "year"] + list(data)
    placeholders = ", ".join("?" * len(columns))
    values = [company, year] + list(data.values())

    conn.execute(
        f"INSERT OR REPLACE INTO metrics ({', '.join(columns)}) VALUES ({placeholders})",
        values,
    )
    conn.commit()


def get_all_metrics(conn):
    rows = conn.execute("SELECT * FROM metrics ORDER BY company, year").fetchall()
    return [dict(row) for row in rows]


