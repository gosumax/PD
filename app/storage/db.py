from pathlib import Path
import sqlite3

def connect(db_path: str = "data/parser_pd.sqlite") -> sqlite3.Connection:
    Path("data").mkdir(exist_ok=True)
    return sqlite3.connect(db_path)
