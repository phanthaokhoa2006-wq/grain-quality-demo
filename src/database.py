import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "grain_quality.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name TEXT NOT NULL,
    file_path TEXT NOT NULL UNIQUE,
    split_set TEXT CHECK(split_set IN ('train', 'test', 'demo')) NOT NULL,
    true_label TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS geometric_features (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL UNIQUE,
    area REAL NOT NULL,
    perimeter REAL NOT NULL,
    circularity REAL NOT NULL,
    aspect_ratio REAL NOT NULL,
    solidity REAL NOT NULL,
    FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER,
    file_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    confidence REAL NOT NULL,
    area REAL NOT NULL,
    perimeter REAL NOT NULL,
    circularity REAL NOT NULL,
    aspect_ratio REAL NOT NULL,
    solidity REAL NOT NULL,
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE SET NULL
);
"""

def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()

def upsert_image_and_features(
    conn: sqlite3.Connection,
    file_name: str,
    file_path: str,
    split_set: str,
    true_label: str | None,
    feats: dict[str, float],
) -> int:
    conn.execute(
        """
        INSERT INTO images (file_name, file_path, split_set, true_label)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(file_path) DO UPDATE SET
            split_set = excluded.split_set,
            true_label = COALESCE(excluded.true_label, images.true_label)
        """,
        (file_name, file_path, split_set, true_label),
    )
    row = conn.execute("SELECT id FROM images WHERE file_path = ?", (file_path,)).fetchone()
    image_id = int(row["id"])

    conn.execute(
        """
        INSERT INTO geometric_features (image_id, area, perimeter, circularity, aspect_ratio, solidity)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(image_id) DO UPDATE SET
            area = excluded.area,
            perimeter = excluded.perimeter,
            circularity = excluded.circularity,
            aspect_ratio = excluded.aspect_ratio,
            solidity = excluded.solidity
        """,
        (
            image_id,
            feats["area"],
            feats["perimeter"],
            feats["circularity"],
            feats["aspect_ratio"],
            feats["solidity"],
        ),
    )
    return image_id

def log_prediction(
    conn: sqlite3.Connection,
    image_id: int | None,
    file_name: str,
    model_name: str,
    predicted_label: str,
    confidence: float,
    feats: dict[str, float],
) -> None:
    conn.execute(
        """
        INSERT INTO predictions (
            image_id, file_name, model_name, predicted_label, confidence,
            area, perimeter, circularity, aspect_ratio, solidity
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            image_id,
            file_name,
            model_name,
            predicted_label,
            confidence,
            feats["area"],
            feats["perimeter"],
            feats["circularity"],
            feats["aspect_ratio"],
            feats["solidity"],
        ),
    )
    conn.commit()
