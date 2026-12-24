
import csv
import json
import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_PATH = (
    PROJECT_ROOT / "outputs" / "traffic_analytics.db"
)

SCHEMA_PATH = (
    PROJECT_ROOT / "src" / "database" / "schema.sql"
)


def get_connection():

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            f"Database schema not found: {SCHEMA_PATH}"
        )

    with open(
        SCHEMA_PATH,
        "r",
        encoding="utf-8"
    ) as schema_file:

        schema = schema_file.read()

    with get_connection() as connection:
        connection.executescript(schema)


def import_csv_file(csv_path, record_type):

    csv_path = Path(csv_path)

    if not csv_path.exists():
        print(f"Skipping missing file: {csv_path}")
        return 0

    imported_rows = []

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        if not reader.fieldnames:
            print(f"Skipping empty CSV: {csv_path}")
            return 0

        for row in reader:

            sequence = (
                row.get("sequence")
                or csv_path.parent.name
                or None
            )

            frame_value = (
                row.get("frame_number")
                or row.get("frames")
                or row.get("frames_processed")
                or None
            )

            try:
                frame_number = (
                    int(float(frame_value))
                    if frame_value not in (None, "")
                    else None
                )
            except (ValueError, TypeError):
                frame_number = None

            imported_rows.append((
                "UA-DETRAC",
                record_type,
                sequence,
                frame_number,
                json.dumps(row, ensure_ascii=False)
            ))

    if not imported_rows:
        print(f"No records in: {csv_path}")
        return 0

    with get_connection() as connection:

        connection.executemany(
            """
            INSERT INTO analytics_records
            (
                dataset,
                record_type,
                sequence,
                frame_number,
                payload_json
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            imported_rows
        )

        connection.execute(
            """
            INSERT INTO import_batches
            (
                source_file,
                record_type,
                rows_imported
            )
            VALUES (?, ?, ?)
            """,
            (
                str(csv_path),
                record_type,
                len(imported_rows)
            )
        )

    print(
        f"Imported {len(imported_rows):,} rows "
        f"from {csv_path.name} [{record_type}]"
    )

    return len(imported_rows)


def get_records(record_type, sequence=None):

    query = """
        SELECT payload_json
        FROM analytics_records
        WHERE record_type = ?
    """

    parameters = [record_type]

    if sequence is not None:
        query += " AND sequence = ?"
        parameters.append(sequence)

    query += " ORDER BY id"

    with get_connection() as connection:

        rows = connection.execute(
            query,
            parameters
        ).fetchall()

    return [
        json.loads(row["payload_json"])
        for row in rows
    ]


def get_record_counts():

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT record_type, COUNT(*) AS total
            FROM analytics_records
            GROUP BY record_type
            ORDER BY record_type
            """
        ).fetchall()

    return {
        row["record_type"]: row["total"]
        for row in rows
    }


def clear_analytics_records():

    with get_connection() as connection:

        connection.execute(
            "DELETE FROM analytics_records"
        )

        connection.execute(
            "DELETE FROM import_batches"
        )
