
CREATE TABLE IF NOT EXISTS analytics_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    record_type TEXT NOT NULL,
    sequence TEXT,
    frame_number INTEGER,
    payload_json TEXT NOT NULL,
    imported_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_analytics_type
ON analytics_records(record_type);

CREATE INDEX IF NOT EXISTS idx_analytics_sequence
ON analytics_records(sequence);

CREATE INDEX IF NOT EXISTS idx_analytics_frame
ON analytics_records(frame_number);

CREATE TABLE IF NOT EXISTS import_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL,
    record_type TEXT NOT NULL,
    rows_imported INTEGER NOT NULL,
    imported_at TEXT DEFAULT CURRENT_TIMESTAMP
);
