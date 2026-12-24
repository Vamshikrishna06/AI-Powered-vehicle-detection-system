
import json
from pathlib import Path

from src.database.repository import (
    initialize_database,
    import_csv_file,
    clear_analytics_records,
    DATABASE_PATH
)

from src.analytics.service import get_traffic_analytics


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = PROJECT_ROOT / "outputs"


def import_if_exists(path, record_type):

    if path.exists():
        return import_csv_file(path, record_type)

    print(f"NOT FOUND: {path}")
    return 0


def import_all_data():

    print("\nTRAFFIC ANALYTICS DATABASE BUILDER")
    print("=" * 65)

    initialize_database()

    # Reset previous imported data.
    clear_analytics_records()

    total_imported = 0

    # --------------------------------------------------------
    # TRACKING
    # --------------------------------------------------------

    print("\nIMPORTING TRACKING DATA")

    total_imported += import_if_exists(
        OUTPUTS / "tracking" / "tracking_summary.csv",
        "tracking_summary"
    )

    for csv_path in sorted(
        (OUTPUTS / "tracking").glob("*/ *_tracks.csv")
    ):
        total_imported += import_csv_file(
            csv_path,
            "tracking_details"
        )

    # Correct glob for sequence tracking files.
    for csv_path in sorted(
        (OUTPUTS / "tracking").glob("*/*_tracks.csv")
    ):
        total_imported += import_csv_file(
            csv_path,
            "tracking_details"
        )

    # --------------------------------------------------------
    # COUNTING
    # --------------------------------------------------------

    print("\nIMPORTING COUNTING DATA")

    total_imported += import_if_exists(
        OUTPUTS / "counting" / "counting_summary.csv",
        "counting_summary"
    )

    for csv_path in sorted(
        (OUTPUTS / "counting").glob("*/counting_events.csv")
    ):
        total_imported += import_csv_file(
            csv_path,
            "counting_events"
        )

    # --------------------------------------------------------
    # ENTRY / EXIT
    # --------------------------------------------------------

    print("\nIMPORTING ENTRY/EXIT DATA")

    total_imported += import_if_exists(
        OUTPUTS / "entry_exit" / "entry_exit_summary.csv",
        "entry_exit_summary"
    )

    for csv_path in sorted(
        (OUTPUTS / "entry_exit").glob("*/entry_exit_events.csv")
    ):
        total_imported += import_csv_file(
            csv_path,
            "entry_exit_events"
        )

    # --------------------------------------------------------
    # PARKING
    # --------------------------------------------------------

    print("\nIMPORTING PARKING DATA")

    total_imported += import_if_exists(
        OUTPUTS / "parking" / "parking_occupancy_summary.csv",
        "parking_summary"
    )

    for csv_path in sorted(
        (OUTPUTS / "parking").glob("*/occupancy_frames.csv")
    ):
        total_imported += import_csv_file(
            csv_path,
            "parking_frames"
        )

    for csv_path in sorted(
        (OUTPUTS / "parking").glob("*/occupancy_events.csv")
    ):
        total_imported += import_csv_file(
            csv_path,
            "parking_events"
        )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    print("\nIMPORTING EVALUATION DATA")

    evaluation_dir = OUTPUTS / "evaluation"

    total_imported += import_if_exists(
        evaluation_dir / "map_evaluation_summary.csv",
        "map_evaluation_summary"
    )

    classwise_dir = evaluation_dir / "classwise"

    evaluation_files = [
        ("classwise_ap.csv", "classwise_ap"),
        ("classwise_metrics.csv", "classwise_metrics"),
        ("confusion_matrix.csv", "confusion_matrix"),
        ("sequence_classwise_results.csv", "sequence_classwise")
    ]

    for filename, record_type in evaluation_files:

        total_imported += import_if_exists(
            classwise_dir / filename,
            record_type
        )

    print("\n" + "=" * 65)
    print(f"TOTAL DATABASE RECORDS IMPORTED: {total_imported:,}")
    print(f"DATABASE: {DATABASE_PATH}")
    print("=" * 65)


def generate_analytics_report():

    print("\nGENERATING CONSOLIDATED ANALYTICS")

    analytics = get_traffic_analytics()

    report_path = (
        OUTPUTS / "traffic_analytics_report.json"
    )

    OUTPUTS.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as report_file:

        json.dump(
            analytics,
            report_file,
            indent=4,
            ensure_ascii=False
        )

    print("\nTRAFFIC ANALYTICS SUMMARY")
    print("=" * 65)

    print("\nTRACKING")
    print(json.dumps(
        analytics["tracking"],
        indent=4
    ))

    print("\nVEHICLE COUNTING")
    print(json.dumps(
        analytics["counting"],
        indent=4
    ))

    print("\nENTRY / EXIT")
    print(json.dumps(
        analytics["entry_exit"],
        indent=4
    ))

    print("\nPARKING")
    print(json.dumps(
        analytics["parking"],
        indent=4
    ))

    print("\nEVALUATION")
    print(json.dumps(
        analytics["evaluation"],
        indent=4
    ))

    print("\nDATABASE RECORD COUNTS")
    print(json.dumps(
        analytics["database_record_counts"],
        indent=4
    ))

    print("\nREPORT GENERATED")
    print(report_path)


def main():

    import_all_data()
    generate_analytics_report()

    print("\nDATABASE BUILD COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
