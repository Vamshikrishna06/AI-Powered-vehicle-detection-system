
from collections import Counter

from src.database.repository import (
    get_records,
    get_record_counts
)


def safe_int(value):
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return 0


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0


def get_sequence_overview():

    records = get_records("counting_summary")

    return [
        {
            "sequence": row.get("sequence"),
            "frames": safe_int(row.get("frames")),
            "vehicles_counted": safe_int(
                row.get("total_counted")
            ),
            "down": safe_int(row.get("down")),
            "up": safe_int(row.get("up")),
            "cars": safe_int(row.get("car")),
            "buses": safe_int(row.get("bus")),
            "motorcycles": safe_int(
                row.get("motorcycle")
            ),
            "trucks": safe_int(row.get("truck"))
        }
        for row in records
    ]


def get_vehicle_class_distribution():

    records = get_records("counting_summary")

    totals = Counter()

    for row in records:

        for vehicle_class in (
            "car",
            "bus",
            "motorcycle",
            "truck"
        ):

            totals[vehicle_class] += safe_int(
                row.get(vehicle_class)
            )

    return dict(totals)


def get_tracking_statistics():

    records = get_records("tracking_summary")

    return {
        "sequences": len(records),
        "total_frames": sum(
            safe_int(row.get("frames"))
            for row in records
        ),
        "total_tracked_detections": sum(
            safe_int(row.get("tracked_detections"))
            for row in records
        ),
        "total_unique_track_ids_observed": sum(
            safe_int(row.get("unique_track_ids"))
            for row in records
        )
    }


def get_counting_statistics():

    records = get_records("counting_summary")

    return {
        "sequences": len(records),
        "total_vehicles_counted": sum(
            safe_int(row.get("total_counted"))
            for row in records
        ),
        "downward": sum(
            safe_int(row.get("down"))
            for row in records
        ),
        "upward": sum(
            safe_int(row.get("up"))
            for row in records
        ),
        "vehicle_classes": get_vehicle_class_distribution()
    }


def get_entry_exit_statistics():

    records = get_records("entry_exit_summary")

    return {
        "sequences": len(records),
        "total_events": sum(
            safe_int(row.get("total_events"))
            for row in records
        ),
        "entries": sum(
            safe_int(row.get("entry_events"))
            for row in records
        ),
        "exits": sum(
            safe_int(row.get("exit_events"))
            for row in records
        ),
        "car_events": sum(
            safe_int(row.get("car_events"))
            for row in records
        ),
        "bus_events": sum(
            safe_int(row.get("bus_events"))
            for row in records
        ),
        "motorcycle_events": sum(
            safe_int(row.get("motorcycle_events"))
            for row in records
        ),
        "truck_events": sum(
            safe_int(row.get("truck_events"))
            for row in records
        )
    }


def get_parking_statistics():

    records = get_records("parking_summary")

    if not records:
        return {
            "sequences": 0,
            "configured_spaces": 0,
            "average_occupancy_percent": 0.0,
            "maximum_occupied_spaces": 0
        }

    total_spaces = sum(
        safe_int(row.get("parking_spaces"))
        for row in records
    )

    # Weighted by configured spaces. This is a summary of
    # the configured polygons, not a verified real-world
    # parking-lot occupancy measurement.
    weighted_occupancy = sum(
        safe_float(row.get("average_occupancy_percent"))
        * safe_int(row.get("parking_spaces"))
        for row in records
    )

    average_occupancy = (
        weighted_occupancy / total_spaces
        if total_spaces else 0.0
    )

    return {
        "sequences": len(records),
        "configured_spaces": total_spaces,
        "average_occupancy_percent": round(
            average_occupancy, 2
        ),
        "maximum_occupied_spaces": max(
            safe_int(row.get("maximum_occupied_spaces"))
            for row in records
        )
    }


def get_evaluation_statistics():

    map_records = get_records("map_evaluation_summary")
    class_records = get_records("classwise_ap")
    metric_records = get_records("classwise_metrics")

    return {
        "map_by_sequence": [
            {
                "sequence": row.get("Sequence"),
                "AP50": safe_float(row.get("AP50")),
                "mAP50_95": safe_float(
                    row.get("mAP50_95")
                )
            }
            for row in map_records
        ],
        "classwise_ap": [
            {
                "class": row.get("Class"),
                "AP50": safe_float(row.get("AP50")),
                "mAP50_95": safe_float(
                    row.get("mAP50_95")
                )
            }
            for row in class_records
        ],
        "classwise_metrics": [
            {
                "class": row.get("Class"),
                "TP": safe_int(row.get("TP")),
                "FP": safe_int(row.get("FP")),
                "FN": safe_int(row.get("FN")),
                "precision": safe_float(
                    row.get("Precision")
                ),
                "recall": safe_float(row.get("Recall")),
                "F1": safe_float(row.get("F1"))
            }
            for row in metric_records
        ]
    }


def get_traffic_analytics():

    return {
        "project": "AI-Powered Vehicle Detection, "
                   "Tracking and Conversational Traffic Analytics",
        "dataset": "UA-DETRAC",
        "sequence_overview": get_sequence_overview(),
        "vehicle_distribution": get_vehicle_class_distribution(),
        "tracking": get_tracking_statistics(),
        "counting": get_counting_statistics(),
        "entry_exit": get_entry_exit_statistics(),
        "parking": get_parking_statistics(),
        "evaluation": get_evaluation_statistics(),
        "database_record_counts": get_record_counts()
    }
