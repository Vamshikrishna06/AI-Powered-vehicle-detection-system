
import csv
from collections import defaultdict, Counter
from pathlib import Path

import cv2


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "images"
TRACKING_DIR = PROJECT_ROOT / "outputs" / "tracking"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "entry_exit"

VIDEO_FPS = 20

# Central monitoring region.
# Coordinates are percentages of frame width and height.
ROI_X_MIN = 0.15
ROI_Y_MIN = 0.15
ROI_X_MAX = 0.85
ROI_Y_MAX = 0.85

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def point_inside_roi(x, y, width, height):

    x_min = width * ROI_X_MIN
    y_min = height * ROI_Y_MIN
    x_max = width * ROI_X_MAX
    y_max = height * ROI_Y_MAX

    return (
        x_min <= x <= x_max
        and y_min <= y <= y_max
    )


def load_tracking_data(csv_path):

    rows_by_frame = defaultdict(list)

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        required_columns = {
            "frame_number",
            "image_name",
            "track_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2"
        }

        missing = required_columns - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Tracking CSV is missing columns: {sorted(missing)}"
            )

        for row in reader:

            track_id = int(row["track_id"])

            # Ignore detections without a valid tracking ID.
            if track_id < 0:
                continue

            frame_number = int(row["frame_number"])

            rows_by_frame[frame_number].append(row)

    return rows_by_frame


def generate_events(rows_by_frame, sequence_name):

    track_states = {}
    events = []

    for frame_number in sorted(rows_by_frame):

        for row in rows_by_frame[frame_number]:

            track_id = int(row["track_id"])

            x1 = float(row["x1"])
            y1 = float(row["y1"])
            x2 = float(row["x2"])
            y2 = float(row["y2"])

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # Image dimensions are obtained later from the image.
            # The normalized coordinates are stored temporarily.
            track_states.setdefault(track_id, {
                "previous_inside": None,
                "class_name": row["class_name"]
            })

    return track_states


# ============================================================
# PROCESS ONE SEQUENCE
# ============================================================

def process_sequence(sequence_name):

    print("\n" + "=" * 65)
    print(f"ENTRY/EXIT MONITORING: {sequence_name}")
    print("=" * 65)

    sequence_images = IMAGES_DIR / sequence_name
    tracking_csv = TRACKING_DIR / sequence_name / (
        f"{sequence_name}_tracks.csv"
    )

    if not sequence_images.exists():
        print(f"Image folder not found: {sequence_images}")
        return None

    if not tracking_csv.exists():
        print(f"Tracking CSV not found: {tracking_csv}")
        return None

    rows_by_frame = load_tracking_data(tracking_csv)

    if not rows_by_frame:
        print("No valid tracking records found.")
        return None

    output_folder = OUTPUT_DIR / sequence_name
    output_folder.mkdir(parents=True, exist_ok=True)

    video_path = output_folder / f"{sequence_name}_entry_exit.mp4"
    events_path = output_folder / "entry_exit_events.csv"

    track_states = {}
    events = []

    image_names = {}

    for frame_rows in rows_by_frame.values():
        for row in frame_rows:
            image_names[int(row["frame_number"])] = row["image_name"]

    video_writer = None
    processed_frames = 0

    for frame_number in sorted(image_names):

        image_name = image_names[frame_number]
        image_path = sequence_images / image_name

        frame = cv2.imread(str(image_path))

        if frame is None:
            print(f"Warning: Could not read {image_path}")
            continue

        height, width = frame.shape[:2]

        roi_x1 = int(width * ROI_X_MIN)
        roi_y1 = int(height * ROI_Y_MIN)
        roi_x2 = int(width * ROI_X_MAX)
        roi_y2 = int(height * ROI_Y_MAX)

        # Draw monitoring region.
        cv2.rectangle(
            frame,
            (roi_x1, roi_y1),
            (roi_x2, roi_y2),
            (255, 200, 0),
            2
        )

        cv2.putText(
            frame,
            "MONITORING REGION",
            (roi_x1 + 5, max(25, roi_y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 200, 0),
            2
        )

        frame_events = []

        for row in rows_by_frame.get(frame_number, []):

            track_id = int(row["track_id"])
            class_name = row["class_name"]
            confidence = float(row["confidence"])

            x1 = int(float(row["x1"]))
            y1 = int(float(row["y1"]))
            x2 = int(float(row["x2"]))
            y2 = int(float(row["y2"]))

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            inside = point_inside_roi(
                center_x,
                center_y,
                width,
                height
            )

            if track_id not in track_states:

                track_states[track_id] = {
                    "previous_inside": inside,
                    "class_name": class_name
                }

            else:

                previous_inside = track_states[track_id][
                    "previous_inside"
                ]

                event_type = None

                if previous_inside is False and inside is True:
                    event_type = "ENTRY"

                elif previous_inside is True and inside is False:
                    event_type = "EXIT"

                if event_type:

                    event = {
                        "sequence": sequence_name,
                        "frame_number": frame_number,
                        "image_name": image_name,
                        "track_id": track_id,
                        "class_name": class_name,
                        "event_type": event_type,
                        "confidence": round(confidence, 4),
                        "center_x": center_x,
                        "center_y": center_y
                    }

                    events.append(event)
                    frame_events.append(event)

                track_states[track_id]["previous_inside"] = inside
                track_states[track_id]["class_name"] = class_name

            # Draw vehicle bounding box.
            box_color = (0, 200, 0) if inside else (0, 165, 255)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                box_color,
                2
            )

            label = f"ID:{track_id} {class_name}"

            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2
            )

            cv2.circle(
                frame,
                (center_x, center_y),
                3,
                (255, 0, 255),
                -1
            )

        # Display events detected in the current frame.
        for index, event in enumerate(frame_events):

            message = (
                f"{event['event_type']}: "
                f"ID {event['track_id']} "
                f"{event['class_name']}"
            )

            cv2.putText(
                frame,
                message,
                (20, 35 + index * 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

        if video_writer is None:

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            video_writer = cv2.VideoWriter(
                str(video_path),
                fourcc,
                VIDEO_FPS,
                (width, height)
            )

            if not video_writer.isOpened():
                raise RuntimeError(
                    f"Could not create video: {video_path}"
                )

        video_writer.write(frame)
        processed_frames += 1

        if processed_frames % 100 == 0:
            print(
                f"{sequence_name}: "
                f"{processed_frames} frames processed | "
                f"Events: {len(events)}"
            )

    if video_writer is not None:
        video_writer.release()

    # Save event records.
    event_fields = [
        "sequence",
        "frame_number",
        "image_name",
        "track_id",
        "class_name",
        "event_type",
        "confidence",
        "center_x",
        "center_y"
    ]

    with open(
        events_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as event_file:

        writer = csv.DictWriter(
            event_file,
            fieldnames=event_fields
        )

        writer.writeheader()
        writer.writerows(events)

    event_counts = Counter(
        event["event_type"] for event in events
    )

    class_counts = Counter(
        event["class_name"] for event in events
    )

    summary = {
        "sequence": sequence_name,
        "frames_processed": processed_frames,
        "unique_tracks": len(track_states),
        "total_events": len(events),
        "entry_events": event_counts["ENTRY"],
        "exit_events": event_counts["EXIT"],
        "car_events": class_counts["car"],
        "bus_events": class_counts["bus"],
        "motorcycle_events": class_counts["motorcycle"],
        "truck_events": class_counts["truck"],
        "video": str(video_path),
        "events_csv": str(events_path)
    }

    print("\nSEQUENCE COMPLETED")
    print(f"Frames processed: {processed_frames}")
    print(f"Unique tracks: {summary['unique_tracks']}")
    print(f"Total events: {summary['total_events']}")
    print(f"Entry events: {summary['entry_events']}")
    print(f"Exit events: {summary['exit_events']}")
    print(f"Video: {video_path}")
    print(f"Events CSV: {events_path}")

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nVEHICLE ENTRY/EXIT MONITORING SYSTEM")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not TRACKING_DIR.exists():
        raise FileNotFoundError(
            f"Tracking output directory not found: {TRACKING_DIR}"
        )

    sequence_folders = sorted(
        path for path in TRACKING_DIR.iterdir()
        if path.is_dir()
    )

    if not sequence_folders:
        raise RuntimeError(
            "No tracking sequence folders found."
        )

    print(f"Sequences found: {len(sequence_folders)}")
    print(
        "ROI boundaries: "
        f"x={ROI_X_MIN:.0%}-{ROI_X_MAX:.0%}, "
        f"y={ROI_Y_MIN:.0%}-{ROI_Y_MAX:.0%}"
    )

    summaries = []

    for sequence_folder in sequence_folders:

        summary = process_sequence(sequence_folder.name)

        if summary is not None:
            summaries.append(summary)

    summary_path = OUTPUT_DIR / "entry_exit_summary.csv"

    summary_fields = [
        "sequence",
        "frames_processed",
        "unique_tracks",
        "total_events",
        "entry_events",
        "exit_events",
        "car_events",
        "bus_events",
        "motorcycle_events",
        "truck_events",
        "video",
        "events_csv"
    ]

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as summary_file:

        writer = csv.DictWriter(
            summary_file,
            fieldnames=summary_fields
        )

        writer.writeheader()
        writer.writerows(summaries)

    total_frames = sum(
        item["frames_processed"] for item in summaries
    )

    total_events = sum(
        item["total_events"] for item in summaries
    )

    total_entries = sum(
        item["entry_events"] for item in summaries
    )

    total_exits = sum(
        item["exit_events"] for item in summaries
    )

    print("\n" + "=" * 65)
    print("ALL-SEQUENCE ENTRY/EXIT MONITORING COMPLETED")
    print("=" * 65)

    print(f"Sequences processed: {len(summaries)}")
    print(f"Total frames: {total_frames}")
    print(f"Total events: {total_events}")
    print(f"Total entries: {total_entries}")
    print(f"Total exits: {total_exits}")
    print(f"Summary: {summary_path}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
