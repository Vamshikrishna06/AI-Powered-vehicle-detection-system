
import csv
import re
from collections import defaultdict, Counter
from pathlib import Path

import cv2


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "images"

TRACKING_DIR = PROJECT_ROOT / "outputs" / "tracking"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "counting"

VIDEO_FPS = 20

# Horizontal counting line position.
# 0.50 means halfway down the video.
LINE_POSITION = 0.50

# Ignore crossings if consecutive observations are
# separated by more than this many frames.
MAX_FRAME_GAP = 10

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

VEHICLE_CLASSES = [
    "car",
    "bus",
    "motorcycle",
    "truck"
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def natural_sort_key(path):

    parts = re.split(r"(\d+)", path.name.lower())

    return [
        int(part) if part.isdigit() else part
        for part in parts
    ]


def get_images(sequence_name):

    folder = IMAGES_DIR / sequence_name

    if not folder.exists():
        raise FileNotFoundError(
            f"Image folder not found: {folder}"
        )

    images = [
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(images, key=natural_sort_key)


def load_tracking_csv(sequence_name):

    csv_path = (
        TRACKING_DIR
        / sequence_name
        / f"{sequence_name}_tracks.csv"
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Tracking CSV not found: {csv_path}"
        )

    frame_records = defaultdict(list)
    track_observations = defaultdict(list)

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            frame_number = int(row["frame_number"])
            track_id = int(row["track_id"])

            record = {
                "frame_number": frame_number,
                "image_name": row["image_name"],
                "track_id": track_id,
                "class_name": row["class_name"],
                "confidence": float(row["confidence"]),
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"])
            }

            frame_records[frame_number].append(record)

            if track_id >= 0:

                center_y = (
                    record["y1"] + record["y2"]
                ) / 2.0

                track_observations[track_id].append({
                    "frame_number": frame_number,
                    "center_y": center_y,
                    "class_name": record["class_name"]
                })

    return frame_records, track_observations


# ============================================================
# COUNT VEHICLE CROSSINGS
# ============================================================

def calculate_crossings(
    track_observations,
    line_y
):

    events = []

    counted_track_ids = set()

    for track_id, observations in track_observations.items():

        observations.sort(
            key=lambda item: item["frame_number"]
        )

        for index in range(1, len(observations)):

            previous = observations[index - 1]
            current = observations[index]

            previous_y = previous["center_y"]
            current_y = current["center_y"]

            previous_frame = previous["frame_number"]
            current_frame = current["frame_number"]

            frame_gap = current_frame - previous_frame

            if frame_gap <= 0:
                continue

            if frame_gap > MAX_FRAME_GAP:
                continue

            direction = None

            # Vehicle moves from above to below the line.

            if previous_y < line_y <= current_y:
                direction = "down"

            # Vehicle moves from below to above the line.

            elif previous_y > line_y >= current_y:
                direction = "up"

            if direction is None:
                continue

            # Count each tracking ID only once.

            if track_id in counted_track_ids:
                break

            counted_track_ids.add(track_id)

            events.append({
                "frame_number": current_frame,
                "track_id": track_id,
                "class_name": current["class_name"],
                "direction": direction
            })

            break

    events.sort(
        key=lambda event: event["frame_number"]
    )

    return events


# ============================================================
# GENERATE COUNTING VIDEO
# ============================================================

def create_counting_video(
    sequence_name,
    images,
    frame_records,
    events,
    line_y
):

    output_folder = OUTPUT_DIR / sequence_name
    output_folder.mkdir(parents=True, exist_ok=True)

    video_path = (
        output_folder
        / f"{sequence_name}_counted.mp4"
    )

    writer = None

    counts_by_class = Counter()
    counts_by_direction = Counter()

    events_by_frame = defaultdict(list)

    for event in events:
        events_by_frame[event["frame_number"]].append(event)

    for frame_number, image_path in enumerate(images, start=1):

        frame = cv2.imread(str(image_path))

        if frame is None:
            continue

        height, width = frame.shape[:2]

        if writer is None:

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                str(video_path),
                fourcc,
                VIDEO_FPS,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError(
                    f"Could not create video: {video_path}"
                )

        # Draw tracked vehicle boxes.

        for record in frame_records.get(frame_number, []):

            x1 = int(record["x1"])
            y1 = int(record["y1"])
            x2 = int(record["x2"])
            y2 = int(record["y2"])

            track_id = record["track_id"]
            class_name = record["class_name"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"{class_name} ID:{track_id}"

            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        # Update counts when a crossing event occurs.

        for event in events_by_frame.get(frame_number, []):

            counts_by_class[event["class_name"]] += 1

            counts_by_direction[event["direction"]] += 1

        # Draw the virtual counting line.

        cv2.line(
            frame,
            (0, line_y),
            (width, line_y),
            (0, 0, 255),
            3
        )

        cv2.putText(
            frame,
            "VEHICLE COUNTING LINE",
            (20, max(25, line_y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        # Draw live counting dashboard.

        total = sum(counts_by_class.values())

        dashboard = [
            f"TOTAL VEHICLES: {total}",
            f"DOWN: {counts_by_direction['down']}",
            f"UP: {counts_by_direction['up']}",
            f"CARS: {counts_by_class['car']}",
            f"BUSES: {counts_by_class['bus']}",
            f"MOTORCYCLES: {counts_by_class['motorcycle']}",
            f"TRUCKS: {counts_by_class['truck']}"
        ]

        for index, text in enumerate(dashboard):

            cv2.putText(
                frame,
                text,
                (20, 35 + index * 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

        writer.write(frame)

    if writer is not None:
        writer.release()

    return video_path


# ============================================================
# PROCESS ONE SEQUENCE
# ============================================================

def process_sequence(sequence_name):

    print("\n" + "=" * 65)
    print(f"COUNTING: {sequence_name}")
    print("=" * 65)

    images = get_images(sequence_name)

    frame_records, track_observations = load_tracking_csv(
        sequence_name
    )

    if not images:
        raise RuntimeError(
            f"No images found for {sequence_name}"
        )

    first_frame = cv2.imread(str(images[0]))

    if first_frame is None:
        raise RuntimeError(
            f"Could not read image: {images[0]}"
        )

    height, width = first_frame.shape[:2]

    line_y = int(height * LINE_POSITION)

    events = calculate_crossings(
        track_observations,
        line_y
    )

    output_folder = OUTPUT_DIR / sequence_name
    output_folder.mkdir(parents=True, exist_ok=True)

    events_csv = output_folder / "counting_events.csv"

    with open(
        events_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "frame_number",
                "track_id",
                "class_name",
                "direction"
            ]
        )

        writer.writeheader()
        writer.writerows(events)

    class_counts = Counter()
    direction_counts = Counter()

    for event in events:

        class_counts[event["class_name"]] += 1
        direction_counts[event["direction"]] += 1

    video_path = create_counting_video(
        sequence_name,
        images,
        frame_records,
        events,
        line_y
    )

    summary = {
        "sequence": sequence_name,
        "frames": len(images),
        "unique_tracks_observed": len(track_observations),
        "total_counted": len(events),
        "down": direction_counts["down"],
        "up": direction_counts["up"],
        "car": class_counts["car"],
        "bus": class_counts["bus"],
        "motorcycle": class_counts["motorcycle"],
        "truck": class_counts["truck"],
        "counting_video": str(video_path),
        "events_csv": str(events_csv)
    }

    print(f"Frames: {summary['frames']}")
    print(
        "Unique tracks observed: "
        f"{summary['unique_tracks_observed']}"
    )
    print(f"Total vehicles counted: {summary['total_counted']}")
    print(f"Downward crossings: {summary['down']}")
    print(f"Upward crossings: {summary['up']}")

    for class_name in VEHICLE_CLASSES:
        print(
            f"{class_name.capitalize()}: "
            f"{class_counts[class_name]}"
        )

    print(f"Video: {video_path}")
    print(f"Events CSV: {events_csv}")

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nVEHICLE COUNTING SYSTEM")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sequence_folders = sorted(
        [
            path for path in IMAGES_DIR.iterdir()
            if path.is_dir()
        ]
    )

    summaries = []

    for sequence_folder in sequence_folders:

        summary = process_sequence(
            sequence_folder.name
        )

        summaries.append(summary)

    summary_path = OUTPUT_DIR / "counting_summary.csv"

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summaries[0].keys())
        )

        writer.writeheader()
        writer.writerows(summaries)

    total_counted = sum(
        item["total_counted"] for item in summaries
    )

    print("\n" + "=" * 65)
    print("ALL-SEQUENCE VEHICLE COUNTING COMPLETED")
    print("=" * 65)

    print(f"Sequences processed: {len(summaries)}")
    print(f"Total crossing events: {total_counted}")
    print(f"Summary: {summary_path}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
