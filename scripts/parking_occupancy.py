
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "images"
TRACKING_DIR = PROJECT_ROOT / "outputs" / "tracking"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "parking"

VIDEO_FPS = 20

# A vehicle must overlap at least this fraction of its
# bounding-box area with a parking-space polygon.
OCCUPANCY_OVERLAP_THRESHOLD = 0.20

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# PARKING SPACE SELECTION
# ============================================================

def select_parking_spaces(sequence_name, first_frame):

    spaces = []
    current_polygon = []

    display = first_frame.copy()

    window_name = f"Select Parking Spaces - {sequence_name}"

    instructions = [
        "LEFT CLICK: Add polygon point",
        "ENTER: Save current parking space",
        "U: Undo last point",
        "R: Reset current polygon",
        "N: Finish this sequence",
        "Draw only actual parking bays"
    ]

    def mouse_callback(event, x, y, flags, parameter):

        nonlocal current_polygon

        if event == cv2.EVENT_LBUTTONDOWN:
            current_polygon.append((x, y))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\nPARKING SPACE SELECTION")
    print("Draw each parking space as a polygon.")
    print("Press ENTER to save a space.")
    print("Press N when finished.")
    print("Press U to undo a point.")
    print("Press R to reset the current polygon.")

    while True:

        display = first_frame.copy()

        # Draw saved spaces.
        for index, polygon in enumerate(spaces):

            points = np.array(polygon, dtype=np.int32)

            cv2.polylines(
                display,
                [points],
                True,
                (0, 255, 0),
                2
            )

            center = np.mean(points, axis=0).astype(int)

            cv2.putText(
                display,
                f"Slot {index + 1}",
                tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

        # Draw current polygon.
        for point in current_polygon:
            cv2.circle(display, point, 5, (0, 0, 255), -1)

        if len(current_polygon) >= 2:

            points = np.array(
                current_polygon,
                dtype=np.int32
            )

            cv2.polylines(
                display,
                [points],
                False,
                (0, 0, 255),
                2
            )

        # Draw instructions.
        for index, instruction in enumerate(instructions):

            cv2.putText(
                display,
                instruction,
                (15, 25 + index * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2
            )

        cv2.imshow(window_name, display)

        key = cv2.waitKey(30) & 0xFF

        if key == 13:  # ENTER

            if len(current_polygon) >= 3:

                spaces.append(list(current_polygon))
                print(
                    f"Saved parking space {len(spaces)}"
                )

                current_polygon = []

            else:
                print("A parking space needs at least 3 points.")

        elif key == ord("u"):

            if current_polygon:
                current_polygon.pop()

        elif key == ord("r"):

            current_polygon = []

        elif key == ord("n"):

            if len(current_polygon) >= 3:
                print(
                    "Save the current polygon with ENTER first."
                )
                continue

            break

        elif key == 27:  # ESC

            spaces = []
            break

    cv2.destroyWindow(window_name)

    return spaces


# ============================================================
# TRACKING DATA
# ============================================================

def load_tracking_data(csv_path):

    rows_by_image = defaultdict(list)

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        required_columns = {
            "image_name",
            "track_id",
            "class_name",
            "x1",
            "y1",
            "x2",
            "y2"
        }

        missing = required_columns - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing tracking CSV columns: {sorted(missing)}"
            )

        for row in reader:

            if int(row["track_id"]) < 0:
                continue

            rows_by_image[row["image_name"]].append(row)

    return rows_by_image


# ============================================================
# OCCUPANCY DETECTION
# ============================================================

def calculate_overlap_ratio(
    bbox,
    polygon_mask,
    width,
    height
):

    x1, y1, x2, y2 = bbox

    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))

    if x2 <= x1 or y2 <= y1:
        return 0.0

    bbox_area = (x2 - x1) * (y2 - y1)

    overlap_area = cv2.countNonZero(
        polygon_mask[y1:y2, x1:x2]
    )

    return overlap_area / bbox_area if bbox_area else 0.0


def prepare_space_masks(spaces, width, height):

    masks = []

    for polygon in spaces:

        mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        points = np.array(
            polygon,
            dtype=np.int32
        )

        cv2.fillPoly(mask, [points], 255)

        masks.append(mask)

    return masks


def detect_occupied_spaces(
    rows,
    space_masks,
    width,
    height
):

    occupied = {
        index: []
        for index in range(len(space_masks))
    }

    detections = []

    for row in rows:

        bbox = (
            int(float(row["x1"])),
            int(float(row["y1"])),
            int(float(row["x2"])),
            int(float(row["y2"]))
        )

        track_id = int(row["track_id"])
        class_name = row["class_name"]

        detections.append({
            "bbox": bbox,
            "track_id": track_id,
            "class_name": class_name
        })

        for index, mask in enumerate(space_masks):

            overlap = calculate_overlap_ratio(
                bbox,
                mask,
                width,
                height
            )

            if overlap >= OCCUPANCY_OVERLAP_THRESHOLD:

                occupied[index].append(track_id)

    return occupied, detections


# ============================================================
# PROCESS ONE SEQUENCE
# ============================================================

def process_sequence(sequence_path):

    sequence_name = sequence_path.name

    print("\n" + "=" * 65)
    print(f"PARKING OCCUPANCY: {sequence_name}")
    print("=" * 65)

    tracking_csv = (
        TRACKING_DIR
        / sequence_name
        / f"{sequence_name}_tracks.csv"
    )

    if not tracking_csv.exists():
        print("Tracking CSV not found. Skipping.")
        return None

    image_files = sorted(
        [
            path
            for path in sequence_path.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )

    if not image_files:
        print("No images found. Skipping.")
        return None

    rows_by_image = load_tracking_data(tracking_csv)

    first_frame = cv2.imread(str(image_files[0]))

    if first_frame is None:
        print("Could not read first image.")
        return None

    height, width = first_frame.shape[:2]

    # User selects parking spaces for this camera view.
    spaces = select_parking_spaces(
        sequence_name,
        first_frame
    )

    if not spaces:

        print(
            "No parking spaces selected. "
            "Skipping occupancy evaluation for this sequence."
        )

        return None

    space_masks = prepare_space_masks(
        spaces,
        width,
        height
    )

    output_folder = OUTPUT_DIR / sequence_name
    output_folder.mkdir(parents=True, exist_ok=True)

    video_path = (
        output_folder
        / f"{sequence_name}_parking_occupancy.mp4"
    )

    frame_csv_path = (
        output_folder
        / "occupancy_frames.csv"
    )

    events_csv_path = (
        output_folder
        / "occupancy_events.csv"
    )

    video_writer = None

    frame_records = []
    event_records = []

    previous_status = {
        index: False
        for index in range(len(spaces))
    }

    occupancy_sum = 0
    maximum_occupied = 0
    processed_frames = 0

    for frame_number, image_path in enumerate(
        image_files,
        start=1
    ):

        frame = cv2.imread(str(image_path))

        if frame is None:
            continue

        current_height, current_width = frame.shape[:2]

        if (current_width, current_height) != (width, height):
            raise ValueError(
                "Frame dimensions changed within the sequence."
            )

        rows = rows_by_image.get(image_path.name, [])

        occupied, detections = detect_occupied_spaces(
            rows,
            space_masks,
            width,
            height
        )

        occupied_count = 0

        for index, polygon in enumerate(spaces):

            is_occupied = len(occupied[index]) > 0

            if is_occupied:
                occupied_count += 1

            color = (
                (0, 0, 255)
                if is_occupied
                else (0, 255, 0)
            )

            points = np.array(
                polygon,
                dtype=np.int32
            )

            cv2.polylines(
                frame,
                [points],
                True,
                color,
                3
            )

            center = np.mean(points, axis=0).astype(int)

            label = (
                f"Slot {index + 1}: "
                f"{'OCCUPIED' if is_occupied else 'VACANT'}"
            )

            cv2.putText(
                frame,
                label,
                tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2
            )

            if is_occupied != previous_status[index]:

                event_records.append({
                    "sequence": sequence_name,
                    "frame_number": frame_number,
                    "image_name": image_path.name,
                    "slot_id": index + 1,
                    "status": (
                        "OCCUPIED"
                        if is_occupied
                        else "VACANT"
                    ),
                    "vehicle_track_ids": ";".join(
                        map(str, sorted(set(occupied[index])))
                    )
                })

            previous_status[index] = is_occupied

            frame_records.append({
                "sequence": sequence_name,
                "frame_number": frame_number,
                "image_name": image_path.name,
                "slot_id": index + 1,
                "status": (
                    "OCCUPIED"
                    if is_occupied
                    else "VACANT"
                ),
                "vehicle_track_ids": ";".join(
                    map(str, sorted(set(occupied[index])))
                )
            })

        # Draw vehicle detections.
        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 200, 0),
                1
            )

            cv2.putText(
                frame,
                f"ID:{detection['track_id']} "
                f"{detection['class_name']}",
                (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 200, 0),
                1
            )

        occupancy_percentage = (
            occupied_count / len(spaces)
        ) * 100

        occupancy_sum += occupancy_percentage

        maximum_occupied = max(
            maximum_occupied,
            occupied_count
        )

        cv2.putText(
            frame,
            (
                f"Occupied: {occupied_count}/{len(spaces)} "
                f"({occupancy_percentage:.1f}%)"
            ),
            (20, height - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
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
                f"{processed_frames}/{len(image_files)} frames | "
                f"Occupied: {occupied_count}/{len(spaces)}"
            )

    if video_writer is not None:
        video_writer.release()

    # Save frame-wise occupancy records.
    frame_fields = [
        "sequence",
        "frame_number",
        "image_name",
        "slot_id",
        "status",
        "vehicle_track_ids"
    ]

    with open(
        frame_csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=frame_fields
        )

        writer.writeheader()
        writer.writerows(frame_records)

    # Save occupancy state changes.
    event_fields = [
        "sequence",
        "frame_number",
        "image_name",
        "slot_id",
        "status",
        "vehicle_track_ids"
    ]

    with open(
        events_csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=event_fields
        )

        writer.writeheader()
        writer.writerows(event_records)

    average_occupancy = (
        occupancy_sum / processed_frames
        if processed_frames else 0
    )

    summary = {
        "sequence": sequence_name,
        "frames_processed": processed_frames,
        "parking_spaces": len(spaces),
        "average_occupancy_percent": round(
            average_occupancy, 2
        ),
        "maximum_occupied_spaces": maximum_occupied,
        "occupancy_state_changes": len(event_records),
        "video": str(video_path),
        "frame_csv": str(frame_csv_path),
        "events_csv": str(events_csv_path)
    }

    print("\nSEQUENCE COMPLETED")
    print(f"Frames processed: {processed_frames}")
    print(f"Parking spaces: {len(spaces)}")
    print(
        f"Average occupancy: "
        f"{average_occupancy:.2f}%"
    )
    print(f"Maximum occupied spaces: {maximum_occupied}")
    print(f"Occupancy state changes: {len(event_records)}")
    print(f"Video: {video_path}")
    print(f"Frame CSV: {frame_csv_path}")

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nPARKING OCCUPANCY DETECTION SYSTEM")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Dataset image directory not found: {IMAGES_DIR}"
        )

    if not TRACKING_DIR.exists():
        raise FileNotFoundError(
            f"Tracking directory not found: {TRACKING_DIR}"
        )

    sequences = sorted(
        path
        for path in IMAGES_DIR.iterdir()
        if path.is_dir()
        and (TRACKING_DIR / path.name).exists()
    )

    print(f"Sequences found: {len(sequences)}")

    summaries = []

    for sequence_path in sequences:

        summary = process_sequence(sequence_path)

        if summary is not None:
            summaries.append(summary)

    summary_path = (
        OUTPUT_DIR / "parking_occupancy_summary.csv"
    )

    summary_fields = [
        "sequence",
        "frames_processed",
        "parking_spaces",
        "average_occupancy_percent",
        "maximum_occupied_spaces",
        "occupancy_state_changes",
        "video",
        "frame_csv",
        "events_csv"
    ]

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=summary_fields
        )

        writer.writeheader()
        writer.writerows(summaries)

    total_sequences = len(summaries)

    total_spaces = sum(
        item["parking_spaces"]
        for item in summaries
    )

    print("\n" + "=" * 65)
    print("PARKING OCCUPANCY PROCESSING COMPLETED")
    print("=" * 65)

    print(
        f"Sequences with parking spaces: "
        f"{total_sequences}"
    )

    print(f"Total configured parking spaces: {total_spaces}")

    print(f"Summary: {summary_path}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
