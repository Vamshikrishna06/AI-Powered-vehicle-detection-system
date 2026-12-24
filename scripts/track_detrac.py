
import csv
import re
from pathlib import Path

import cv2
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "images"

MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tracking"

CONFIDENCE = 0.35
IMAGE_SIZE = 640
VIDEO_FPS = 20

# COCO vehicle classes:
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

VEHICLE_CLASSES = [2, 3, 5, 7]

CLASS_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def natural_sort_key(path):
    parts = re.split(r"(\d+)", path.name.lower())

    return [
        int(part) if part.isdigit() else part
        for part in parts
    ]


def get_image_files(sequence_path):

    image_files = [
        path
        for path in sequence_path.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(image_files, key=natural_sort_key)


def get_sequence_folders():

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Images directory not found: {IMAGES_DIR}"
        )

    sequences = sorted(
        [
            path
            for path in IMAGES_DIR.iterdir()
            if path.is_dir()
        ]
    )

    if not sequences:
        raise RuntimeError(
            f"No sequence folders found in {IMAGES_DIR}"
        )

    return sequences


# ============================================================
# TRACKING
# ============================================================

def process_sequence(sequence_path):

    sequence_name = sequence_path.name

    print("\n" + "=" * 65)
    print(f"PROCESSING SEQUENCE: {sequence_name}")
    print("=" * 65)

    image_files = get_image_files(sequence_path)

    if not image_files:
        print("No images found. Skipping sequence.")
        return None

    sequence_output = OUTPUT_DIR / sequence_name
    sequence_output.mkdir(parents=True, exist_ok=True)

    video_path = sequence_output / f"{sequence_name}_tracked.mp4"
    csv_path = sequence_output / f"{sequence_name}_tracks.csv"

    # A fresh model instance resets tracker state
    # between sequences.

    model = YOLO(str(MODEL_PATH))

    video_writer = None

    unique_track_ids = set()
    detection_rows = 0
    processed_frames = 0

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "sequence",
            "frame_number",
            "image_name",
            "track_id",
            "class_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2"
        ])

        for frame_index, image_path in enumerate(image_files):

            frame = cv2.imread(str(image_path))

            if frame is None:
                print(f"Warning: Could not read {image_path.name}")
                continue

            # Run YOLO detection and ByteTrack tracking.

            results = model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                classes=VEHICLE_CLASSES,
                verbose=False
            )

            result = results[0]

            # Draw bounding boxes and tracking IDs.

            annotated_frame = result.plot()

            if video_writer is None:

                height, width = annotated_frame.shape[:2]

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

            video_writer.write(annotated_frame)

            # Extract tracking information.

            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:

                xyxy = boxes.xyxy.cpu().numpy()
                class_ids = boxes.cls.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()

                if boxes.id is not None:
                    track_ids = (
                        boxes.id.cpu().numpy().astype(int)
                    )
                else:
                    track_ids = [-1] * len(boxes)

                for box, class_id, confidence, track_id in zip(
                    xyxy,
                    class_ids,
                    confidences,
                    track_ids
                ):

                    x1, y1, x2, y2 = box.tolist()

                    class_name = CLASS_NAMES.get(
                        int(class_id),
                        "unknown"
                    )

                    if track_id >= 0:
                        unique_track_ids.add(int(track_id))

                    writer.writerow([
                        sequence_name,
                        frame_index + 1,
                        image_path.name,
                        int(track_id),
                        int(class_id),
                        class_name,
                        round(float(confidence), 4),
                        round(float(x1), 2),
                        round(float(y1), 2),
                        round(float(x2), 2),
                        round(float(y2), 2)
                    ])

                    detection_rows += 1

            processed_frames += 1

            if processed_frames % 100 == 0:
                print(
                    f"{sequence_name}: "
                    f"{processed_frames}/{len(image_files)} frames "
                    f"processed | "
                    f"Unique IDs: {len(unique_track_ids)}"
                )

    if video_writer is not None:
        video_writer.release()

    summary = {
        "sequence": sequence_name,
        "frames": processed_frames,
        "tracked_detections": detection_rows,
        "unique_track_ids": len(unique_track_ids),
        "video": str(video_path),
        "csv": str(csv_path)
    }

    print("\nSEQUENCE COMPLETED")
    print(f"Frames processed: {processed_frames}")
    print(f"Tracked detections: {detection_rows}")
    print(f"Unique tracking IDs: {len(unique_track_ids)}")
    print(f"Video: {video_path}")
    print(f"CSV: {csv_path}")

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nYOLOv8 + ByteTrack Vehicle Tracking")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}\n"
            "Make sure yolov8n.pt exists in the project root."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sequences = get_sequence_folders()

    print(f"\nDataset: {IMAGES_DIR}")
    print(f"Sequences found: {len(sequences)}")
    print(f"Confidence threshold: {CONFIDENCE}")
    print(f"Tracker: ByteTrack")

    summaries = []

    for sequence_path in sequences:

        summary = process_sequence(sequence_path)

        if summary is not None:
            summaries.append(summary)

    # Save overall tracking summary.

    summary_path = OUTPUT_DIR / "tracking_summary.csv"

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as summary_file:

        writer = csv.DictWriter(
            summary_file,
            fieldnames=[
                "sequence",
                "frames",
                "tracked_detections",
                "unique_track_ids",
                "video",
                "csv"
            ]
        )

        writer.writeheader()
        writer.writerows(summaries)

    print("\n" + "=" * 65)
    print("ALL-SEQUENCE TRACKING COMPLETED")
    print("=" * 65)

    total_frames = sum(item["frames"] for item in summaries)
    total_detections = sum(
        item["tracked_detections"] for item in summaries
    )

    print(f"Sequences processed: {len(summaries)}")
    print(f"Total frames: {total_frames}")
    print(f"Total tracked detections: {total_detections}")

    print(f"\nSummary: {summary_path}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
