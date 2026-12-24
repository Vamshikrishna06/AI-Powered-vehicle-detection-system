
from pathlib import Path
import cv2
from ultralytics import YOLO

IMAGE_ROOT = Path("data/raw/images")
OUTPUT_DIR = Path("outputs/yolo_predictions")

MODEL_NAME = "yolov8n.pt"
CONFIDENCE = 0.35

# COCO vehicle class IDs:
# car = 2, motorcycle = 3, bus = 5, truck = 7
VEHICLE_CLASSES = [2, 3, 5, 7]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading YOLOv8 model...")
    model = YOLO(MODEL_NAME)

    sequence = "MVI_20011"
    image_dir = IMAGE_ROOT / sequence

    image_paths = sorted(
        image_dir.glob("img*.jpg"),
        key=lambda path: int(path.stem.replace("img", ""))
    )

    # Test on three frames first
    selected_frames = {1, 100, 200}

    for image_path in image_paths:
        frame_number = int(image_path.stem.replace("img", ""))

        if frame_number not in selected_frames:
            continue

        frame = cv2.imread(str(image_path))

        if frame is None:
            print(f"Could not read: {image_path}")
            continue

        results = model.predict(
            source=frame,
            conf=CONFIDENCE,
            classes=VEHICLE_CLASSES,
            verbose=False
        )

        result = results[0]
        annotated_frame = result.plot()

        output_path = OUTPUT_DIR / (
            f"{sequence}_frame_{frame_number:05d}.jpg"
        )

        cv2.imwrite(str(output_path), annotated_frame)

        print(f"\nFrame: {frame_number}")
        print(f"Vehicles detected: {len(result.boxes)}")
        print(f"Saved: {output_path}")

    print("\nYOLO detection test completed.")


if __name__ == "__main__":
    main()
