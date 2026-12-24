
from pathlib import Path
import cv2
from ultralytics import YOLO

from src.dataset import DETRACXMLParser

IMAGE_ROOT = Path("data/raw/images")

ANNOTATION_ROOT = Path(
    "data/raw/annotations/DETRAC-Train-Annotations-XML/"
    "DETRAC-Train-Annotations-XML"
)

OUTPUT_DIR = Path("outputs/evaluation")

MODEL_NAME = "yolov8n.pt"
CONFIDENCE = 0.35
IOU_THRESHOLD = 0.5

VEHICLE_CLASSES = [2, 3, 5, 7]


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def evaluate_frame(predictions, ground_truth):
    matched_gt = set()
    tp = 0
    fp = 0

    for prediction in predictions:
        best_iou = 0
        best_index = None

        for index, actual in enumerate(ground_truth):
            if index in matched_gt:
                continue

            iou = calculate_iou(
                prediction["bbox"],
                actual["bbox"]
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_iou >= IOU_THRESHOLD:
            tp += 1
            matched_gt.add(best_index)
        else:
            fp += 1

    fn = len(ground_truth) - len(matched_gt)

    return tp, fp, fn


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading YOLOv8 model...")
    model = YOLO(MODEL_NAME)

    sequences = sorted(
        folder.name
        for folder in IMAGE_ROOT.iterdir()
        if folder.is_dir()
    )

    grand_tp = 0
    grand_fp = 0
    grand_fn = 0
    grand_frames = 0

    print("\nALL-SEQUENCE EVALUATION")
    print("=" * 55)

    for sequence in sequences:
        print(f"\nEvaluating {sequence}...")

        image_dir = IMAGE_ROOT / sequence
        xml_path = ANNOTATION_ROOT / f"{sequence}.xml"

        if not xml_path.is_file():
            print(f"XML not found for {sequence}. Skipping.")
            continue

        parser = DETRACXMLParser(xml_path)

        image_paths = sorted(
            image_dir.glob("img*.jpg"),
            key=lambda path: int(path.stem.replace("img", ""))
        )

        seq_tp = 0
        seq_fp = 0
        seq_fn = 0
        seq_frames = 0

        for image_path in image_paths:
            frame_number = int(
                image_path.stem.replace("img", "")
            )

            frame = cv2.imread(str(image_path))

            if frame is None:
                continue

            results = model.predict(
                frame,
                conf=CONFIDENCE,
                classes=VEHICLE_CLASSES,
                verbose=False
            )

            predictions = []

            for box in results[0].boxes:
                predictions.append({
                    "bbox": tuple(
                        map(float, box.xyxy[0].tolist())
                    )
                })

            ground_truth = parser.get_frame_annotations(
                frame_number
            )

            tp, fp, fn = evaluate_frame(
                predictions,
                ground_truth
            )

            seq_tp += tp
            seq_fp += fp
            seq_fn += fn
            seq_frames += 1

            if seq_frames % 100 == 0:
                print(
                    f"{sequence}: "
                    f"{seq_frames}/{len(image_paths)} frames processed"
                )

        grand_tp += seq_tp
        grand_fp += seq_fp
        grand_fn += seq_fn
        grand_frames += seq_frames

        seq_precision = (
            seq_tp / (seq_tp + seq_fp)
            if seq_tp + seq_fp else 0
        )

        seq_recall = (
            seq_tp / (seq_tp + seq_fn)
            if seq_tp + seq_fn else 0
        )

        seq_f1 = (
            2 * seq_precision * seq_recall /
            (seq_precision + seq_recall)
            if seq_precision + seq_recall else 0
        )

        print(f"\n{sequence} RESULTS")
        print(f"Frames: {seq_frames}")
        print(f"TP: {seq_tp}")
        print(f"FP: {seq_fp}")
        print(f"FN: {seq_fn}")
        print(f"Precision: {seq_precision:.4f}")
        print(f"Recall: {seq_recall:.4f}")
        print(f"F1-score: {seq_f1:.4f}")

    precision = (
        grand_tp / (grand_tp + grand_fp)
        if grand_tp + grand_fp else 0
    )

    recall = (
        grand_tp / (grand_tp + grand_fn)
        if grand_tp + grand_fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    report = [
        "UA-DETRAC YOLOv8 Evaluation",
        "=" * 45,
        f"Total frames: {grand_frames}",
        f"True Positives: {grand_tp}",
        f"False Positives: {grand_fp}",
        f"False Negatives: {grand_fn}",
        f"Precision: {precision:.4f}",
        f"Recall: {recall:.4f}",
        f"F1-score: {f1:.4f}",
        f"IoU threshold: {IOU_THRESHOLD}",
        f"Confidence threshold: {CONFIDENCE}",
    ]

    print("\nFINAL RESULTS")
    print("\n".join(report))

    report_path = OUTPUT_DIR / "evaluation_report.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
