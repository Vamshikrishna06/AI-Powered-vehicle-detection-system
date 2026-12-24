from pathlib import Path
import re
import csv

import cv2
import numpy as np
from ultralytics import YOLO

from src.dataset.xml_parser import DETRACXMLParser


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_ROOT = PROJECT_ROOT / "data" / "raw" / "images"

ANNOTATION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "annotations"
    / "DETRAC-Train-Annotations-XML"
    / "DETRAC-Train-Annotations-XML"
)

MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation"

CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)

# COCO vehicle classes:
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
VEHICLE_CLASS_IDS = [2, 3, 5, 7]


# ---------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------

def get_frame_number(image_path):
    """
    Extract the frame number from filenames such as:
    img00001.jpg
    00001.jpg
    """

    matches = re.findall(r"\d+", image_path.stem)

    if not matches:
        raise ValueError(
            f"Could not extract frame number from {image_path.name}"
        )

    return int(matches[-1])


def get_annotation_bbox(annotation):
    """
    Read a bounding box from a DETRAC annotation.

    Supports common bbox representations:
    - bbox: (x1, y1, x2, y2)
    - box: (x1, y1, x2, y2)
    - left, top, width, height
    """

    if not isinstance(annotation, dict):
        raise TypeError(
            f"Unexpected annotation format: {type(annotation)}"
        )

    for key in ("bbox", "box", "bounding_box"):
        if key in annotation:
            box = annotation[key]

            if isinstance(box, dict):
                if all(k in box for k in ("x1", "y1", "x2", "y2")):
                    return [
                        float(box["x1"]),
                        float(box["y1"]),
                        float(box["x2"]),
                        float(box["y2"]),
                    ]

                if all(k in box for k in ("left", "top", "width", "height")):
                    left = float(box["left"])
                    top = float(box["top"])
                    width = float(box["width"])
                    height = float(box["height"])

                    return [
                        left,
                        top,
                        left + width,
                        top + height,
                    ]

            if len(box) == 4:
                return [float(value) for value in box]

    if all(
        key in annotation
        for key in ("left", "top", "width", "height")
    ):
        left = float(annotation["left"])
        top = float(annotation["top"])
        width = float(annotation["width"])
        height = float(annotation["height"])

        return [
            left,
            top,
            left + width,
            top + height,
        ]

    raise ValueError(
        f"Could not find a bounding box in annotation: {annotation}"
    )


def calculate_iou(box_a, box_b):
    """
    Calculate Intersection over Union between two boxes.
    Box format: [x1, y1, x2, y2]
    """

    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])

    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    intersection_width = max(0.0, x_right - x_left)
    intersection_height = max(0.0, y_bottom - y_top)

    intersection = intersection_width * intersection_height

    area_a = max(0.0, box_a[2] - box_a[0]) * max(
        0.0, box_a[3] - box_a[1]
    )

    area_b = max(0.0, box_b[2] - box_b[0]) * max(
        0.0, box_b[3] - box_b[1]
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ---------------------------------------------------------
# AVERAGE PRECISION
# ---------------------------------------------------------

def calculate_average_precision(
    predictions,
    ground_truth,
    iou_threshold,
):
    """
    Calculate class-agnostic AP using confidence-ranked
    predictions and one-to-one matching per image.

    AP is calculated using 101-point interpolation.
    """

    total_ground_truth = sum(
        len(boxes) for boxes in ground_truth.values()
    )

    if total_ground_truth == 0:
        return 0.0

    sorted_predictions = sorted(
        predictions,
        key=lambda item: item["confidence"],
        reverse=True,
    )

    matched_ground_truth = {
        image_id: set()
        for image_id in ground_truth
    }

    true_positives = []
    false_positives = []

    for prediction in sorted_predictions:
        image_id = prediction["image_id"]
        predicted_box = prediction["bbox"]

        image_ground_truth = ground_truth.get(image_id, [])

        best_iou = 0.0
        best_index = -1

        for index, gt_box in enumerate(image_ground_truth):
            if index in matched_ground_truth[image_id]:
                continue

            iou = calculate_iou(predicted_box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index >= 0 and best_iou >= iou_threshold:
            matched_ground_truth[image_id].add(best_index)
            true_positives.append(1)
            false_positives.append(0)
        else:
            true_positives.append(0)
            false_positives.append(1)

    tp = np.cumsum(true_positives)
    fp = np.cumsum(false_positives)

    recalls = tp / total_ground_truth
    precisions = tp / np.maximum(tp + fp, 1e-12)

    # Add endpoints.
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([1.0], precisions, [0.0]))

    # Precision envelope.
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(
            precisions[index],
            precisions[index + 1],
        )

    # 101-point interpolated AP.
    recall_points = np.linspace(0.0, 1.0, 101)

    interpolated_precisions = []

    for recall_point in recall_points:
        eligible = precisions[recalls >= recall_point]

        if len(eligible) == 0:
            interpolated_precisions.append(0.0)
        else:
            interpolated_precisions.append(np.max(eligible))

    return float(np.mean(interpolated_precisions))


# ---------------------------------------------------------
# FIXED-CONFIDENCE PRECISION, RECALL AND F1
# ---------------------------------------------------------

def calculate_fixed_threshold_metrics(
    image_records,
    confidence_threshold,
    iou_threshold=0.50,
):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for record in image_records:
        gt_boxes = record["ground_truth"]

        predictions = [
            prediction
            for prediction in record["predictions"]
            if prediction["confidence"] >= confidence_threshold
        ]

        predictions.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

        matched_gt = set()

        for prediction in predictions:
            best_iou = 0.0
            best_index = -1

            for index, gt_box in enumerate(gt_boxes):
                if index in matched_gt:
                    continue

                iou = calculate_iou(
                    prediction["bbox"],
                    gt_box,
                )

                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if best_index >= 0 and best_iou >= iou_threshold:
                matched_gt.add(best_index)
                total_tp += 1
            else:
                total_fp += 1

        total_fn += len(gt_boxes) - len(matched_gt)

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


# ---------------------------------------------------------
# LOAD DATASET AND RUN YOLO
# ---------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_ROOT}"
        )

    if not ANNOTATION_ROOT.exists():
        raise FileNotFoundError(
            f"Annotation directory not found: {ANNOTATION_ROOT}"
        )

    print("=" * 65)
    print("UA-DETRAC CLASS-AGNOSTIC mAP EVALUATION")
    print("=" * 65)

    print("\nLoading YOLO model...")
    model = YOLO(str(MODEL_PATH))

    sequence_dirs = sorted(
        path for path in IMAGE_ROOT.iterdir()
        if path.is_dir()
    )

    all_records = []
    sequence_records = {}

    for sequence_dir in sequence_dirs:
        sequence_name = sequence_dir.name

        annotation_file = (
            ANNOTATION_ROOT / f"{sequence_name}.xml"
        )

        if not annotation_file.exists():
            print(
                f"\nSkipping {sequence_name}: XML not found."
            )
            continue

        print(f"\nProcessing {sequence_name}...")

        parser = DETRACXMLParser(str(annotation_file))

        image_paths = sorted(
            list(sequence_dir.glob("*.jpg"))
            + list(sequence_dir.glob("*.png"))
            + list(sequence_dir.glob("*.jpeg"))
        )

        sequence_records[sequence_name] = []

        for image_path in image_paths:
            frame_number = get_frame_number(image_path)

            frame_annotations = parser.get_frame_annotations(
                frame_number
            )

            gt_boxes = [
                get_annotation_bbox(annotation)
                for annotation in frame_annotations
            ]

            image = cv2.imread(str(image_path))

            if image is None:
                print(
                    f"Warning: Could not read {image_path.name}"
                )
                continue

            results = model.predict(
                source=image,
                conf=0.001,
                classes=VEHICLE_CLASS_IDS,
                verbose=False,
            )

            image_predictions = []

            if results and results[0].boxes is not None:
                boxes = results[0].boxes

                xyxy = boxes.xyxy.cpu().numpy()
                confidences = boxes.conf.cpu().numpy()

                for box, confidence in zip(xyxy, confidences):
                    image_predictions.append({
                        "image_id": (
                            sequence_name,
                            frame_number,
                        ),
                        "bbox": box.tolist(),
                        "confidence": float(confidence),
                    })

            record = {
                "image_id": (
                    sequence_name,
                    frame_number,
                ),
                "sequence": sequence_name,
                "ground_truth": gt_boxes,
                "predictions": image_predictions,
            }

            all_records.append(record)
            sequence_records[sequence_name].append(record)

        print(
            f"  Frames processed: "
            f"{len(sequence_records[sequence_name])}"
        )

    if not all_records:
        raise RuntimeError(
            "No images were evaluated. Check dataset paths."
        )

    # -----------------------------------------------------
    # PREPARE GLOBAL PREDICTION AND GROUND-TRUTH LISTS
    # -----------------------------------------------------

    all_ground_truth = {}
    all_predictions = []

    for record in all_records:
        image_id = record["image_id"]

        all_ground_truth[image_id] = record["ground_truth"]

        all_predictions.extend(record["predictions"])

    # -----------------------------------------------------
    # OVERALL AP AND mAP
    # -----------------------------------------------------

    print("\nCalculating overall AP and mAP...")

    overall_ap_results = {}

    for threshold in IOU_THRESHOLDS:
        ap = calculate_average_precision(
            all_predictions,
            all_ground_truth,
            float(threshold),
        )

        overall_ap_results[float(threshold)] = ap

    ap50 = overall_ap_results[0.5]
    map_50_95 = float(np.mean(list(overall_ap_results.values())))

    # -----------------------------------------------------
    # PER-SEQUENCE AP AND mAP
    # -----------------------------------------------------

    sequence_results = {}

    for sequence_name, records in sequence_records.items():
        sequence_gt = {}
        sequence_predictions = []

        for record in records:
            image_id = record["image_id"]

            sequence_gt[image_id] = record["ground_truth"]
            sequence_predictions.extend(record["predictions"])

        sequence_aps = []

        for threshold in IOU_THRESHOLDS:
            ap = calculate_average_precision(
                sequence_predictions,
                sequence_gt,
                float(threshold),
            )

            sequence_aps.append(ap)

        sequence_results[sequence_name] = {
            "frames": len(records),
            "AP50": sequence_aps[0],
            "mAP50_95": float(np.mean(sequence_aps)),
        }

    # -----------------------------------------------------
    # FIXED-CONFIDENCE METRICS
    # -----------------------------------------------------

    fixed_metrics = calculate_fixed_threshold_metrics(
        all_records,
        CONFIDENCE_THRESHOLD,
        0.50,
    )

    # -----------------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("PER-SEQUENCE RESULTS")
    print("=" * 65)

    for sequence_name, result in sequence_results.items():
        print(f"\n{sequence_name}")
        print(f"  Frames:       {result['frames']}")
        print(f"  AP@0.50:      {result['AP50']:.4f}")
        print(f"  mAP@0.50:0.95:{result['mAP50_95']:.4f}")

    print("\n" + "=" * 65)
    print("OVERALL RESULTS")
    print("=" * 65)

    print(f"Total frames:       {len(all_records)}")
    print(f"Total GT boxes:     {sum(len(v) for v in all_ground_truth.values())}")
    print(f"Total predictions:  {len(all_predictions)}")

    print(f"\nAP@0.50:            {ap50:.4f} ({ap50 * 100:.2f}%)")
    print(
        f"mAP@0.50:0.95:      "
        f"{map_50_95:.4f} ({map_50_95 * 100:.2f}%)"
    )

    print("\nFixed-confidence metrics")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print(f"IoU threshold:         0.50")
    print(f"TP:                    {fixed_metrics['TP']}")
    print(f"FP:                    {fixed_metrics['FP']}")
    print(f"FN:                    {fixed_metrics['FN']}")
    print(f"Precision:             {fixed_metrics['Precision']:.4f}")
    print(f"Recall:                {fixed_metrics['Recall']:.4f}")
    print(f"F1-score:              {fixed_metrics['F1']:.4f}")

    print("\nAP at individual IoU thresholds")

    for threshold, ap in overall_ap_results.items():
        print(f"  IoU {threshold:.2f}: AP = {ap:.4f}")

    # -----------------------------------------------------
    # SAVE TEXT REPORT
    # -----------------------------------------------------

    report_path = OUTPUT_DIR / "map_evaluation_report.txt"

    with open(report_path, "w", encoding="utf-8") as report:
        report.write("UA-DETRAC CLASS-AGNOSTIC mAP EVALUATION\n")
        report.write("=" * 60 + "\n\n")

        report.write("Evaluation configuration\n")
        report.write(f"Model: {MODEL_PATH.name}\n")
        report.write(
            f"Confidence threshold for fixed metrics: "
            f"{CONFIDENCE_THRESHOLD}\n"
        )
        report.write("AP confidence floor: 0.001\n")
        report.write("Vehicle COCO class IDs: [2, 3, 5, 7]\n")
        report.write("Matching: class-agnostic, one-to-one IoU matching\n")
        report.write("AP interpolation: 101-point\n\n")

        report.write("Per-sequence results\n")
        report.write("-" * 60 + "\n")

        for sequence_name, result in sequence_results.items():
            report.write(f"\n{sequence_name}\n")
            report.write(f"Frames: {result['frames']}\n")
            report.write(f"AP@0.50: {result['AP50']:.4f}\n")
            report.write(
                f"mAP@0.50:0.95: {result['mAP50_95']:.4f}\n"
            )

        report.write("\nOverall results\n")
        report.write("-" * 60 + "\n")
        report.write(f"Total frames: {len(all_records)}\n")
        report.write(
            f"Total GT boxes: "
            f"{sum(len(v) for v in all_ground_truth.values())}\n"
        )
        report.write(
            f"Total predictions: {len(all_predictions)}\n"
        )
        report.write(f"AP@0.50: {ap50:.4f}\n")
        report.write(f"mAP@0.50:0.95: {map_50_95:.4f}\n\n")

        report.write("Fixed-confidence metrics\n")
        for key, value in fixed_metrics.items():
            if isinstance(value, float):
                report.write(f"{key}: {value:.4f}\n")
            else:
                report.write(f"{key}: {value}\n")

        report.write("\nAP at individual IoU thresholds\n")
        for threshold, ap in overall_ap_results.items():
            report.write(
                f"IoU {threshold:.2f}: AP {ap:.4f}\n"
            )

        report.write(
            "\nLimitations:\n"
            "- Class-agnostic matching; predicted and GT vehicle "
            "types are not compared.\n"
            "- DETRAC ignored regions are not excluded.\n"
            "- Only the image sequences present in data/raw/images "
            "are evaluated.\n"
            "- This is not an official UA-DETRAC benchmark score.\n"
        )

    # -----------------------------------------------------
    # SAVE CSV SUMMARY
    # -----------------------------------------------------

    csv_path = OUTPUT_DIR / "map_evaluation_summary.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.writer(csv_file)

        writer.writerow([
            "Sequence",
            "Frames",
            "AP50",
            "mAP50_95",
        ])

        for sequence_name, result in sequence_results.items():
            writer.writerow([
                sequence_name,
                result["frames"],
                result["AP50"],
                result["mAP50_95"],
            ])

        writer.writerow([
            "OVERALL",
            len(all_records),
            ap50,
            map_50_95,
        ])

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)
    print(f"Text report: {report_path}")
    print(f"CSV report:  {csv_path}")


if __name__ == "__main__":
    main()