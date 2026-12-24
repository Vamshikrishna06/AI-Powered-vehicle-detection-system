from pathlib import Path
from collections import Counter
import csv
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from ultralytics import YOLO


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_ROOT = ROOT / "data" / "raw" / "images"

XML_ROOT = (
    ROOT / "data" / "raw" / "annotations"
    / "DETRAC-Train-Annotations-XML"
    / "DETRAC-Train-Annotations-XML"
)

MODEL_PATH = ROOT / "yolov8n.pt"

OUTPUT_DIR = ROOT / "outputs" / "evaluation" / "classwise"

CONFIDENCE_FLOOR = 0.001
FIXED_CONFIDENCE = 0.35
IGNORE_IOU_THRESHOLD = 0.50

IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)

# COCO IDs:
# 2 = car
# 5 = bus
YOLO_CLASS_NAMES = {
    2: "car",
    5: "bus",
}

EVALUATION_CLASSES = ["car", "bus"]

# Only these XML categories are scored.
SUPPORTED_GT_CLASSES = {"car", "bus"}


# =========================================================
# BASIC HELPERS
# =========================================================

def local_name(tag):
    """Remove an optional XML namespace from a tag."""
    return tag.split("}")[-1].lower()


def frame_number_from_path(path):
    matches = re.findall(r"\d+", path.stem)

    if not matches:
        raise ValueError(
            f"Cannot extract frame number from {path.name}"
        )

    return int(matches[-1])


def xml_box_to_xyxy(box_element):
    """
    Convert DETRAC XML box:
    left, top, width, height

    to:
    x1, y1, x2, y2
    """

    left = float(box_element.attrib["left"])
    top = float(box_element.attrib["top"])
    width = float(box_element.attrib["width"])
    height = float(box_element.attrib["height"])

    return [
        left,
        top,
        left + width,
        top + height,
    ]


def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)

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


# =========================================================
# XML PARSING
# =========================================================

def parse_detrac_xml(xml_path):
    """
    Returns:
      frames:
        frame_number -> {
            "supported": [{"bbox": ..., "label": ...}],
            "unsupported": [bbox, ...]
        }

      ignored_regions:
        Sequence-level ignored-region boxes.
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    frames = {}
    ignored_regions = []

    # Sequence-level ignored regions.
    for element in root.iter():
        if local_name(element.tag) == "ignored_region":
            for child in element.iter():
                if local_name(child.tag) == "box":
                    ignored_regions.append(
                        xml_box_to_xyxy(child)
                    )

    # Parse individual frames.
    for frame_element in root.iter():
        if local_name(frame_element.tag) != "frame":
            continue

        number = frame_element.attrib.get("num")

        if number is None:
            continue

        frame_number = int(number)

        frame_data = {
            "supported": [],
            "unsupported": [],
        }

        for target in frame_element.iter():
            if local_name(target.tag) != "target":
                continue

            box_element = None
            attribute_element = None

            for child in target:
                if local_name(child.tag) == "box":
                    box_element = child
                elif local_name(child.tag) == "attribute":
                    attribute_element = child

            if box_element is None:
                continue

            if attribute_element is None:
                continue

            vehicle_type = attribute_element.attrib.get(
                "vehicle_type", "unknown"
            ).strip().lower()

            bbox = xml_box_to_xyxy(box_element)

            if vehicle_type in SUPPORTED_GT_CLASSES:
                frame_data["supported"].append({
                    "bbox": bbox,
                    "label": vehicle_type,
                })
            else:
                frame_data["unsupported"].append(bbox)

        frames[frame_number] = frame_data

    return frames, ignored_regions


# =========================================================
# YOLO PREDICTIONS
# =========================================================

def run_yolo_on_image(model, image):
    results = model.predict(
        source=image,
        conf=CONFIDENCE_FLOOR,
        classes=list(YOLO_CLASS_NAMES.keys()),
        verbose=False,
    )

    predictions = []

    if not results or results[0].boxes is None:
        return predictions

    boxes = results[0].boxes

    coordinates = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)

    for bbox, confidence, class_id in zip(
        coordinates, confidences, class_ids
    ):
        label = YOLO_CLASS_NAMES.get(class_id)

        if label is None:
            continue

        predictions.append({
            "bbox": bbox.tolist(),
            "confidence": float(confidence),
            "label": label,
        })

    return predictions


# =========================================================
# IGNORE REGION HANDLING
# =========================================================

def overlaps_neutral_region(
    prediction_box,
    ignored_regions,
    unsupported_gt_boxes,
    threshold=IGNORE_IOU_THRESHOLD,
):
    """
    A prediction is neutral if it sufficiently overlaps:
      - a sequence-level ignored region, or
      - an unsupported GT vehicle box (van/others).

    This prevents unsupported categories from being treated
    as scored positives or ordinary false positives.
    """

    neutral_boxes = ignored_regions + unsupported_gt_boxes

    for neutral_box in neutral_boxes:
        if calculate_iou(prediction_box, neutral_box) >= threshold:
            return True

    return False


# =========================================================
# CLASS-WISE AVERAGE PRECISION
# =========================================================
def calculate_ap(records, class_name, iou_threshold):
    """
    Confidence-ranked, one-to-one, class-aware AP.
    Unsupported GT and ignored-region detections are neutral.
    """

    record_lookup = {
        record["image_id"]: record
        for record in records
    }

    total_gt = sum(
        sum(
            1 for gt in record["supported"]
            if gt["label"] == class_name
        )
        for record in records
    )

    if total_gt == 0:
        return 0.0

    predictions = []

    for record in records:
        for prediction in record["predictions"]:
            if prediction["label"] == class_name:
                predictions.append({
                    **prediction,
                    "image_id": record["image_id"],
                })

    predictions.sort(
        key=lambda item: item["confidence"],
        reverse=True,
    )

    matched = {
        record["image_id"]: set()
        for record in records
    }

    true_positives = []
    false_positives = []

    for prediction in predictions:
        image_id = prediction["image_id"]
        record = record_lookup[image_id]

        gt_items = [
            gt for gt in record["supported"]
            if gt["label"] == class_name
        ]

        best_iou = 0.0
        best_index = -1

        for index, gt in enumerate(gt_items):
            if index in matched[image_id]:
                continue

            iou = calculate_iou(
                prediction["bbox"],
                gt["bbox"],
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index >= 0 and best_iou >= iou_threshold:
            matched[image_id].add(best_index)
            true_positives.append(1)
            false_positives.append(0)
            continue

        if overlaps_neutral_region(
            prediction["bbox"],
            record["ignored_regions"],
            record["unsupported"],
        ):
            continue

        true_positives.append(0)
        false_positives.append(1)

    if not true_positives:
        return 0.0

    tp = np.cumsum(true_positives)
    fp = np.cumsum(false_positives)

    recalls = tp / total_gt
    precisions = tp / np.maximum(tp + fp, 1e-12)

    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([1.0], precisions, [0.0]))

    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(
            precisions[index],
            precisions[index + 1],
        )

    recall_points = np.linspace(0.0, 1.0, 101)

    interpolated = []

    for recall_point in recall_points:
        eligible = precisions[recalls >= recall_point]

        interpolated.append(
            float(np.max(eligible))
            if len(eligible)
            else 0.0
        )

    return float(np.mean(interpolated))
# =========================================================
# FIXED-CONFIDENCE CLASS-AWARE METRICS
# =========================================================

def calculate_fixed_metrics(records):
    """
    Class-aware matching at confidence 0.35 and IoU 0.50.

    Also returns a confusion matrix with background:
      rows = actual class
      columns = predicted class
    """

    labels = ["car", "bus", "background"]

    confusion = {
        actual: {predicted: 0 for predicted in labels}
        for actual in labels
    }

    tp = Counter()
    fp = Counter()
    fn = Counter()

    for record in records:
        gt_items = record["supported"]

        predictions = [
            p for p in record["predictions"]
            if p["confidence"] >= FIXED_CONFIDENCE
        ]

        # Match all scored GT and predictions by highest IoU.
        candidate_matches = []

        for gt_index, gt in enumerate(gt_items):
            for pred_index, prediction in enumerate(predictions):
                iou = calculate_iou(
                    gt["bbox"],
                    prediction["bbox"],
                )

                if iou >= 0.50:
                    candidate_matches.append(
                        (iou, gt_index, pred_index)
                    )

        candidate_matches.sort(reverse=True)

        matched_gt = set()
        matched_predictions = set()

        for iou, gt_index, pred_index in candidate_matches:
            if gt_index in matched_gt:
                continue

            if pred_index in matched_predictions:
                continue

            matched_gt.add(gt_index)
            matched_predictions.add(pred_index)

            actual = gt_items[gt_index]["label"]
            predicted = predictions[pred_index]["label"]

            confusion[actual][predicted] += 1

            if actual == predicted:
                tp[actual] += 1
            else:
                fn[actual] += 1
                fp[predicted] += 1

        # Unmatched GT objects are false negatives.
        for index, gt in enumerate(gt_items):
            if index not in matched_gt:
                fn[gt["label"]] += 1
                confusion[gt["label"]]["background"] += 1

        # Unmatched detections in neutral regions are ignored.
        for index, prediction in enumerate(predictions):
            if index in matched_predictions:
                continue

            neutral = overlaps_neutral_region(
                prediction["bbox"],
                record["ignored_regions"],
                record["unsupported"],
            )

            if neutral:
                continue

            fp[prediction["label"]] += 1
            confusion["background"][prediction["label"]] += 1

    metrics = {}

    for class_name in EVALUATION_CLASSES:
        precision = (
            tp[class_name] / (tp[class_name] + fp[class_name])
            if tp[class_name] + fp[class_name] > 0
            else 0.0
        )

        recall = (
            tp[class_name] / (tp[class_name] + fn[class_name])
            if tp[class_name] + fn[class_name] > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        metrics[class_name] = {
            "TP": tp[class_name],
            "FP": fp[class_name],
            "FN": fn[class_name],
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        }

    return metrics, confusion


# =========================================================
# MAIN EVALUATION
# =========================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(IMAGE_ROOT)

    if not XML_ROOT.exists():
        raise FileNotFoundError(XML_ROOT)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    print("=" * 65)
    print("UA-DETRAC CLASS-AWARE EVALUATION")
    print("=" * 65)

    print("\nLoading YOLOv8 model...")
    model = YOLO(str(MODEL_PATH))

    sequence_dirs = sorted(
        path for path in IMAGE_ROOT.iterdir()
        if path.is_dir()
    )

    all_records = []
    sequence_records = {}

    category_counts = Counter()
    ignored_region_count = 0

    for sequence_dir in sequence_dirs:
        sequence_name = sequence_dir.name
        xml_path = XML_ROOT / f"{sequence_name}.xml"

        if not xml_path.exists():
            print(f"\nSkipping {sequence_name}: XML missing.")
            continue

        print(f"\nProcessing {sequence_name}...")

        frame_annotations, ignored_regions = parse_detrac_xml(
            xml_path
        )

        ignored_region_count += len(ignored_regions)

        image_paths = sorted(
            list(sequence_dir.glob("*.jpg"))
            + list(sequence_dir.glob("*.jpeg"))
            + list(sequence_dir.glob("*.png"))
        )

        sequence_records[sequence_name] = []

        for image_path in image_paths:
            frame_number = frame_number_from_path(image_path)

            annotation = frame_annotations.get(
                frame_number,
                {"supported": [], "unsupported": []},
            )

            for gt in annotation["supported"]:
                category_counts[gt["label"]] += 1

            for gt_box in annotation["unsupported"]:
                category_counts["excluded_gt"] += 1

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Warning: unreadable image {image_path}")
                continue

            predictions = run_yolo_on_image(model, image)

            record = {
                "image_id": (sequence_name, frame_number),
                "sequence": sequence_name,
                "supported": annotation["supported"],
                "unsupported": annotation["unsupported"],
                "ignored_regions": ignored_regions,
                "predictions": predictions,
            }

            all_records.append(record)
            sequence_records[sequence_name].append(record)

        print(
            f"  Frames processed: "
            f"{len(sequence_records[sequence_name])}"
        )

    if not all_records:
        raise RuntimeError("No frames were evaluated.")

    # -----------------------------------------------------
    # OVERALL CLASS-WISE AP
    # -----------------------------------------------------

    print("\nCalculating class-wise AP...")

    ap_by_class = {}

    for class_name in EVALUATION_CLASSES:
        ap_by_class[class_name] = {}

        for threshold in IOU_THRESHOLDS:
            ap = calculate_ap(
                all_records,
                class_name,
                float(threshold),
            )

            ap_by_class[class_name][float(threshold)] = ap

    class_map = {
        class_name: float(np.mean(list(values.values())))
        for class_name, values in ap_by_class.items()
    }

    overall_ap50 = float(np.mean([
        ap_by_class[name][0.5]
        for name in EVALUATION_CLASSES
    ]))

    overall_map = float(np.mean([
        class_map[name]
        for name in EVALUATION_CLASSES
    ]))

    # -----------------------------------------------------
    # PER-SEQUENCE AP
    # -----------------------------------------------------

    sequence_results = {}

    for sequence_name, records in sequence_records.items():
        sequence_results[sequence_name] = {}

        for class_name in EVALUATION_CLASSES:
            values = []

            for threshold in IOU_THRESHOLDS:
                values.append(
                    calculate_ap(
                        records,
                        class_name,
                        float(threshold),
                    )
                )

            sequence_results[sequence_name][class_name] = {
                "AP50": values[0],
                "mAP50_95": float(np.mean(values)),
            }

    # -----------------------------------------------------
    # FIXED THRESHOLD METRICS AND CONFUSION MATRIX
    # -----------------------------------------------------

    fixed_metrics, confusion = calculate_fixed_metrics(
        all_records
    )

    # -----------------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("OVERALL CLASS-WISE RESULTS")
    print("=" * 65)

    for class_name in EVALUATION_CLASSES:
        print(f"\n{class_name.upper()}")
        print(
            f"  AP@0.50:       "
            f"{ap_by_class[class_name][0.5]:.4f}"
        )
        print(
            f"  mAP@0.50:0.95: "
            f"{class_map[class_name]:.4f}"
        )

        for threshold, ap in ap_by_class[class_name].items():
            print(f"  IoU {threshold:.2f}: AP = {ap:.4f}")

    print("\n" + "=" * 65)
    print("OVERALL TWO-CLASS RESULTS")
    print("=" * 65)
    print(f"AP@0.50:       {overall_ap50:.4f}")
    print(f"mAP@0.50:0.95: {overall_map:.4f}")

    print("\n" + "=" * 65)
    print("FIXED-CONFIDENCE METRICS")
    print("=" * 65)

    for class_name, values in fixed_metrics.items():
        print(f"\n{class_name.upper()}")

        for key, value in values.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

    print("\n" + "=" * 65)
    print("CONFUSION MATRIX")
    print("=" * 65)

    print(
        f"{'Actual / Predicted':<22}"
        f"{'Car':>12}"
        f"{'Bus':>12}"
        f"{'Background':>15}"
    )

    for actual in ["car", "bus", "background"]:
        print(
            f"{actual:<22}"
            f"{confusion[actual]['car']:>12}"
            f"{confusion[actual]['bus']:>12}"
            f"{confusion[actual]['background']:>15}"
        )

    print("\n" + "=" * 65)
    print("PER-SEQUENCE CLASS-WISE RESULTS")
    print("=" * 65)

    for sequence_name, result in sequence_results.items():
        print(f"\n{sequence_name}")

        for class_name in EVALUATION_CLASSES:
            values = result[class_name]

            print(
                f"  {class_name}: "
                f"AP50={values['AP50']:.4f}, "
                f"mAP50:95={values['mAP50_95']:.4f}"
            )

    # -----------------------------------------------------
    # SAVE TEXT REPORT
    # -----------------------------------------------------

    report_path = OUTPUT_DIR / "classwise_evaluation_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("UA-DETRAC CLASS-AWARE EVALUATION\n")
        file.write("=" * 65 + "\n\n")

        file.write("Configuration\n")
        file.write(f"Model: {MODEL_PATH.name}\n")
        file.write(f"Frames: {len(all_records)}\n")
        file.write(f"Confidence floor for AP: {CONFIDENCE_FLOOR}\n")
        file.write(f"Fixed confidence: {FIXED_CONFIDENCE}\n")
        file.write("Fixed IoU: 0.50\n")
        file.write("Classes evaluated: car, bus\n")
        file.write("YOLO class IDs: car=2, bus=5\n")
        file.write("AP interpolation: 101-point\n")
        file.write("Matching: class-aware, one-to-one\n")
        file.write(
            "Neutral overlap threshold: "
            f"{IGNORE_IOU_THRESHOLD}\n\n"
        )

        file.write("Ground-truth category counts\n")
        for category, count in category_counts.items():
            file.write(f"{category}: {count}\n")

        file.write(
            f"Sequence-level ignored-region boxes: "
            f"{ignored_region_count}\n\n"
        )

        file.write("Overall results\n")
        file.write(f"AP@0.50: {overall_ap50:.6f}\n")
        file.write(f"mAP@0.50:0.95: {overall_map:.6f}\n\n")

        file.write("Class-wise AP results\n")

        for class_name in EVALUATION_CLASSES:
            file.write(f"\n{class_name.upper()}\n")
            file.write(
                f"AP@0.50: "
                f"{ap_by_class[class_name][0.5]:.6f}\n"
            )
            file.write(
                f"mAP@0.50:0.95: "
                f"{class_map[class_name]:.6f}\n"
            )

            for threshold, ap in ap_by_class[class_name].items():
                file.write(
                    f"IoU {threshold:.2f}: {ap:.6f}\n"
                )

        file.write("\nFixed-confidence metrics\n")

        for class_name, values in fixed_metrics.items():
            file.write(f"\n{class_name.upper()}\n")

            for key, value in values.items():
                file.write(f"{key}: {value}\n")

        file.write("\nConfusion matrix\n")
        file.write(
            "Rows=actual; columns=predicted; "
            "background represents unmatched objects.\n"
        )

        for actual in ["car", "bus", "background"]:
            file.write(
                actual + ": " +
                str(confusion[actual]) + "\n"
            )

        file.write("\nPer-sequence results\n")

        for sequence_name, result in sequence_results.items():
            file.write(f"\n{sequence_name}\n")

            for class_name in EVALUATION_CLASSES:
                values = result[class_name]

                file.write(
                    f"{class_name}: "
                    f"AP50={values['AP50']:.6f}, "
                    f"mAP50:95={values['mAP50_95']:.6f}\n"
                )

        file.write("\nEvaluation limitations\n")
        file.write(
            "- Only car and bus are scored as classes.\n"
        )
        file.write(
            "- Van and others GT boxes are excluded from the "
            "scored classes and used as neutral regions.\n"
        )
        file.write(
            "- YOLO motorcycle and truck predictions are not "
            "included in this two-class evaluation.\n"
        )
        file.write(
            "- Sequence-level ignored regions are applied to "
            "every frame in their sequence.\n"
        )
        file.write(
            "- Neutral handling uses IoU >= 0.50; this is an "
            "explicit project evaluation choice and should not "
            "be represented as the official benchmark protocol.\n"
        )
        file.write(
            "- This is not an official UA-DETRAC leaderboard score.\n"
        )

    # -----------------------------------------------------
    # SAVE CLASS-WISE CSV
    # -----------------------------------------------------

    ap_csv = OUTPUT_DIR / "classwise_ap.csv"

    with open(
        ap_csv, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "Class",
            "AP50",
            "mAP50_95",
        ])

        for class_name in EVALUATION_CLASSES:
            writer.writerow([
                class_name,
                ap_by_class[class_name][0.5],
                class_map[class_name],
            ])

        writer.writerow([
            "OVERALL",
            overall_ap50,
            overall_map,
        ])

    # -----------------------------------------------------
    # SAVE FIXED METRICS CSV
    # -----------------------------------------------------

    metrics_csv = OUTPUT_DIR / "classwise_metrics.csv"

    with open(
        metrics_csv, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "Class",
            "TP",
            "FP",
            "FN",
            "Precision",
            "Recall",
            "F1",
        ])

        for class_name, values in fixed_metrics.items():
            writer.writerow([
                class_name,
                values["TP"],
                values["FP"],
                values["FN"],
                values["Precision"],
                values["Recall"],
                values["F1"],
            ])

    # -----------------------------------------------------
    # SAVE CONFUSION MATRIX CSV
    # -----------------------------------------------------

    confusion_csv = OUTPUT_DIR / "confusion_matrix.csv"

    with open(
        confusion_csv, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        labels = ["car", "bus", "background"]

        writer.writerow(["Actual / Predicted"] + labels)

        for actual in labels:
            writer.writerow([
                actual
            ] + [
                confusion[actual][predicted]
                for predicted in labels
            ])

    # -----------------------------------------------------
    # SAVE PER-SEQUENCE CSV
    # -----------------------------------------------------

    sequence_csv = OUTPUT_DIR / "sequence_classwise_results.csv"

    with open(
        sequence_csv, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "Sequence",
            "Class",
            "AP50",
            "mAP50_95",
        ])

        for sequence_name, result in sequence_results.items():
            for class_name in EVALUATION_CLASSES:
                values = result[class_name]

                writer.writerow([
                    sequence_name,
                    class_name,
                    values["AP50"],
                    values["mAP50_95"],
                ])

    print("\n" + "=" * 65)
    print("CLASS-AWARE EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Report: {report_path}")
    print(f"AP CSV: {ap_csv}")
    print(f"Metrics CSV: {metrics_csv}")
    print(f"Confusion matrix: {confusion_csv}")
    print(f"Sequence CSV: {sequence_csv}")


if __name__ == "__main__":
    main()