from pathlib import Path
import cv2

from src.dataset import (
    DETRACDataset,
    validate_sequence,
    draw_annotations,
)

IMAGE_ROOT = Path("data/raw/images")

ANNOTATION_ROOT = Path(
    "data/raw/annotations/DETRAC-Train-Annotations-XML/"
    "DETRAC-Train-Annotations-XML"
)

OUTPUT_DIR = Path("outputs/dataset_preview")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = DETRACDataset(IMAGE_ROOT, ANNOTATION_ROOT)

    sequences = dataset.get_sequences()

    print("\nDATASET VALIDATION")
    print("=" * 50)

    for sequence in sequences:
        image_dir = IMAGE_ROOT / sequence
        xml_path = ANNOTATION_ROOT / f"{sequence}.xml"

        result = validate_sequence(image_dir, xml_path)

        status = "PASS" if result["valid"] else "FAIL"

        print(f"\n{sequence}: {status}")
        print(f"Images: {result['image_count']}")
        print(f"XML frames: {result['annotation_frame_count']}")
        print(f"Matched frames: {result['matched_frames']}")

        if not result["valid"]:
            print(f"Missing images: {result['missing_images'][:10]}")
            print(
                "Missing annotations:",
                result["missing_annotations"][:10]
            )

    print("\nGENERATING PREVIEW IMAGES")
    print("=" * 50)

    preview_sequence = "MVI_20011"
    preview_frames = {1, 100, 200}

    for item in dataset.load_sequence(preview_sequence):
        if item["frame_number"] not in preview_frames:
            continue

        annotated = draw_annotations(
            item["frame"],
            item["annotations"]
        )

        output_path = OUTPUT_DIR / (
            f"{preview_sequence}_frame_{item['frame_number']:05d}.jpg"
        )

        cv2.imwrite(str(output_path), annotated)

        print(f"Saved: {output_path}")

    print("\nDataset testing completed.")


if __name__ == "__main__":
    main()