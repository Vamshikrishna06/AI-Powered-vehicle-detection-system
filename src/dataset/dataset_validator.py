from pathlib import Path
import xml.etree.ElementTree as ET


def validate_sequence(image_dir, xml_path):
    image_dir = Path(image_dir)
    xml_path = Path(xml_path)

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image folder not found: {image_dir}")

    if not xml_path.is_file():
        raise FileNotFoundError(f"XML file not found: {xml_path}")

    image_numbers = {
        int(path.stem.replace("img", ""))
        for path in image_dir.glob("img*.jpg")
    }

    root = ET.parse(xml_path).getroot()

    annotation_numbers = {
        int(frame.attrib["num"])
        for frame in root.findall("frame")
    }

    missing_images = sorted(annotation_numbers - image_numbers)
    missing_annotations = sorted(image_numbers - annotation_numbers)

    return {
        "image_count": len(image_numbers),
        "annotation_frame_count": len(annotation_numbers),
        "matched_frames": len(image_numbers & annotation_numbers),
        "missing_images": missing_images,
        "missing_annotations": missing_annotations,
        "valid": image_numbers == annotation_numbers,
    }