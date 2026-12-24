from pathlib import Path
import cv2

from .xml_parser import DETRACXMLParser


class DETRACDataset:
    def __init__(self, image_root, annotation_root):
        self.image_root = Path(image_root)
        self.annotation_root = Path(annotation_root)

    def get_sequences(self):
        return sorted(
            folder.name
            for folder in self.image_root.iterdir()
            if folder.is_dir()
        )

    def load_sequence(self, sequence_name):
        image_dir = self.image_root / sequence_name
        xml_path = self.annotation_root / f"{sequence_name}.xml"

        if not image_dir.is_dir():
            raise FileNotFoundError(f"Image folder not found: {image_dir}")

        parser = DETRACXMLParser(xml_path)

        image_files = sorted(
            image_dir.glob("img*.jpg"),
            key=lambda path: int(path.stem.replace("img", ""))
        )

        for image_path in image_files:
            frame_number = int(image_path.stem.replace("img", ""))
            frame = cv2.imread(str(image_path))

            if frame is None:
                print(f"Warning: Could not read {image_path}")
                continue

            annotations = parser.get_frame_annotations(frame_number)

            yield {
                "sequence": sequence_name,
                "frame_number": frame_number,
                "image_path": str(image_path),
                "frame": frame,
                "annotations": annotations,
            }

    def sequence_summary(self, sequence_name):
        image_dir = self.image_root / sequence_name
        xml_path = self.annotation_root / f"{sequence_name}.xml"

        parser = DETRACXMLParser(xml_path)

        return {
            "sequence": sequence_name,
            "image_count": len(list(image_dir.glob("img*.jpg"))),
            "annotation_frame_count": len(parser.frames),
        }