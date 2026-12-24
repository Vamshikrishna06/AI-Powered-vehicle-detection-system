
from pathlib import Path
import xml.etree.ElementTree as ET


class DETRACXMLParser:

    def __init__(self, xml_path):
        self.xml_path = Path(xml_path)

        if not self.xml_path.is_file():
            raise FileNotFoundError(
                f"XML annotation file not found: {self.xml_path}"
            )

        self.tree = ET.parse(self.xml_path)
        self.root = self.tree.getroot()

        self.sequence_name = self.root.attrib.get(
            "name", self.xml_path.stem
        )

        self.frames = {}

        self._parse_frames()

    def _parse_frames(self):
        for frame_element in self.root.findall("frame"):

            frame_number = int(frame_element.attrib["num"])

            annotations = []

            target_list = frame_element.find("target_list")

            if target_list is None:
                self.frames[frame_number] = annotations
                continue

            for target in target_list.findall("target"):

                box = target.find("box")
                attribute = target.find("attribute")

                if box is None:
                    continue

                left = float(box.attrib["left"])
                top = float(box.attrib["top"])
                width = float(box.attrib["width"])
                height = float(box.attrib["height"])

                attributes = (
                    attribute.attrib if attribute is not None else {}
                )

                annotations.append({
                    "track_id": int(target.attrib["id"]),
                    "bbox": (
                        left,
                        top,
                        left + width,
                        top + height
                    ),
                    "vehicle_type": attributes.get(
                        "vehicle_type", "unknown"
                    ),
                    "orientation": float(
                        attributes.get("orientation", 0)
                    ),
                    "speed": float(
                        attributes.get("speed", 0)
                    ),
                    "truncation_ratio": float(
                        attributes.get("truncation_ratio", 0)
                    ),
                })

            self.frames[frame_number] = annotations

    def get_frame_annotations(self, frame_number):
        return self.frames.get(frame_number, [])

    def get_ignored_regions(self):
        ignored_region = self.root.find("ignored_region")

        if ignored_region is None:
            return []

        regions = []

        for box in ignored_region.findall("box"):

            left = float(box.attrib["left"])
            top = float(box.attrib["top"])
            width = float(box.attrib["width"])
            height = float(box.attrib["height"])

            regions.append((
                left,
                top,
                left + width,
                top + height
            ))

        return regions
