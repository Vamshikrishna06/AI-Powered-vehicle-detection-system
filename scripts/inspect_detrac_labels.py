from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "annotations"
    / "DETRAC-Train-Annotations-XML"
    / "DETRAC-Train-Annotations-XML"
)


def main():
    if not ANNOTATION_ROOT.exists():
        raise FileNotFoundError(
            f"Annotation directory not found: {ANNOTATION_ROOT}"
        )

    xml_files = sorted(ANNOTATION_ROOT.glob("*.xml"))

    if not xml_files:
        raise FileNotFoundError(
            f"No XML files found in: {ANNOTATION_ROOT}"
        )

    vehicle_types = Counter()
    target_attribute_names = Counter()
    ignored_tags = Counter()
    ignored_examples = defaultdict(list)

    total_targets = 0

    for xml_file in xml_files:
        print(f"Inspecting: {xml_file.name}")

        tree = ET.parse(xml_file)
        root = tree.getroot()

        for target in root.iter():
            if target.tag.lower().endswith("target"):
                total_targets += 1

                attributes = target.find("attribute")

                if attributes is not None:
                    for key, value in attributes.attrib.items():
                        target_attribute_names[key] += 1

                    vehicle_type = attributes.attrib.get(
                        "vehicle_type",
                        "MISSING"
                    )

                    vehicle_types[vehicle_type] += 1

            tag_lower = target.tag.lower()

            if "ignore" in tag_lower:
                ignored_tags[target.tag] += 1

                if len(ignored_examples[target.tag]) < 3:
                    ignored_examples[target.tag].append(
                        ET.tostring(
                            target,
                            encoding="unicode"
                        )[:1000]
                    )

    print("\n" + "=" * 60)
    print("UA-DETRAC XML LABEL INSPECTION")
    print("=" * 60)

    print(f"\nXML files inspected: {len(xml_files)}")
    print(f"Total target elements: {total_targets}")

    print("\nVehicle types:")
    for vehicle_type, count in vehicle_types.most_common():
        print(f"  {vehicle_type}: {count}")

    print("\nTarget attribute names:")
    for name, count in target_attribute_names.most_common():
        print(f"  {name}: {count}")

    print("\nIgnored-region-related XML tags:")
    if ignored_tags:
        for tag, count in ignored_tags.items():
            print(f"\n  Tag: {tag}")
            print(f"  Count: {count}")

            for example in ignored_examples[tag]:
                print(f"  Example: {example}")
    else:
        print("  No tags containing 'ignore' were found.")

    print("\nInspection completed.")


if __name__ == "__main__":
    main()