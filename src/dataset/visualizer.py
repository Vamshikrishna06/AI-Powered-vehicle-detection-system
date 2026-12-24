import cv2


def draw_annotations(frame, annotations):
    output = frame.copy()

    for annotation in annotations:
        x1, y1, x2, y2 = map(int, annotation["bbox"])

        vehicle_type = annotation.get("vehicle_type", "vehicle")
        track_id = annotation.get("track_id", "?")

        label = f"{vehicle_type} ID:{track_id}"

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    return output