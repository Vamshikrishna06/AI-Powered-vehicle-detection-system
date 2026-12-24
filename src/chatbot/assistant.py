
import json
import os

from dotenv import load_dotenv
from src.database.repository import get_records

load_dotenv()


def number(value):
    try:
        return float(value or 0)
    except (ValueError, TypeError):
        return 0.0


def clean_number(value):
    value = number(value)
    return int(value) if value.is_integer() else round(value, 2)


class Analytics:

    def load_data(self):
        record_types = [
            "counting_summary",
            "tracking_summary",
            "entry_exit_summary",
            "parking_summary",
            "map_evaluation_summary",
            "classwise_ap",
            "classwise_metrics",
        ]

        return {
            record_type: get_records(record_type)
            for record_type in record_types
        }

    def answer_data(self, question):
        question_lower = question.lower()
        data = self.load_data()

        counting = data["counting_summary"]
        tracking = data["tracking_summary"]
        entry_exit = data["entry_exit_summary"]
        parking = data["parking_summary"]
        map_results = data["map_evaluation_summary"]
        classwise_ap = data["classwise_ap"]
        classwise_metrics = data["classwise_metrics"]

        payload = {"question": question}

        # Vehicle counting
        if any(word in question_lower for word in [
            "count", "counted", "vehicle", "vehicles", "traffic volume"
        ]):
            totals = {
                "sequences": len(counting),
                "total_vehicles_counted": sum(
                    int(number(r.get("total_counted"))) for r in counting
                ),
                "downward": sum(
                    int(number(r.get("down"))) for r in counting
                ),
                "upward": sum(
                    int(number(r.get("up"))) for r in counting
                ),
                "car": sum(int(number(r.get("car"))) for r in counting),
                "bus": sum(int(number(r.get("bus"))) for r in counting),
                "motorcycle": sum(
                    int(number(r.get("motorcycle"))) for r in counting
                ),
                "truck": sum(int(number(r.get("truck"))) for r in counting),
            }

            payload["vehicle_counting"] = totals
            payload["sequence_details"] = counting

            if "highest" in question_lower or "maximum" in question_lower:
                payload["highest_count_sequence"] = max(
                    counting,
                    key=lambda r: number(r.get("total_counted")),
                    default=None
                )

            return payload

        # Tracking
        if any(word in question_lower for word in [
            "track", "tracking", "track id", "tracked detection"
        ]):
            payload["tracking"] = {
                "sequences": len(tracking),
                "total_frames": sum(
                    int(number(r.get("frames"))) for r in tracking
                ),
                "total_tracked_detections": sum(
                    int(number(r.get("tracked_detections")))
                    for r in tracking
                ),
                "total_unique_track_ids_observed": sum(
                    int(number(r.get("unique_track_ids")))
                    for r in tracking
                ),
                "sequence_details": tracking,
            }
            return payload

        # Entry and exit
        if any(word in question_lower for word in [
            "entry", "exit", "entered", "exited", "inflow", "outflow"
        ]):
            payload["entry_exit"] = {
                "sequences": len(entry_exit),
                "total_events": sum(
                    int(number(r.get("total_events"))) for r in entry_exit
                ),
                "entries": sum(
                    int(number(r.get("entry_events"))) for r in entry_exit
                ),
                "exits": sum(
                    int(number(r.get("exit_events"))) for r in entry_exit
                ),
                "sequence_details": entry_exit,
            }
            return payload

        # Parking
        if any(word in question_lower for word in [
            "parking", "occupancy", "occupied", "parking space", "parking lot"
        ]):
            average = (
                sum(number(r.get("average_occupancy_percent")) for r in parking)
                / len(parking)
                if parking else 0
            )

            payload["parking"] = {
                "sequences": len(parking),
                "configured_spaces": sum(
                    int(number(r.get("parking_spaces"))) for r in parking
                ),
                "average_occupancy_percent": round(average, 2),
                "maximum_occupied_spaces": max(
                    (int(number(r.get("maximum_occupied_spaces")))
                     for r in parking),
                    default=0
                ),
                "sequence_details": parking,
            }
            return payload

        # Model evaluation
        if any(word in question_lower for word in [
            "map", "ap50", "precision", "recall", "f1",
            "accuracy", "evaluation", "performance", "detection"
        ]):
            overall_map = next(
                (r for r in map_results
                 if str(r.get("Sequence", "")).upper() == "OVERALL"),
                None
            )

            overall_classwise = next(
                (r for r in classwise_ap
                 if str(r.get("Class", "")).upper() == "OVERALL"),
                None
            )

            payload["overall_detection_evaluation"] = overall_map
            payload["classwise_average_precision"] = classwise_ap
            payload["classwise_metrics"] = classwise_metrics
            payload["overall_classwise_evaluation"] = overall_classwise

            return payload

        # General traffic analytics overview
        payload["overview"] = {
            "tracking": tracking,
            "vehicle_counting": counting,
            "entry_exit": entry_exit,
            "parking": parking,
            "map_evaluation": map_results,
            "classwise_ap": classwise_ap,
            "classwise_metrics": classwise_metrics,
        }

        return payload


def format_with_openrouter(question, payload):
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if not api_key:
        return (
            "OpenRouter API key is not configured. "
            "Here is the database result:\n\n"
            + json.dumps(payload, indent=2)
        )

    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "X-OpenRouter-Title": "Vehicle Intelligence System"
            },
            timeout=45.0,
        )

        model = os.getenv(
            "OPENROUTER_MODEL",
            "openrouter/free"
        )

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a vehicle traffic analytics assistant. "
                        "Answer using only the supplied database results. "
                        "Do not invent values or claim that unavailable "
                        "data exists. Explain numerical results clearly. "
                        "Distinguish AP/mAP from precision, recall and F1. "
                        "Mention relevant limitations when appropriate. "
                        "Do not generate or execute SQL."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\n"
                        f"Database results:\n"
                        f"{json.dumps(payload, default=str)}"
                    ),
                },
            ],
            temperature=0.1,
        )

        answer = response.choices[0].message.content

        if answer:
            return answer.strip()

    except Exception as exc:
        return (
            "OpenRouter is currently unavailable. "
            "Showing the database result instead.\n\n"
            + json.dumps(payload, indent=2)
            + f"\n\nError: {type(exc).__name__}"
        )

    return json.dumps(payload, indent=2)


def respond(question):
    analytics = Analytics()
    payload = analytics.answer_data(question)
    return format_with_openrouter(question, payload)
