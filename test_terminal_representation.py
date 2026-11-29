
import json
from pathlib import Path


OUTPUT_DIR = Path("data/processed")


def save_representation(filename: str, representation: dict):
    output_path = OUTPUT_DIR / filename

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(representation, indent=4),
        encoding="utf-8",
    )

    print(f"Saved: {output_path}")


def create_page_58_representation() -> dict:
    return {
        "document_id": "926cba233940783d",
        "page_number": 58,
        "title": "Redis Docker Container Setup",
        "visual_type": "terminal_screenshot",

        "commands": [
            {
                "command": "docker run -d redis",
                "purpose": "Start a Redis container in detached mode.",
                "verification": "ocr_detected",
            },
            {
                "command": "docker ps",
                "purpose": "List running Docker containers.",
                "verification": "ocr_detected",
            },
        ],

        "services": [
            {
                "name": "Redis",
                "version": "7.4.1",
                "port": 6379,
                "mode": "standalone",
                "verification": "ocr_detected",
            }
        ],

        "containers": [
            {
                "image": "redis",
                "name": "loving_dirac",
                "status": "Up 7 seconds",
                "container_id": None,
                "verification": "ocr_detected",
            }
        ],

        "events": [
            {
                "event": "Redis server started",
                "details": "Redis initialized successfully.",
            },
            {
                "event": "Redis ready",
                "details": "Ready to accept TCP connections.",
            },
            {
                "event": "Redis shutdown requested",
                "details": "SIGINT received; shutdown scheduled.",
            },
            {
                "event": "Final database snapshot",
                "details": "Final RDB snapshot saved to disk.",
            },
        ],

        "observations": [
            "Redis was configured to run in a Docker container.",
            "The Redis service used port 6379.",
            "The Redis logs show successful initialization.",
            "The logs also show a shutdown sequence.",
        ],

        "raw_ocr_files": [
            "data/processed/ocr_text/page_58_psm_6.txt",
            "data/processed/ocr_text/page_58_psm_11.txt",
        ],

        "interpretation_status": "partially_reviewed",
    }


def create_page_59_representation() -> dict:
    return {
        "document_id": "926cba233940783d",
        "page_number": 59,
        "title": "Zeek Network Monitoring and ML IDS Dashboard",
        "visual_type": "terminal_and_application_screenshot",

        "working_directory": "PROJECTS/MLBASED/MODULE2/",

        "commands": [
            {
                "command": (
                    "sudo /opt/zeek/bin/zeek "
                    "-i <wireless-interface> "
                    "LogAscii::use_json=T"
                ),
                "purpose": (
                    "Start Zeek network monitoring on a "
                    "wireless interface with JSON logging enabled."
                ),
                "verification": "partially_ocr_detected",
            }
        ],

        "terminal_events": [
            {
                "event": "Zeek started",
                "details": "Zeek reports that it is listening on a network interface.",
            },
        ],

        "dashboard": {
            "name": "Flow-Based ML IDS Dashboard",
            "description": (
                "Flow-Based ML Intrusion Detection System"
            ),

            "statistics": [
                {
                    "name": "Flows",
                    "value": 1000,
                    "verification": "ocr_detected",
                },
                {
                    "name": "Attacks",
                    "value": 0,
                    "verification": "ocr_detected",
                },
                {
                    "name": "Attack Rate",
                    "value": "0.00%",
                    "verification": "ocr_detected",
                },
                {
                    "name": "Confidence",
                    "value": 0.80,
                    "verification": "ocr_detected",
                },
            ],

            "tables": [
                {
                    "name": "Recent Anomalies",
                    "columns": [
                        "TIME",
                        "TYPE",
                        "CONFIDENCE",
                        "STATUS",
                    ],
                    "record_types_detected": [
                        "Normal Traffic",
                        "Port Scanning",
                    ],
                    "verification": "ocr_detected",
                }
            ],
        },

        "observations": [
            "Zeek was started on a wireless network interface.",
            "The dashboard displayed 1000 flows.",
            "The dashboard displayed zero attacks.",
            "The displayed attack rate was 0.00%.",
            "The recent anomalies table included normal traffic and port scanning entries.",
        ],

        "uncertain_information": [
            "Exact wireless interface name requires visual verification.",
            "Some timestamps and confidence values were misrecognized by OCR.",
            "The meaning of the displayed confidence metric requires application context.",
        ],

        "raw_ocr_files": [
            "data/processed/ocr_text/page_59_psm_6.txt",
            "data/processed/ocr_text/page_59_psm_11.txt",
        ],

        "interpretation_status": "partially_reviewed",
    }


def main():
    page_58 = create_page_58_representation()
    page_59 = create_page_59_representation()

    save_representation(
        "page_58_visual_representation.json",
        page_58,
    )

    save_representation(
        "page_59_visual_representation.json",
        page_59,
    )

    print("\nTerminal visual representations created successfully.")


if __name__ == "__main__":
    main()
