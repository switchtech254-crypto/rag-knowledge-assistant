
import json
from pathlib import Path

from src.ingestion.visual.diagram import (
    create_diagram_representation,
)

DOCUMENT_ID = "926cba233940783d"

participants = [
    {
        "name": "Network Admin",
        "type": "actor",
        "verification": "visually_confirmed",
    },
    {
        "name": "Flow Collector",
        "type": "participant",
        "verification": "visually_confirmed",
    },
    {
        "name": "Preprocessor",
        "type": "participant",
        "verification": "visually_confirmed",
    },
    {
        "name": "Detection Engine",
        "type": "participant",
        "verification": "visually_confirmed",
    },
    {
        "name": "Alert Engine",
        "type": "participant",
        "verification": "visually_confirmed",
    },
    {
        "name": "Database",
        "type": "participant",
        "verification": "visually_confirmed",
    },
    {
        "name": "Dashboard",
        "type": "participant",
        "verification": "visually_confirmed",
    },
]

diagram = create_diagram_representation(
    document_id=DOCUMENT_ID,
    page_number=37,
    title="UML Sequence Diagram - Flow-Based Anomaly Detection",
    diagram_type="sequence_diagram",
    elements=participants,
    interpretation_status="components_reviewed",
)

output_path = Path(
    "data/processed/sequence_diagram.json"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

output_path.write_text(
    json.dumps(diagram, indent=4),
    encoding="utf-8",
)

print(f"Saved sequence diagram: {output_path}")
print(f"Participants identified: {len(participants)}")
