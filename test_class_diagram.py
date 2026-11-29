import json
from pathlib import Path

from src.ingestion.visual.diagram import (create_diagram_representation,)

DOCUMENT_ID = "926cba233940783d"

elements = [
    {
        "name": "FlowCollector",
        "type": "class",
        "verification": "visually_confirmed",
    },
    {
        "name": "FlowFeatureExtractor",
        "type": "class",
        "verification": "visually_confirmed",
    },
    {
        "name": "Preprocessor",
        "type": "class",
        "verification": "visually_confirmed",
    },
    {
        "name": "DetectionEngine",
        "type": "class",
        "verification": "visually_confirmed",
    },
    {
        "name": "AlertEngine",
        "type": "class",
        "verification": "visually_confirmed",
    },
    {
        "name": "Dashboard",
        "type": "class",
        "verification": "visually_confirmed",
    },
]

diagram = create_diagram_representation(
    document_id = DOCUMENT_ID,
    page_number=36,
    title="UML Class diagram - Flow-Based ML Anomaly Detection System",
    diagram_type="class_diagram",
    elements=elements,
    interpretation_status="components_reviewed",
)

output_path=Path("data/processed/class_diagram.json")

output_path.parent.mkdir(parents=True, exist_ok=True)

output_path.write_text(json.dumps(diagram, indent=4), encoding="utf-8",)

print(f"Saved class diagram: {output_path}")
print(f"Classes Identified: {len(elements)}")

