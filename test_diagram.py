
import json
from pathlib import Path

from src.ingestion.visual.diagram import (
    create_diagram_representation,
)


DOCUMENT_ID = "926cba233940783d"

diagrams = [
    create_diagram_representation(
        document_id=DOCUMENT_ID,
        page_number=33,
        title="DFD Level 0 - Top Level",
        diagram_type="data_flow_diagram",
        elements=[
            {
                "name": "Flow Collector",
                "type": "process",
                "description": "Zeek / CICFlowMeter",
                "verification": "ocr_detected",
            },
            {
                "name": "Feature Engine",
                "type": "process",
                "description": "Preprocessing and windowing",
                "verification": "ocr_detected",
            },
            {
                "name": "ML Detection",
                "type": "process",
                "description": "FastAPI / Model",
                "verification": "ocr_detected",
            },
            {
                "name": "Dashboard",
                "type": "interface",
                "verification": "ocr_detected",
            },
            {
                "name": "Storage",
                "type": "data_store",
                "description": "Flows, features, alerts and models",
                "verification": "ocr_detected",
            },
        ],
        relationships=[],
    ),
    create_diagram_representation(
        document_id=DOCUMENT_ID,
        page_number=34,
        title="DFD Level 1 - Detection Pipeline",
        diagram_type="data_flow_diagram",
        elements=[
            {
                "name": "Flow Collector",
                "type": "process",
                "description": "Zeek / CICFlowMeter",
                "verification": "ocr_detected",
            },
            {
                "name": "Flow Reader",
                "type": "process",
                "description": "Stream watcher",
                "verification": "ocr_detected",
            },
            {
                "name": "Feature Extractor",
                "type": "process",
                "description": "Windowing and aggregations",
                "verification": "ocr_detected",
            },
            {
                "name": "Preprocessor",
                "type": "process",
                "description": "Scaler and encoder",
                "verification": "ocr_detected",
            },
            {
                "name": "Model Scoring",
                "type": "process",
                "description": "IsolationForest / XGBoost / AE",
                "verification": "ocr_detected",
            },
            {
                "name": "Explainability",
                "type": "process",
                "description": "SHAP / top-features",
                "verification": "ocr_detected",
            },
            {
                "name": "Alert Engine",
                "type": "process",
                "description": "Rule thresholds and notification",
                "verification": "ocr_detected",
            },
            {
                "name": "Dashboard",
                "type": "interface",
                "description": "Flows, features, models and alerts",
                "verification": "ocr_detected",
            },
        ],
        relationships=[],
    ),
]

output_path = Path(
    "data/processed/diagram_representations.json"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)

output_path.write_text(
    json.dumps(diagrams, indent=4, ensure_ascii=False),
    encoding="utf-8",
)

print(f"Saved {len(diagrams)} diagram representations.")
print(f"Output: {output_path}")
