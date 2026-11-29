
"""
Structured representation of visual diagrams.

This module stores manually reviewed diagram elements
and relationships for future RAG indexing.
"""


def create_diagram_representation(
    document_id: str,
    page_number: int,
    title: str,
    diagram_type: str,
    elements: list,
    relationships: list | None = None,
    messages: list | None = None,
    interpretation_status: str = "pending_review",
) -> dict:
    """
    Create a structured representation of a visual diagram.

    Supports:
    - Data Flow Diagrams
    - UML Class Diagrams
    - UML Sequence Diagrams
    """

    return {
        "document_id": document_id,
        "page_number": page_number,
        "title": title,
        "diagram_type": diagram_type,
        "elements": elements,
        "relationships": relationships or [],
        "messages": messages or [],
        "interpretation_status": interpretation_status,
    }
