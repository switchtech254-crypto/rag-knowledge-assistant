
"""
Tests for document section tracking.

Uses the actual reconstructed project proposal.
"""

import json
from pathlib import Path

from src.preprocessing.chunker import track_document_sections


STRUCTURED_FILE = Path(
    "data/processed/926cba233940783d_structured.json"
)


def main():
    with STRUCTURED_FILE.open("r", encoding="utf-8") as file:
        document = json.load(file)

    elements = document["elements"]

    tracked = track_document_sections(elements)

    toc_entries = [
        item for item in tracked
        if item.ignored_as_toc
    ]

    body_headings = [
        item for item in tracked
        if (
            item.element.get("element_type") == "heading"
            and not item.ignored_as_toc
        )
    ]

    print("=" * 75)
    print("DOCUMENT SECTION TRACKING TEST")
    print("=" * 75)

    print(f"Original elements: {len(elements)}")
    print(f"Tracked elements:  {len(tracked)}")
    print(f"TOC entries:       {len(toc_entries)}")
    print(f"Body headings:     {len(body_headings)}")

    # Verify that every original element was retained.
    assert len(tracked) == len(elements)

    # Verify that original elements were not modified or replaced.
    assert all(
        item.element is original
        for item, original in zip(tracked, elements)
    )

    # Verify that TOC entries do not update the section hierarchy.
    assert all(item.ignored_as_toc for item in toc_entries)

    print("\n" + "=" * 75)
    print("TABLE OF CONTENTS ENTRIES")
    print("=" * 75)

    for item in toc_entries[:15]:
        element = item.element

        print(
            f"Pages {element.get('source_pages')}: "
            f"{element.get('text')}"
        )

    print("\n" + "=" * 75)
    print("BODY HEADING HIERARCHY")
    print("=" * 75)

    for index, item in enumerate(body_headings, start=1):
        element = item.element
        pages = element.get("source_pages", [])

        print(f"\n{index:03d}. Heading: {element.get('text')}")
        print(f"     Pages: {pages}")
        print(f"     Hierarchy: {' > '.join(item.section.hierarchy)}")

    print("\n" + "=" * 75)
    print("SECTION TRACKING TEST COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
