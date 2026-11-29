
"""
Tests for structure-aware semantic grouping.

Uses the actual reconstructed project proposal.
"""

import json
from collections import Counter
from pathlib import Path

from src.preprocessing.chunker import (
    track_document_sections,
    group_semantic_elements,
)


STRUCTURED_FILE = Path(
    "data/processed/926cba233940783d_structured.json"
)


def main():

    with STRUCTURED_FILE.open("r", encoding="utf-8") as file:
        document = json.load(file)

    elements = document["elements"]

    # -------------------------------------------------------------
    # 1. TRACK DOCUMENT SECTIONS
    # -------------------------------------------------------------

    tracked = track_document_sections(elements)

    # -------------------------------------------------------------
    # 2. GROUP SEMANTIC ELEMENTS
    # -------------------------------------------------------------

    groups = group_semantic_elements(tracked)

    grouped_elements = [
        item
        for group in groups
        for item in group.elements
    ]

    expected_elements = [
        item
        for item in tracked
        if not item.ignored_as_toc
    ]

    # -------------------------------------------------------------
    # 3. BASIC STATISTICS
    # -------------------------------------------------------------

    toc_count = sum(
        item.ignored_as_toc
        for item in tracked
    )

    grouped_type_counts = Counter(
        item.element.get("element_type", "unknown")
        for item in grouped_elements
    )

    group_sizes = [
        group.element_count
        for group in groups
    ]

    print("=" * 75)
    print("SEMANTIC GROUPING TEST")
    print("=" * 75)

    print(f"Original elements:       {len(elements)}")
    print(f"Tracked elements:         {len(tracked)}")
    print(f"TOC entries excluded:     {toc_count}")
    print(f"Expected grouped elements:{len(expected_elements):>8}")
    print(f"Actual grouped elements: {len(grouped_elements)}")
    print(f"Semantic groups:          {len(groups)}")

    # -------------------------------------------------------------
    # 4. ELEMENT PRESERVATION
    # -------------------------------------------------------------

    assert len(tracked) == len(elements)

    assert len(grouped_elements) == len(expected_elements)

    assert all(
        actual is expected
        for actual, expected in zip(
            grouped_elements,
            expected_elements,
        )
    )

    assert all(
        not item.ignored_as_toc
        for item in grouped_elements
    )

    # Every group must contain at least one element.
    assert all(
        group.element_count > 0
        for group in groups
    )

    # Group indices must be sequential.
    assert [
        group.group_index for group in groups
    ] == list(range(1, len(groups) + 1))

    print("\nElement preservation: PASSED")
    print("TOC exclusion: PASSED")
    print("Non-empty groups: PASSED")
    print("Sequential group indices: PASSED")

    # -------------------------------------------------------------
    # 5. GROUPED ELEMENT DISTRIBUTION
    # -------------------------------------------------------------

    print("\n" + "=" * 75)
    print("GROUPED ELEMENT TYPE DISTRIBUTION")
    print("=" * 75)

    for element_type, count in grouped_type_counts.most_common():
        print(f"{element_type:<25} {count:>6}")

    # -------------------------------------------------------------
    # 6. GROUP SIZE STATISTICS
    # -------------------------------------------------------------

    print("\n" + "=" * 75)
    print("GROUP SIZE STATISTICS")
    print("=" * 75)

    if group_sizes:
        print(f"Smallest group:  {min(group_sizes)} elements")
        print(f"Largest group:   {max(group_sizes)} elements")
        print(
            f"Average group:   "
            f"{sum(group_sizes) / len(group_sizes):.2f} elements"
        )

    # -------------------------------------------------------------
    # 7. INSPECT FIRST 20 GROUPS
    # -------------------------------------------------------------

    print("\n" + "=" * 75)
    print("FIRST 20 SEMANTIC GROUPS")
    print("=" * 75)

    for group in groups[:20]:

        element_types = Counter(
            item.element.get("element_type", "unknown")
            for item in group.elements
        )

        headings = [
            item.element.get("text", "")
            for item in group.elements
            if item.element.get("element_type") == "heading"
        ]

        print(f"\nGROUP {group.group_index}")
        print("-" * 60)

        print(
            "Hierarchy:",
            " > ".join(group.section.hierarchy),
        )

        print("Pages:", group.source_pages)
        print("Element count:", group.element_count)
        print("Element types:", dict(element_types))

        if headings:
            print("Headings:")

            for heading in headings:
                print(f"  - {heading}")

        first_content = next(
            (
                item.element.get("text", "")
                for item in group.elements
                if item.element.get("element_type") != "heading"
            ),
            None,
        )

        if first_content:
            print("Content preview:")
            print(first_content[:200])

    # -------------------------------------------------------------
    # 8. INSPECT SPECIAL ELEMENT GROUPS
    # -------------------------------------------------------------

    print("\n" + "=" * 75)
    print("GROUPS CONTAINING SPECIAL ELEMENTS")
    print("=" * 75)

    special_types = {
        "table",
        "code",
        "command_group",
    }

    for group in groups:

        special_elements = [
            item
            for item in group.elements
            if item.element.get("element_type") in special_types
        ]

        if not special_elements:
            continue

        print(f"\nGROUP {group.group_index}")
        print("Hierarchy:", " > ".join(group.section.hierarchy))
        print("Pages:", group.source_pages)

        for item in special_elements:
            element = item.element

            print(
                f"\nType: {element.get('element_type')}"
            )

            if element.get("element_type") == "table":
                print("Headers:", element.get("headers"))
                print("Rows:", len(element.get("rows", [])))

            elif element.get("element_type") == "code":
                print("Filename:", element.get("filename"))
                print("Language:", element.get("language"))

            elif element.get("element_type") == "command_group":
                print("Command number:", element.get("command_number"))
                print("Commands:", len(element.get("commands", [])))


    
    # -------------------------------------------------------------
    # 9. FINAL SUMMARY
    # -------------------------------------------------------------

    print("\n" + "=" * 75)
    print("SEMANTIC GROUPING TEST COMPLETED SUCCESSFULLY")
    print("=" * 75)


    # -------------------------------------------------------------
    # 10. INSPECT GROUPING BOUNDARIES
    # -------------------------------------------------------------

    print("\n" + "=" * 75)
    print("GROUPING BOUNDARY INVESTIGATION")
    print("=" * 75)

    inspect_group_indices = {1, 77, 80}

    for group in groups:

        if group.group_index not in inspect_group_indices:
            continue

        print(f"\nGROUP {group.group_index}")
        print("=" * 75)

        for index, item in enumerate(group.elements, start=1):

            element = item.element

            print(f"\nELEMENT {index}")
            print("Type:", element.get("element_type"))
            print("Pages:", element.get("source_pages"))

            if element.get("element_type") == "command_group":
                print("Command number:", element.get("command_number"))
                print("Explanation:", element.get("explanation"))
                print("Commands:", element.get("commands"))

            elif element.get("element_type") == "code":
                print("Filename:", element.get("filename"))
                print("File path:", element.get("file_path"))

            elif element.get("element_type") == "table":
                print("Headers:", element.get("headers"))

            print("Text:")
            print(element.get("text", "")[:250])


if __name__ == "__main__":
    main()
