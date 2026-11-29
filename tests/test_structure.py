
import json
from pathlib import Path

from src.preprocessing.structure import reconstruct_document


DOCUMENT_PATH = Path(
    "data/processed/926cba233940783d.json"
)


def main():

    with DOCUMENT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        document = json.load(file)

    result = reconstruct_document(document)

    print("=" * 80)
    print("STRUCTURAL RECONSTRUCTION")
    print("=" * 80)

    print("Document:", result["document_name"])
    print("Elements:", result["element_count"])

    for element in result["elements"]:

        pages = ", ".join(
            str(page)
            for page in element["source_pages"]
        )

        print("\n" + "-" * 80)
        print("TYPE:", element["element_type"])
        print("PAGES:", pages)
        print("BLOCKS:", element["source_block_ids"])

        if element["element_type"] == "table":
            print("HEADERS:", element["headers"])
            print("ROWS:", element["rows"])

        elif element["element_type"] == "command_group":
            print("COMMAND NUMBER:", element["command_number"])
            print("EXPLANATION:", element["explanation"])
            print("COMMANDS:", element["commands"])

        elif element["element_type"] == "code":
            print("LANGUAGE:", element["language"])
            print("FILENAME:", element["filename"])
            print("FILE PATH:", element["file_path"])

        print("\nCONTENT:")
        print(element["text"])

    output_path = Path(
        "data/processed/926cba233940783d_structured.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 80)
    print("Saved to:", output_path)
    print("=" * 80)


if __name__ == "__main__":
    main()
