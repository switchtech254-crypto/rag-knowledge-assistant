
import pytest

from src.preprocessing.chunker import (
    SectionContext,
    TrackedElement,
    prepare_code_element,
    find_top_level_definitions,
    prepare_invalid_code,
)


import ast

def make_tracked_element(source: str) -> TrackedElement:
    element = {
        "element_type": "code",
        "filename": "example.py",
        "file_path": "example/example.py",
        "text": source,
        "source_pages": [10],
        "source_block_ids": ["block-1"],
        "source_line_ids": ["line-1"],
    }

    return TrackedElement(
        element=element,
        section=SectionContext(),
    )


def test_rejects_non_code_element():
    tracked = TrackedElement(
        element={"element_type": "text", "text": "Hello"},
        section=SectionContext(),
    )

    with pytest.raises(ValueError):
        prepare_code_element(tracked, group_index=1)


def test_empty_code_returns_no_units():
    tracked = make_tracked_element("  \n  ")

    units = prepare_code_element(tracked, group_index=1)

    assert units == []


def test_valid_code_separates_module_context_and_function():
    source = (
        "import os\n"
        "MAX_RECORDS = 100\n"
        "\n"
        "def process(data):\n"
        "    return data\n"
    )

    tracked = make_tracked_element(source)

    units = prepare_code_element(
        tracked,
        group_index=3,
    )

    assert len(units) == 2

    assert "import os" in units[0].text
    assert "MAX_RECORDS = 100" in units[0].text

    assert "def process(data):" in units[1].text

    assert units[0].atomic is True
    assert units[1].atomic is True


def test_multiple_functions_become_separate_units():
    source = (
        "def first():\n"
        "    return 1\n"
        "\n"
        "def second():\n"
        "    return 2\n"
    )

    tracked = make_tracked_element(source)

    units = prepare_code_element(tracked, group_index=1)

    assert len(units) == 2
    assert "def first():" in units[0].text
    assert "def second():" in units[1].text


def test_decorators_are_preserved_with_function():
    source = (
        "def identity(value):\n"
        "    return value\n"
        "\n"
        "@staticmethod\n"
        "def process(value):\n"
        "    return value\n"
    )

    tracked = make_tracked_element(source)

    units = prepare_code_element(tracked, group_index=1)

    assert len(units) == 2
    assert "@staticmethod" in units[1].text
    assert "def process(value):" in units[1].text


def test_invalid_python_is_preserved_without_repair():
    source = (
        "def calculate(value):\n"
        "    result =\n"
        "    return result\n"
    )

    tracked = make_tracked_element(source)

    units = prepare_code_element(tracked, group_index=1)

    assert len(units) == 1
    assert units[0].text == source
    assert units[0].atomic is False


def test_source_formatting_is_preserved():
    source = (
        "# Example module\n"
        "import os\n"
        "\n"
        "def process():\n"
        "    # Keep this comment\n"
        "    return os.getcwd()\n"
    )

    tracked = make_tracked_element(source)

    units = prepare_code_element(tracked, group_index=1)

    reconstructed = "".join(unit.text for unit in units)

    assert reconstructed == source


def test_unit_indices_are_sequential():
    source = (
        "import os\n"
        "\n"
        "def first():\n"
        "    pass\n"
        "\n"
        "def second():\n"
        "    pass\n"
    )

    tracked = make_tracked_element(source)

    units = prepare_code_element(
        tracked,
        group_index=2,
        start_unit_index=10,
    )

    assert [
        unit.unit_index for unit in units
    ] == list(range(10, 10 + len(units)))


def test_all_units_preserve_original_provenance():
    source = (
        "def first():\n"
        "    pass\n"
        "\n"
        "def second():\n"
        "    pass\n"
    )

    tracked = make_tracked_element(source)

    units = prepare_code_element(tracked, group_index=1)

    for unit in units:
        assert unit.elements == (tracked,)
        assert unit.section == tracked.section
        assert unit.element_type == "code"



def test_invalid_python_separates_top_level_functions():

    source = (
        "import os\n"
        "\n"
        "def first():\n"
        "    return 1\n"
        "\n"
        "def second():\n"
        '    return "broken\n'
    )

    with pytest.raises(SyntaxError):
        ast.parse(source)

    lines = find_top_level_definitions(source)

    assert lines == [2, 5]

def test_invalid_python_preserves_module_context():

    source = (
        "import os\n"
        "VALUE = 10\n"
        "\n"
        "def first():\n"
        "    return 1\n"
        "\n"
        "def second():\n"
        '    return "broken\n'
    )

    units = prepare_invalid_code(
        tracked_element=make_tracked_element(source),
        group_index=1,
    )

    assert len(units) == 3

    assert "import os" in units[0].text
    assert "VALUE = 10" in units[0].text

    assert "def first():" in units[1].text
    assert "def second():" in units[2].text

    # All original source must be preserved.
    assert "".join(unit.text for unit in units) == source


def test_invalid_python_does_not_detect_definition_inside_string():
    source = (
        'description = """\n'
        "def not_a_function():\n"
        '    pass\n'
        '"""\n'
        "\n"
        "def actual_function():\n"
        '    return "broken\n'
    )

    lines = find_top_level_definitions(source)

    assert lines == [5]



def test_invalid_python_keeps_decorator_with_definition():

    source = (
        "import functools\n"
        "\n"
        "@functools.wraps\n"
        "def calculate(value):\n"
        "    result =\n"
        "    return result\n"
        "\n"
        "def process(value):\n"
        '    return "broken\n'
    )

    units = prepare_invalid_code(
        tracked_element=make_tracked_element(source),
        group_index=1,
    )

    assert len(units) == 3

    assert "@functools.wraps" in units[1].text
    assert "def calculate(value):" in units[1].text
    assert "def process(value):" in units[2].text

    assert "".join(unit.text for unit in units) == source


def test_invalid_code_units_are_splittable():
    source = (
        "import os\n"
        "\n"
        "def first():\n"
        "    return 1\n"
        "\n"
        "def second():\n"
        '    return "broken\n'
    )

    units = prepare_invalid_code(
        tracked_element=make_tracked_element(source),
        group_index=1,
    )

    assert len(units) == 3
    assert all(unit.atomic is False for unit in units)

    assert "".join(unit.text for unit in units) == source


def test_invalid_code_preserves_original_source_after_decomposition():
    source = (
        "import os\n"
        "\n"
        "def first():\n"
        "    return 1\n"
        "\n"
        "def second():\n"
        '    return "broken\n'
    )

    units = prepare_invalid_code(
        tracked_element=make_tracked_element(source),
        group_index=1,
    )

    reconstructed = "".join(unit.text for unit in units)

    assert reconstructed == source
