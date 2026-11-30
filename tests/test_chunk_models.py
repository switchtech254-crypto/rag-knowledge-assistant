import pytest

from src.preprocessing.chunker import (
    Chunk,
    ChunkingConfig,
    SectionContext,
    TrackedElement,
    ContentUnit,
    prepare_text_element,
    prepare_table_element,
    prepare_command_group,
)


def test_default_chunking_config():
    config = ChunkingConfig()

    assert config.max_tokens == 500
    assert config.overlap_tokens == 50
    assert config.min_chunk_tokens == 100


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tokens": 0},
        {"max_tokens": -1},
        {"overlap_tokens": -1},
        {"max_tokens": 100, "overlap_tokens": 100},
        {"min_chunk_tokens": 0},
        {"max_tokens": 100, "min_chunk_tokens": 101},
    ],
)
def test_invalid_chunking_config(kwargs):
    with pytest.raises(ValueError):
        ChunkingConfig(**kwargs)



def make_tracked_element(
    text: str,
    element_type: str = "text",
    pages: list[int] | None = None,
    block_ids: list[str] | None = None,
    line_ids: list[str] | None = None,
) -> TrackedElement:

    element = {
        "element_type": element_type,
        "text": text,
        "source_pages": pages or [],
        "source_block_ids": block_ids or [],
        "source_line_ids": line_ids or [],
    }

    return TrackedElement(
        element=element,
        section=SectionContext(),
    )


def test_chunk_preserves_content_and_metadata():
    tracked = make_tracked_element(
        text="Intrusion detection systems monitor network traffic.",
        pages=[12],
        block_ids=["block_12"],
        line_ids=["line_12"],
    )

    chunk = Chunk(
        chunk_id="chunk_000001",
        chunk_index=0,
        group_index=1,
        content="Intrusion detection systems monitor network traffic.",
        text="CHAPTER TWO\n\nIntrusion detection systems monitor network traffic.",
        token_count=15,
        section=SectionContext(),
        elements=(tracked,),
    )

    assert chunk.chunk_id == "chunk_000001"
    assert chunk.chunk_index == 0
    assert chunk.group_index == 1
    assert chunk.content == tracked.element["text"]
    assert chunk.token_count == 15
    assert chunk.elements == (tracked,)



def test_chunk_provenance_is_unique_and_ordered():
    first = make_tracked_element(
        "First paragraph.",
        pages=[10, 11],
        block_ids=["b1", "b2"],
        line_ids=["l1", "l2"],
    )

    second = make_tracked_element(
        "Second paragraph.",
        pages=[11, 12],
        block_ids=["b2", "b3"],
        line_ids=["l2", "l3"],
    )

    chunk = Chunk(
        chunk_id="chunk_000002",
        chunk_index=1,
        group_index=2,
        content="First paragraph.\n\nSecond paragraph.",
        text="First paragraph.\n\nSecond paragraph.",
        token_count=8,
        section=SectionContext(),
        elements=(first, second),
    )

    assert chunk.source_pages == (10, 11, 12)
    assert chunk.source_block_ids == ("b1", "b2", "b3")
    assert chunk.source_line_ids == ("l1", "l2", "l3")


def test_content_unit_preserves_source_element():
    tracked = make_tracked_element(
        text="Intrusion detection systems monitor network traffic.",
        pages=[12],
        block_ids=["block_12"],
        line_ids=["line_12"],
    )

    unit = ContentUnit(
        group_index=3,
        unit_index=0,
        text="Intrusion detection systems monitor network traffic.",
        section=SectionContext(),
        elements=(tracked,),
        element_type="text",
    )

    assert unit.group_index == 3
    assert unit.unit_index == 0
    assert unit.text == tracked.element["text"]
    assert unit.element_type == "text"
    assert unit.atomic is False
    assert unit.elements == (tracked,)


def test_content_unit_can_be_atomic():
    tracked = make_tracked_element(
        text="Command 1: Start the application.",
        element_type="command_group",
        pages=[60],
        block_ids=["block_60"],
        line_ids=["line_60"],
    )

    unit = ContentUnit(
        group_index=77,
        unit_index=0,
        text="Command 1: Start the application.",
        section=SectionContext(),
        elements=(tracked,),
        element_type="command_group",
        atomic=True,
    )

    assert unit.atomic is True
    assert unit.element_type == "command_group"


def test_prepare_text_element_splits_paragraphs():
    tracked = make_tracked_element(
        text=(
            "First paragraph about intrusion detection.\n\n"
            "Second paragraph about machine learning.\n\n"
            "Third paragraph about network security."
        ),
        pages=[15],
        block_ids=["b15"],
        line_ids=["l15"],
    )

    units = prepare_text_element(
        tracked_element=tracked,
        group_index=4,
    )

    assert len(units) == 3

    assert units[0].text == (
        "First paragraph about intrusion detection."
    )

    assert units[1].text == (
        "Second paragraph about machine learning."
    )

    assert units[2].text == (
        "Third paragraph about network security."
    )

    assert [unit.unit_index for unit in units] == [0, 1, 2]

    assert all(unit.group_index == 4 for unit in units)


def test_prepare_text_element_preserves_single_line_breaks():
    tracked = make_tracked_element(
        text=(
            "Intrusion detection systems monitor network traffic.\n"
            "They identify suspicious activities."
        )
    )

    units = prepare_text_element(tracked, group_index=1)

    assert len(units) == 1

    assert units[0].text == (
        "Intrusion detection systems monitor network traffic.\n"
        "They identify suspicious activities."
    )


def test_prepare_text_element_preserves_source_provenance():
    tracked = make_tracked_element(
        text="First paragraph.\n\nSecond paragraph.",
        pages=[20, 21],
        block_ids=["b20", "b21"],
        line_ids=["l20", "l21"],
    )

    units = prepare_text_element(tracked, group_index=2)

    assert len(units) == 2

    for unit in units:
        assert unit.elements == (tracked,)
        assert unit.section == tracked.section


def test_prepare_text_element_handles_empty_content():
    tracked = make_tracked_element(text="   \n\n   ")

    units = prepare_text_element(tracked, group_index=1)

    assert units == []


def test_prepare_text_element_rejects_non_text_elements():
    tracked = make_tracked_element(
        text="Command 1: Start the application.",
        element_type="command_group",
    )

    with pytest.raises(ValueError):
        prepare_text_element(tracked, group_index=1)


def test_prepare_text_element_supports_unit_index_offset():
    tracked = make_tracked_element(
        text="First paragraph.\n\nSecond paragraph."
    )

    units = prepare_text_element(
        tracked_element=tracked,
        group_index=5,
        start_unit_index=10,
    )

    assert [unit.unit_index for unit in units] == [10, 11]



def make_tracked_table(
    headers: list,
    rows: list,
    pages: list[int] | None = None,
) -> TrackedElement:

    element = {
        "element_type": "table",
        "headers": headers,
        "rows": rows,
        "text": "",
        "source_pages": pages or [],
        "source_block_ids": ["table_block"],
        "source_line_ids": ["table_line"],
    }

    return TrackedElement(
        element=element,
        section=SectionContext(),
    )


def test_prepare_table_element_splits_rows():

    tracked = make_tracked_table(
        headers=["Item", "Cost"],
        rows=[
            ["Software tools", "Free (Open-source)"],
            ["Hardware", "Existing system"],
            ["Total", "Minimal"],
        ],
        pages=[60],
    )

    units = prepare_table_element(
        tracked_element=tracked,
        group_index=10,
    )

    assert len(units) == 3

    assert units[0].text == (
        "Item | Cost\n"
        "Software tools | Free (Open-source)"
    )

    assert units[1].text == (
        "Item | Cost\n"
        "Hardware | Existing system"
    )

    assert units[2].text == (
        "Item | Cost\n"
        "Total | Minimal"
    )


def test_prepare_table_element_repeats_headers():

    tracked = make_tracked_table(
        headers=["Phase", "Activity"],
        rows=[
            ["Week 1–2", "Literature review"],
            ["Week 3–4", "System design"],
        ],
    )

    units = prepare_table_element(tracked, group_index=5)

    for unit in units:
        assert unit.text.startswith("Phase | Activity\n")


def test_prepare_table_element_preserves_provenance():

    tracked = make_tracked_table(
        headers=["Item", "Cost"],
        rows=[
            ["Software tools", "Free"],
            ["Hardware", "Existing"],
        ],
        pages=[60, 61],
    )

    units = prepare_table_element(tracked, group_index=3)

    assert len(units) == 2

    for unit in units:
        assert unit.elements == (tracked,)
        assert unit.section == tracked.section


def test_prepare_table_element_assigns_sequential_indices():

    tracked = make_tracked_table(
        headers=["Phase", "Activity"],
        rows=[
            ["Week 1–2", "Research"],
            ["Week 3–4", "Design"],
            ["Week 5–7", "Training"],
        ],
    )

    units = prepare_table_element(
        tracked_element=tracked,
        group_index=7,
        start_unit_index=20,
    )

    assert [unit.unit_index for unit in units] == [20, 21, 22]


def test_prepare_table_element_marks_rows_atomic():

    tracked = make_tracked_table(
        headers=["Item", "Cost"],
        rows=[["Hardware", "Existing"]],
    )

    units = prepare_table_element(tracked, group_index=1)

    assert units[0].atomic is True
    assert units[0].element_type == "table"


def test_prepare_table_element_handles_empty_rows():

    tracked = make_tracked_table(
        headers=["Item", "Cost"],
        rows=[],
    )

    units = prepare_table_element(tracked, group_index=1)

    assert units == []


def test_prepare_table_element_rejects_non_table():

    tracked = make_tracked_element(
        text="This is ordinary text.",
        element_type="text",
    )

    with pytest.raises(ValueError):
        prepare_table_element(tracked, group_index=1)


def test_prepare_table_element_rejects_invalid_headers():

    tracked = make_tracked_table(
        headers=[],
        rows=[],
    )

    with pytest.raises(ValueError):
        prepare_table_element(tracked, group_index=1)


def test_prepare_table_element_rejects_mismatched_row():

    tracked = make_tracked_table(
        headers=["Item", "Cost"],
        rows=[
            ["Software tools"],
        ],
    )

    with pytest.raises(ValueError, match="values"):
        prepare_table_element(tracked, group_index=1)


def test_prepare_table_element_rejects_non_list_row():

    tracked = make_tracked_table(
        headers=["Item", "Cost"],
        rows=[
            "Software tools | Free",
        ],
    )

    with pytest.raises(ValueError, match="must be a list"):
        prepare_table_element(tracked, group_index=1)


def make_tracked_command_group(
    command_number: int,
    explanation: str,
    commands: list[str],
    text: str,
    pages: list[int] | None = None,
) -> TrackedElement:

    element = {
        "element_type": "command_group",
        "command_number": command_number,
        "explanation": explanation,
        "commands": commands,
        "text": text,
        "source_pages": pages or [],
        "source_block_ids": ["command_block"],
        "source_line_ids": ["command_line"],
    }

    return TrackedElement(
        element=element,
        section=SectionContext(),
    )


def test_prepare_command_group_creates_one_unit():

    tracked = make_tracked_command_group(
        command_number=1,
        explanation="Starts the Django application.",
        commands=["poetry run daphne config.asgi:application"],
        text=(
            "Command 1:\n"
            "Starts the Django application.\n"
            "poetry run daphne config.asgi:application"
        ),
        pages=[60],
    )

    units = prepare_command_group(
        tracked_element=tracked,
        group_index=77,
    )

    assert len(units) == 1
    assert units[0].text == tracked.element["text"]


def test_prepare_command_group_preserves_multiline_explanation():

    text = (
        "Command 4:\n"
        "This command initializes the monitoring dashboard,\n"
        "You however may choose not open it and just rely on "
        "automatic popup notifications.\n"
        "~/ML-ENGINE/dashboard$ python dashboard.py"
    )

    tracked = make_tracked_command_group(
        command_number=4,
        explanation=(
            "This command initializes the monitoring dashboard,\n"
            "You however may choose not open it and just rely on "
            "automatic popup notifications."
        ),
        commands=["~/ML-ENGINE/dashboard$ python dashboard.py"],
        text=text,
    )

    units = prepare_command_group(tracked, group_index=80)

    assert len(units) == 1
    assert units[0].text == text
    assert "\n" in units[0].text


def test_prepare_command_group_preserves_atomicity():

    tracked = make_tracked_command_group(
        command_number=2,
        explanation="Initializes Zeek.",
        commands=["sudo zeek -i wlp1s0"],
        text="Command 2:\nInitializes Zeek.\nsudo zeek -i wlp1s0",
    )

    units = prepare_command_group(tracked, group_index=78)

    assert units[0].atomic is True
    assert units[0].element_type == "command_group"


def test_prepare_command_group_preserves_provenance():

    tracked = make_tracked_command_group(
        command_number=3,
        explanation="Starts the pipeline.",
        commands=["python main.py"],
        text="Command 3:\nStarts the pipeline.\npython main.py",
        pages=[60, 61],
    )

    units = prepare_command_group(tracked, group_index=79)

    assert units[0].elements == (tracked,)
    assert units[0].section == tracked.section


def test_prepare_command_group_supports_unit_index_offset():

    tracked = make_tracked_command_group(
        command_number=1,
        explanation="Starts the application.",
        commands=["python main.py"],
        text="Command 1:\nStarts the application.\npython main.py",
    )

    units = prepare_command_group(
        tracked_element=tracked,
        group_index=77,
        start_unit_index=15,
    )

    assert units[0].unit_index == 15


def test_prepare_command_group_handles_empty_content():

    tracked = make_tracked_command_group(
        command_number=1,
        explanation="",
        commands=[],
        text="   ",
    )

    units = prepare_command_group(tracked, group_index=77)

    assert units == []


def test_prepare_command_group_rejects_non_command_element():

    tracked = make_tracked_element(
        text="Ordinary text.",
        element_type="text",
    )

    with pytest.raises(ValueError):
        prepare_command_group(tracked, group_index=1)



