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
    split_content_unit,
    format_section_context,
    enrich_chunk_content,
    build_chunk,
    split_unit_to_fit,
    assemble_chunks,
    build_overlap_units,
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




class WordTokenizer:
    """Simple deterministic tokenizer for unit tests."""

    import re

    TOKEN_PATTERN = re.compile(r"\S+")

    def spans(self, text: str):
        from src.preprocessing.tokenization import TokenSpan

        return [
            TokenSpan(match.start(), match.end())
            for match in self.TOKEN_PATTERN.finditer(text)
        ]

    def count(self, text: str) -> int:
        return len(self.spans(text))


def test_split_content_unit_returns_small_unit_unchanged():
    tracked = make_tracked_element("one two three")

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text="one two three",
        section=tracked.section,
        elements=(tracked,),
        element_type="text",
    )

    pieces = split_content_unit(
        unit, WordTokenizer(), max_tokens=5
    )

    assert pieces == [unit]


def test_split_content_unit_respects_token_limit():
    tracked = make_tracked_element("one two three four five six seven")

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text=tracked.element["text"],
        section=tracked.section,
        elements=(tracked,),
        element_type="text",
    )

    pieces = split_content_unit(
        unit,
        WordTokenizer(),
        max_tokens=3,
        overlap_tokens=0,
    )

    assert len(pieces) == 3
    assert all(
        WordTokenizer().count(piece.text) <= 3
        for piece in pieces
    )


def test_split_content_unit_preserves_original_text_without_overlap():
    tracked = make_tracked_element("one two three four five six seven")

    original = tracked.element["text"]

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text=original,
        section=tracked.section,
        elements=(tracked,),
        element_type="text",
    )

    pieces = split_content_unit(
        unit,
        WordTokenizer(),
        max_tokens=3,
        overlap_tokens=0,
    )

    assert "".join(piece.text for piece in pieces) == original


def test_split_content_unit_applies_overlap():
    tracked = make_tracked_element("one two three four five six seven")

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text=tracked.element["text"],
        section=tracked.section,
        elements=(tracked,),
        element_type="text",
    )

    pieces = split_content_unit(
        unit,
        WordTokenizer(),
        max_tokens=3,
        overlap_tokens=1,
    )

    assert len(pieces) == 3
    assert pieces[0].text == "one two three "
    assert pieces[1].text == "three four five "
    assert pieces[2].text == "five six seven"


def test_split_content_unit_does_not_split_atomic_units():
    tracked = make_tracked_element(
        "one two three four five",
        element_type="command_group",
    )

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text=tracked.element["text"],
        section=tracked.section,
        elements=(tracked,),
        element_type="command_group",
        atomic=True,
    )

    pieces = split_content_unit(
        unit,
        WordTokenizer(),
        max_tokens=2,
    )

    assert len(pieces) == 1
    assert pieces[0] == unit


def test_split_content_unit_preserves_provenance():
    tracked = make_tracked_element(
        "one two three four five six",
        pages=[10, 11],
        block_ids=["b10", "b11"],
        line_ids=["l10", "l11"],
    )

    unit = ContentUnit(
        group_index=4,
        unit_index=5,
        text=tracked.element["text"],
        section=tracked.section,
        elements=(tracked,),
        element_type="text",
    )

    pieces = split_content_unit(
        unit,
        WordTokenizer(),
        max_tokens=2,
        overlap_tokens=0,
    )

    for piece in pieces:
        assert piece.group_index == 4
        assert piece.elements == (tracked,)
        assert piece.section == tracked.section


def test_split_content_unit_assigns_sequential_indices():
    tracked = make_tracked_element("one two three four five six")

    unit = ContentUnit(
        group_index=1,
        unit_index=10,
        text=tracked.element["text"],
        section=tracked.section,
        elements=(tracked,),
        element_type="text",
    )

    pieces = split_content_unit(
        unit,
        WordTokenizer(),
        max_tokens=2,
    )

    assert [piece.unit_index for piece in pieces] == [10, 11, 12]


def test_split_content_unit_rejects_invalid_limits():
    tracked = make_tracked_element("one two three four")

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text=tracked.element["text"],
        section=tracked.section,
        elements=(tracked,),
        element_type="text",
    )

    with pytest.raises(ValueError):
        split_content_unit(unit, WordTokenizer(), max_tokens=0)

    with pytest.raises(ValueError):
        split_content_unit(
            unit, WordTokenizer(), max_tokens=3, overlap_tokens=3
        )



def test_format_section_context_preserves_hierarchy_order():

    section = SectionContext(
        document_section="CHAPTER TWO",
        chapter="2",
        chapter_title="Machine Learning",
        headings=(
            "2.1 Introduction",
            "2.1.1 Supervised Learning",
        ),
    )

    result = format_section_context(section)

    assert result == (
        "CHAPTER TWO\n"
        "2\n"
        "Machine Learning\n"
        "2.1 Introduction\n"
        "2.1.1 Supervised Learning"
    )


def test_format_section_context_handles_empty_hierarchy():

    section = SectionContext()

    assert format_section_context(section) == ""


def test_enrich_chunk_content_adds_section_context():

    section = SectionContext(
        chapter_title="Machine Learning",
        headings=("2.1 Supervised Learning",),
    )

    content = "Supervised learning uses labelled data."

    result = enrich_chunk_content(content, section)

    assert result == (
        "Machine Learning\n"
        "2.1 Supervised Learning\n\n"
        "Supervised learning uses labelled data."
    )


def test_enrich_chunk_content_preserves_content_without_context():

    section = SectionContext()

    content = "Network traffic analysis."

    assert enrich_chunk_content(content, section) == content


def test_build_chunk_creates_retrieval_ready_chunk():

    tracked = make_tracked_element(
        "Intrusion detection monitors network traffic.",
        pages=[12],
        block_ids=["b12"],
        line_ids=["l12"],
    )

    unit = ContentUnit(
        group_index=3,
        unit_index=0,
        text=tracked.element["text"],
        section=SectionContext(
            chapter_title="Intrusion Detection"
        ),
        elements=(tracked,),
        element_type="text",
    )

    chunk = build_chunk(
        content_units=[unit],
        tokenizer=WordTokenizer(),
        chunk_index=5,
    )

    assert chunk.chunk_id == "chunk_000005"
    assert chunk.chunk_index == 5
    assert chunk.group_index == 3
    assert chunk.content == unit.text
    assert "Intrusion Detection" in chunk.text
    assert chunk.token_count == WordTokenizer().count(chunk.text)
    assert chunk.elements == (tracked,)


def test_build_chunk_rejects_different_semantic_groups():

    first = ContentUnit(
        group_index=1,
        unit_index=0,
        text="First paragraph.",
        section=SectionContext(),
        elements=(),
        element_type="text",
    )

    second = ContentUnit(
        group_index=2,
        unit_index=1,
        text="Second paragraph.",
        section=SectionContext(),
        elements=(),
        element_type="text",
    )

    with pytest.raises(ValueError, match="semantic group"):
        build_chunk(
            [first, second],
            WordTokenizer(),
            chunk_index=0,
        )


def test_build_chunk_rejects_different_sections():

    first = ContentUnit(
        group_index=1,
        unit_index=0,
        text="First paragraph.",
        section=SectionContext(chapter_title="Chapter One"),
        elements=(),
        element_type="text",
    )

    second = ContentUnit(
        group_index=1,
        unit_index=1,
        text="Second paragraph.",
        section=SectionContext(chapter_title="Chapter Two"),
        elements=(),
        element_type="text",
    )

    with pytest.raises(ValueError, match="section context"):
        build_chunk(
            [first, second],
            WordTokenizer(),
            chunk_index=0,
        )


def test_split_unit_to_fit_respects_enriched_token_budget():

    section = SectionContext(
        chapter_title="Intrusion Detection"
    )

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text="one two three four five six seven eight nine ten",
        section=section,
        elements=(),
        element_type="text",
    )

    tokenizer = WordTokenizer()

    pieces = split_unit_to_fit(
        unit=unit,
        tokenizer=tokenizer,
        max_tokens=7,
    )

    assert len(pieces) > 1

    for piece in pieces:
        enriched = enrich_chunk_content(
            piece.text,
            piece.section,
        )

        assert tokenizer.count(enriched) <= 7


def test_split_unit_to_fit_preserves_original_text():

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text="one two three four five six seven eight",
        section=SectionContext(),
        elements=(),
        element_type="text",
    )

    pieces = split_unit_to_fit(
        unit=unit,
        tokenizer=WordTokenizer(),
        max_tokens=3,
    )

    reconstructed = "".join(
        piece.text for piece in pieces
    )

    assert reconstructed == unit.text


def test_split_unit_to_fit_preserves_atomic_units():

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text="one two three four five six seven eight",
        section=SectionContext(),
        elements=(),
        element_type="command_group",
        atomic=True,
    )

    pieces = split_unit_to_fit(
        unit=unit,
        tokenizer=WordTokenizer(),
        max_tokens=3,
    )

    assert pieces == [unit]


def test_assemble_chunks_respects_token_budget():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=i,
            text="one two three",
            section=SectionContext(),
            elements=(),
            element_type="text",
        )
        for i in range(4)
    ]

    chunks = assemble_chunks(
        content_units=units,
        tokenizer=WordTokenizer(),
        config=ChunkingConfig(
            max_tokens=5,
            overlap_tokens=0,
            min_chunk_tokens=1,
        ),
    )

    assert len(chunks) == 4

    for chunk in chunks:
        assert chunk.token_count <= 5


def test_assemble_chunks_never_crosses_semantic_groups():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=0,
            text="first group content",
            section=SectionContext(),
            elements=(),
            element_type="text",
        ),
        ContentUnit(
            group_index=2,
            unit_index=0,
            text="second group content",
            section=SectionContext(),
            elements=(),
            element_type="text",
        ),
    ]

    chunks = assemble_chunks(
        content_units=units,
        tokenizer=WordTokenizer(),
        config=ChunkingConfig(
            max_tokens=20,
            overlap_tokens=0,
            min_chunk_tokens=1,
        ),
    )

    assert len(chunks) == 2
    assert chunks[0].group_index == 1
    assert chunks[1].group_index == 2


def test_assemble_chunks_never_crosses_section_context():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=0,
            text="chapter one content",
            section=SectionContext(chapter_title="Chapter One"),
            elements=(),
            element_type="text",
        ),
        ContentUnit(
            group_index=1,
            unit_index=1,
            text="chapter two content",
            section=SectionContext(chapter_title="Chapter Two"),
            elements=(),
            element_type="text",
        ),
    ]

    chunks = assemble_chunks(
        content_units=units,
        tokenizer=WordTokenizer(),
        config=ChunkingConfig(
            max_tokens=30,
            overlap_tokens=0,
            min_chunk_tokens=1,
        ),
    )

    assert len(chunks) == 2
    assert chunks[0].section != chunks[1].section


def test_assemble_chunks_preserves_oversized_atomic_unit():

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text="one two three four five six",
        section=SectionContext(),
        elements=(),
        element_type="command_group",
        atomic=True,
    )

    chunks = assemble_chunks(
        content_units=[unit],
        tokenizer=WordTokenizer(),
        config=ChunkingConfig(
            max_tokens=3,
            overlap_tokens=0,
            min_chunk_tokens=1,
        ),
    )

    assert len(chunks) == 1
    assert chunks[0].content == unit.text
    assert chunks[0].token_count == 6


def test_assemble_chunks_assigns_sequential_indices():

    units = [
        ContentUnit(
            group_index=i,
            unit_index=0,
            text=f"group {i} content",
            section=SectionContext(),
            elements=(),
            element_type="text",
        )
        for i in range(3)
    ]

    chunks = assemble_chunks(
        content_units=units,
        tokenizer=WordTokenizer(),
        config=ChunkingConfig(
            max_tokens=20,
            overlap_tokens=0,
            min_chunk_tokens=1,
        ),
        start_chunk_index=10,
    )

    assert [chunk.chunk_index for chunk in chunks] == [10, 11, 12]


def test_assemble_chunks_handles_empty_input():

    chunks = assemble_chunks(
        content_units=[],
        tokenizer=WordTokenizer(),
        config=ChunkingConfig(),
    )

    assert chunks == []


def test_build_overlap_units_extracts_trailing_tokens():

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text="one two three four five six seven eight",
        section=SectionContext(),
        elements=(),
        element_type="text",
    )

    overlap = build_overlap_units(
        content_units=[unit],
        tokenizer=WordTokenizer(),
        overlap_tokens=3,
    )

    assert len(overlap) == 1
    assert overlap[0].text == "six seven eight"

def test_build_overlap_units_collects_across_units():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=0,
            text="one two three four",
            section=SectionContext(),
            elements=(),
            element_type="text",
        ),
        ContentUnit(
            group_index=1,
            unit_index=1,
            text="five six seven eight",
            section=SectionContext(),
            elements=(),
            element_type="text",
        ),
    ]

    overlap = build_overlap_units(
        content_units=units,
        tokenizer=WordTokenizer(),
        overlap_tokens=6,
    )

    assert len(overlap) == 2
    assert overlap[0].text == "three four"
    assert overlap[1].text == "five six seven eight"

def test_build_overlap_units_preserves_original_order():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=i,
            text=text,
            section=SectionContext(),
            elements=(),
            element_type="text",
        )
        for i, text in enumerate(
            ["one two", "three four", "five six"]
        )
    ]

    overlap = build_overlap_units(
        content_units=units,
        tokenizer=WordTokenizer(),
        overlap_tokens=4,
    )

    assert [unit.text for unit in overlap] == [
        "three four",
        "five six",
    ]

def test_build_overlap_units_handles_zero_overlap():

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text="one two three",
        section=SectionContext(),
        elements=(),
        element_type="text",
    )

    overlap = build_overlap_units(
        content_units=[unit],
        tokenizer=WordTokenizer(),
        overlap_tokens=0,
    )

    assert overlap == []

def test_build_overlap_units_preserves_provenance():

    tracked = make_tracked_element(
        "one two three four five six",
        pages=[12],
        block_ids=["b12"],
        line_ids=["l12"],
    )

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text=tracked.element["text"],
        section=SectionContext(),
        elements=(tracked,),
        element_type="text",
    )

    overlap = build_overlap_units(
        content_units=[unit],
        tokenizer=WordTokenizer(),
        overlap_tokens=2,
    )

    assert overlap[0].text == "five six"
    assert overlap[0].elements == (tracked,)

def test_build_overlap_units_preserves_atomic_units():

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text="one two three",
        section=SectionContext(),
        elements=(),
        element_type="command_group",
        atomic=True,
    )

    overlap = build_overlap_units(
        content_units=[unit],
        tokenizer=WordTokenizer(),
        overlap_tokens=3,
    )

    assert overlap == [unit]

def test_build_overlap_units_does_not_partially_copy_atomic_unit():

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text="one two three four",
        section=SectionContext(),
        elements=(),
        element_type="command_group",
        atomic=True,
    )

    overlap = build_overlap_units(
        content_units=[unit],
        tokenizer=WordTokenizer(),
        overlap_tokens=2,
    )

    assert overlap == []

def test_build_overlap_units_rejects_different_groups():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=0,
            text="one two",
            section=SectionContext(),
            elements=(),
            element_type="text",
        ),
        ContentUnit(
            group_index=2,
            unit_index=0,
            text="three four",
            section=SectionContext(),
            elements=(),
            element_type="text",
        ),
    ]

    with pytest.raises(ValueError, match="semantic group"):
        build_overlap_units(
            content_units=units,
            tokenizer=WordTokenizer(),
            overlap_tokens=2,
        )


def test_build_overlap_units_rejects_different_sections():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=0,
            text="one two",
            section=SectionContext(chapter_title="Chapter One"),
            elements=(),
            element_type="text",
        ),
        ContentUnit(
            group_index=1,
            unit_index=1,
            text="three four",
            section=SectionContext(chapter_title="Chapter Two"),
            elements=(),
            element_type="text",
        ),
    ]

    with pytest.raises(ValueError, match="section context"):
        build_overlap_units(
            content_units=units,
            tokenizer=WordTokenizer(),
            overlap_tokens=2,
        )



def test_assemble_chunks_applies_overlap():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=i,
            text=f"one two three four {i}",
            section=SectionContext(),
            elements=(),
            element_type="text",
        )
        for i in range(3)
    ]

    chunks = assemble_chunks(
        content_units=units,
        tokenizer=WordTokenizer(),
        config=ChunkingConfig(
            max_tokens=9,
            overlap_tokens=2,
            min_chunk_tokens=1,
        ),
    )

    assert len(chunks) >= 2

    # The final two tokens of the first chunk's content
    # should appear at the beginning of the next chunk.
    assert chunks[1].content.startswith(
        chunks[0].content.split()[-2]
    )


def test_assemble_chunks_overlap_respects_token_budget():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=i,
            text=f"one two three four {i}",
            section=SectionContext(),
            elements=(),
            element_type="text",
        )
        for i in range(4)
    ]

    chunks = assemble_chunks(
        content_units=units,
        tokenizer=WordTokenizer(),
        config=ChunkingConfig(
            max_tokens=10,
            overlap_tokens=3,
            min_chunk_tokens=1,
        ),
    )

    assert all(
        chunk.token_count <= 10
        for chunk in chunks
    )


def test_assemble_chunks_does_not_overlap_across_groups():

    units = [
        ContentUnit(
            group_index=1,
            unit_index=0,
            text="first group content",
            section=SectionContext(),
            elements=(),
            element_type="text",
        ),
        ContentUnit(
            group_index=2,
            unit_index=0,
            text="second group content",
            section=SectionContext(),
            elements=(),
            element_type="text",
        ),
    ]

    chunks = assemble_chunks(
        content_units=units,
        tokenizer=WordTokenizer(),
        config=ChunkingConfig(
            max_tokens=20,
            overlap_tokens=2,
            min_chunk_tokens=1,
        ),
    )

    assert len(chunks) == 2
    assert chunks[0].group_index == 1
    assert chunks[1].group_index == 2

    assert "first group" not in chunks[1].content




def test_oversized_code_splits_at_line_boundaries():
    tracked = make_tracked_element(
        "alpha beta\n"
        "gamma delta\n"
        "epsilon zeta\n"
        "eta theta\n",
    )

    original = tracked.element["text"]

    unit = ContentUnit(
        group_index=1,
        unit_index=5,
        text=original,
        section=tracked.section,
        elements=(tracked,),
        element_type="code",
        atomic=False,
    )

    pieces = split_content_unit(
        unit,
        WordTokenizer(),
        max_tokens=3,
        overlap_tokens=0,
    )

    assert len(pieces) == 4

    assert "".join(piece.text for piece in pieces) == original

    assert all(
        WordTokenizer().count(piece.text) <= 3
        for piece in pieces
    )

    assert [piece.unit_index for piece in pieces] == [
        5, 6, 7, 8
    ]

    assert all(piece.atomic is False for piece in pieces)


def test_oversized_code_preserves_provenance():
    tracked = make_tracked_element(
        "alpha beta\n"
        "gamma delta\n"
        "epsilon zeta\n",
        pages=[10, 11],
        block_ids=["b10", "b11"],
        line_ids=["l10", "l11"],
    )

    unit = ContentUnit(
        group_index=4,
        unit_index=0,
        text=tracked.element["text"],
        section=tracked.section,
        elements=(tracked,),
        element_type="code",
        atomic=False,
    )

    pieces = split_content_unit(
        unit,
        WordTokenizer(),
        max_tokens=2,
    )

    for piece in pieces:
        assert piece.elements == (tracked,)
        assert piece.section == tracked.section
        assert piece.group_index == 4


def test_oversized_single_code_line_is_reported():
    tracked = make_tracked_element(
        "alpha beta gamma delta epsilon\n"
    )

    unit = ContentUnit(
        group_index=1,
        unit_index=0,
        text=tracked.element["text"],
        section=tracked.section,
        elements=(tracked,),
        element_type="code",
        atomic=False,
    )

    with pytest.raises(ValueError, match="Code line"):
        split_content_unit(
            unit,
            WordTokenizer(),
            max_tokens=2,
        )
