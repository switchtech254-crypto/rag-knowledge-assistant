
"""
Structure-aware document chunking.

Current responsibilities:
- Identify table-of-contents entries.
- Reconstruct document section hierarchy.
- Track section context for every structured element.
- Preserve the original structured elements.

Future responsibilities:
- Semantically group related elements.
- Split oversized content using token boundaries.
- Generate chunks with complete provenance.
"""

import re
from dataclasses import dataclass
from typing import Any, Mapping


# ---------------------------------------------------------------------
# HEADING PATTERNS
# ---------------------------------------------------------------------

CHAPTER_PATTERN = re.compile(
    r"^\s*CHAPTER\s+"
    r"(?:[IVXLCDM]+|\d+|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN)"
    r"\s*$",
    re.IGNORECASE,
)

NUMBERED_HEADING_PATTERN = re.compile(
    r"^\s*(\d+(?:\.\d+)+)\s+(.+?)\s*$"
)

APPENDIX_PATTERN = re.compile(
    r"^\s*APPENDIX\s+[A-Z]\s*[:\-–]?\s*(.*)$",
    re.IGNORECASE,
)

TOC_LEADER_PATTERN = re.compile(
    r"(?:\.{3,}|…{2,}|·{3,})\s*\d+\s*$"
)

TOP_LEVEL_HEADINGS = {
    "REFERENCES",
    "APPENDICES",
}


# ---------------------------------------------------------------------
# DATA STRUCTURES
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class SectionContext:
    """
    Represents the section hierarchy active at a particular element.
    """

    document_section: str | None = None
    chapter: str | None = None
    chapter_title: str | None = None
    appendix: str | None = None
    appendix_title: str | None = None
    headings: tuple[str, ...] = ()

    @property
    def hierarchy(self) -> tuple[str, ...]:
        parts = []

        if self.document_section:
            parts.append(self.document_section)

        if self.chapter:
            parts.append(self.chapter)

        if self.chapter_title:
            parts.append(self.chapter_title)

        if self.appendix:
            parts.append(self.appendix)

        if self.appendix_title:
            parts.append(self.appendix_title)

        parts.extend(self.headings)

        return tuple(parts)

    @property
    def current_heading(self) -> str | None:
        if self.headings:
            return self.headings[-1]

        if self.appendix_title:
            return self.appendix_title

        if self.appendix:
            return self.appendix

        if self.chapter_title:
            return self.chapter_title

        if self.chapter:
            return self.chapter

        return self.document_section

    

@dataclass(frozen=True)
class TrackedElement:
    """
    An original structured element paired with its section context.

    The original element is not modified.
    """

    element: Mapping[str, Any]
    section: SectionContext
    ignored_as_toc: bool = False



# ---------------------------------------------------------------------
# TABLE OF CONTENTS DETECTION
# ---------------------------------------------------------------------

def is_toc_entry(element: Mapping[str, Any]) -> bool:
    """
    Identify heading and text elements that belong to a table of contents.

    Evidence:
    - Dotted or ellipsis leaders.
    - A trailing printed page number.
    - Every non-empty line in the element follows the TOC pattern.

    Text elements may contain multiple TOC entries.
    Original element content is never modified.
    """

    element_type = element.get("element_type")

    if element_type not in {"heading", "text"}:
        return False

    text = element.get("text", "").strip()

    if not text:
        return False

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        return False

    # An element is classified as TOC only when every
    # non-empty line has a dotted leader and trailing page number.
    return all(
        TOC_LEADER_PATTERN.search(line)
        for line in lines
    )






@dataclass(frozen=True)
class SemanticGroup:
    """
    A collection of related tracked elements

    The original structured elements are retained through their TrackElement refrences. No source element is modified
    """

    group_index: int
    section: SectionContext
    elements: tuple[TrackedElement, ...]

    @property
    def element_count(self) -> int:
        return len(self.elements)

    @property
    def source_pages(self) -> tuple[int, ...]:
        """
        Return unique source pages in their original encounter order
        """
        pages = []

        for tracked in self.elements:
            for page in tracked.element.get("source_pages", []):
                if page not in pages:
                    pages.append(page)

        return tuple(pages)

    @property
    def source_block_ids(self) -> tuple[str, ...]:
        """
        Return unique source block IDs in encounter order
        """

        block_ids = []

        for tracked in self.elements:
            for block_id in tracked.element.get("source_block_ids", []):
                if block_id not in block_ids:
                    block_ids.append(block_id)

        return tuple(block_ids)

    @property
    def source_line_ids(self) -> tuple[str, ...]:
        """
        Return unique source line IDs in encounter order
        """

        line_ids = []

        for tracked in self.elements:
            for line_id in tracked.element.get("source_line_ids", []):
                if line_id not in line_ids:
                    line_ids.append(line_id)

        return tuple(line_ids)

# ---------------------------------------------------------------------
# SECTION TRACKER
# ---------------------------------------------------------------------

class SectionTracker:
    """
    Maintains document hierarchy while traversing structured elements.

    Supports:
    - Chapters.
    - Chapter titles.
    - Numbered sections and subsections.
    - Appendices.
    - References and appendices headings.
    - Other unnumbered headings.

    TOC entries must be filtered before calling update().
    """

    def __init__(self):
        self.chapter: str | None = None
        self.chapter_title: str | None = None

        self.appendix: str | None = None
        self.appendix_title: str | None = None

        self.numbered_headings: list[str] = []
        self.other_heading: str | None = None

        self.document_section: str | None = None

    def current_context(self) -> SectionContext:
        """
        Return an immutable snapshot of the current hierarchy.
        """

        headings = list(self.numbered_headings)

        if self.other_heading:
            headings.append(self.other_heading)

        return SectionContext(
            document_section=self.document_section,
            chapter=self.chapter,
            chapter_title=self.chapter_title,
            appendix=self.appendix,
            appendix_title=self.appendix_title,
            headings=tuple(headings),
        )

    def update(self, heading_text: str) -> SectionContext:
        """
        Update the current hierarchy using a new body heading.

        Returns the updated section context.
        """

        heading = heading_text.strip()

        if not heading:
            return self.current_context()

        normalized = heading.upper()

        # -------------------------------------------------------------
        # 1. CHAPTER HEADINGS
        # -------------------------------------------------------------

        if CHAPTER_PATTERN.match(heading):
            self.chapter = heading
            self.chapter_title = None

            self.appendix = None
            self.appendix_title = None

            self.numbered_headings.clear()
            self.other_heading = None

            self.document_section = None

            return self.current_context()

        # -------------------------------------------------------------
        # 2. APPENDIX HEADINGS
        # -------------------------------------------------------------

        appendix_match = APPENDIX_PATTERN.match(heading)

        if appendix_match:
            self.appendix = heading
            self.appendix_title = None

            self.chapter = None
            self.chapter_title = None

            self.numbered_headings.clear()
            self.other_heading = None

            return self.current_context()

        # -------------------------------------------------------------
        # 3. TOP-LEVEL DOCUMENT HEADINGS
        # -------------------------------------------------------------

        if normalized in TOP_LEVEL_HEADINGS:
            self.chapter = None
            self.chapter_title = None

            self.appendix = None
            self.appendix_title = None

            self.document_section = heading

            self.numbered_headings.clear()
            self.other_heading = None

            return self.current_context()

        # -------------------------------------------------------------
        # 4. NUMBERED HEADINGS
        # -------------------------------------------------------------

        numbered_match = NUMBERED_HEADING_PATTERN.match(heading)

        if numbered_match:
            numbering = numbered_match.group(1)
            title = numbered_match.group(2)

            # components = numbering.split(".")

            # # 2.1 has depth 1.
            # # 2.2.1 has depth 2.
            # # 4.2.2.1 has depth 3.
            # depth = len(components) - 1

            # # Remove headings at the same or deeper level.
            # self.numbered_headings = (
            #     self.numbered_headings[:depth]
            # )

            components = numbering.split(".")

            # 2.1 has depth 1.
            # 2.2.1 has depth 2.
            # 4.2.2.1 has depth 3.
            depth = len(components) - 1

            # Remove headings at the same or deeper level.
            # Retain only the parent headings.
            self.numbered_headings = (
                self.numbered_headings[:depth - 1]
            )


            self.numbered_headings.append(
                f"{numbering} {title}"
            )

            self.other_heading = None

            return self.current_context()

        # -------------------------------------------------------------
        # 5. CHAPTER TITLE
        # -------------------------------------------------------------

        if (
            self.chapter
            and self.chapter_title is None
            and heading.isupper()
        ):
            self.chapter_title = heading
            self.other_heading = None

            return self.current_context()

        # -------------------------------------------------------------
        # 6. OTHER UNNUMBERED HEADINGS
        # -------------------------------------------------------------

        # We cannot safely infer a numeric depth for every unnumbered
        # heading. Keep it as a separate contextual heading instead.
        self.other_heading = heading

        return self.current_context()


# ---------------------------------------------------------------------
# DOCUMENT SECTION TRACKING
# ---------------------------------------------------------------------

def track_document_sections(
    elements: list[Mapping[str, Any]],
) -> list[TrackedElement]:
    """
    Traverse structured elements and attach section context.

    TOC entries are retained in the output but do not update
    the document hierarchy.

    The original elements remain unchanged.
    """

    tracker = SectionTracker()

    tracked_elements = []

    for element in elements:

        if is_toc_entry(element):
            tracked_elements.append(
                TrackedElement(
                    element=element,
                    section=tracker.current_context(),
                    ignored_as_toc=True,
                )
            )

            continue

        if element.get("element_type") == "heading":
            context = tracker.update(
                element.get("text", "")
            )
        else:
            context = tracker.current_context()

        tracked_elements.append(
            TrackedElement(
                element=element,
                section=context,
            )
        )

    return tracked_elements


#---------------------------------------------------
# SEMANTIC GROUPING
#---------------------------------------------------

def group_semantic_elements(tracked_elements: list[TrackedElement], ) -> list[SemanticGroup]:
    """
    Group tracked document elements into structurally coherent units

    Grouping rules:
    - A new heading ends the current semantic group
    - Consecutive headings are collected together
    - Pending headings are attached to the next content element
    - COntent elements join the active semantic group
    - TOC entries are exluded
    - Tables, code, and command groups remain intact 
    - Trailing heading-nly sequences are preserved

    Original structured elements are never modified
    """

    groups: list[SemanticGroup] = []

    pending_headings: list[TrackedElement] = []
    current_elements: list[TrackedElement] = []

    current_section: SectionContext | None = None

    def flush_current_group() -> None:
        """
        Finalize the active group and reset its state 
        """

        nonlocal current_elements
        nonlocal current_section

        if not current_elements:
            return

        assert current_section is not None

        groups.append(
            SemanticGroup(
                group_index=len(groups) + 1,
                section=current_section,
                elements=tuple(current_elements),
            )
        )

        current_elements = []
        current_section = None

    for tracked in tracked_elements:
        #------------------------------------------
        # 1. EXCLUDE TABLE OF CONTENTS ENTRIES
        # -----------------------------------------

        if tracked.ignored_as_toc:
            continue

        element = tracked.element
        element_type = element.get("element_type")

        #--------------------------------------------
        # 2. HANDLE HEADINGS
        # -------------------------------------------

        if element_type == "heading":

            #finish the previous section's content
            flush_current_group()

            #collect consecutive headings
            #they will be attached to the next content element
            pending_headings.append(tracked)

            continue
        
        
        # --------------------------------------------
        # 3. HANDLE ATOMIC CONTENT ELEMENTS
        # --------------------------------------------

        if element_type in {"command_group", "code"}:

            # Attach pending headings to the first following
            # content element.
            if pending_headings:
                current_elements.extend(pending_headings)
                current_section = pending_headings[-1].section
                pending_headings.clear()

            elif not current_elements:
                current_section = tracked.section

            # Add the atomic element.
            current_elements.append(tracked)

            # Finalize immediately so it gets its own group.
            flush_current_group()

            continue

        # --------------------------------------------
        # 4. HANDLE NORMAL CONTENT ELEMENTS
        # --------------------------------------------

        if not current_elements:

            if pending_headings:
                current_elements.extend(pending_headings)
                current_section = pending_headings[-1].section
                pending_headings.clear()

            else:
                current_section = tracked.section

        current_elements.append(tracked)



    #---------------------------------------
    #4. HANDLE REMAINING HEADS
    #---------------------------------------
    
    if pending_headings:
        #preserve headings at the end of the document even when no following content element exists
        current_elements.extend(pending_headings)
    
        current_section  = pending_headings[-1].section
    
        pending_headings.clear()
    
    #--------------------------------------------
    #5. FLUSH THE FINAL GROUP
    #--------------------------------------------
    
    flush_current_group()
    
    return groups





@dataclass(frozen=True)
class Chunk:
    """
    A retrieval-ready document chunk.

    Retains the original tracked elements and their provenance.
    """

    chunk_id: str
    chunk_index: int
    group_index: int

    # Content before contextual enrichment.
    content: str

    # Final text supplied to the embedding model.
    text: str

    token_count: int

    section: SectionContext

    # Original source elements represented in this chunk.
    elements: tuple[TrackedElement, ...]

    @property
    def source_pages(self) -> tuple[int, ...]:
        pages = []

        for tracked in self.elements:
            for page in tracked.element.get("source_pages", []):
                if page not in pages:
                    pages.append(page)

        return tuple(pages)

    @property
    def source_block_ids(self) -> tuple[str, ...]:
        block_ids = []

        for tracked in self.elements:
            for block_id in tracked.element.get(
                "source_block_ids", []
            ):
                if block_id not in block_ids:
                    block_ids.append(block_id)

        return tuple(block_ids)

    @property
    def source_line_ids(self) -> tuple[str, ...]:
        line_ids = []

        for tracked in self.elements:
            for line_id in tracked.element.get(
                "source_line_ids", []
            ):
                if line_id not in line_ids:
                    line_ids.append(line_id)

        return tuple(line_ids)

    @property
    def element_types(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                tracked.element.get("element_type", "unknown")
                for tracked in self.elements
            )
        )




@dataclass(frozen=True)
class ChunkingConfig:
    """
    Configuration for token-budget chunking.
    """

    max_tokens: int = 500
    overlap_tokens: int = 50
    min_chunk_tokens: int = 100

    def __post_init__(self):
        if self.max_tokens <= 0:
            raise ValueError(
                "max_tokens must be greater than zero"
            )

        if self.overlap_tokens < 0:
            raise ValueError(
                "overlap_tokens cannot be negative"
            )

        if self.overlap_tokens >= self.max_tokens:
            raise ValueError(
                "overlap_tokens must be smaller than max_tokens"
            )

        if self.min_chunk_tokens <= 0:
            raise ValueError(
                "min_chunk_tokens must be greater than zero"
            )

        if self.min_chunk_tokens > self.max_tokens:
            raise ValueError(
                "min_chunk_tokens cannot exceed max_tokens"
            )
