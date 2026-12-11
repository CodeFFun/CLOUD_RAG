
from collections import Counter
from pathlib import Path
import json
import re
import unicodedata
import fitz
from chunking_data import word_count, metadata


SUPPORTED_EXTENSIONS = {".pdf"}
BOLD_FLAG = 1 << 4  # PyMuPDF span flag for bold text


def _is_bold(span) -> bool:
    return bool(span["flags"] & BOLD_FLAG) or "bold" in span["font"].lower()


def _pdf_lines(doc):
    """Yield (text, size, bold) for every text line of the PDF.

    size is the line's largest span size (rounded to 0.5); bold is True only
    when every non-blank span of the line is bold.
    """
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:  # skip images
                continue
            for line in block["lines"]:
                if abs(line["dir"][1]) > 0.01:  # rotated text (e.g. arXiv sidebar)
                    continue
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                # NFKC turns typographic ligatures (ﬁ, ﬂ, ﬀ) back into plain letters,
                # so "aﬀine" is searchable as "affine". NUL characters (from broken
                # font encodings) are not allowed in Postgres text.
                text = unicodedata.normalize("NFKC", "".join(s["text"] for s in line["spans"]))
                text = text.replace("\x00", "").strip()
                if not text:
                    continue
                size = round(max(s["size"] for s in spans) * 2) / 2
                bold = all(_is_bold(s) for s in spans)
                yield text, size, bold


def _body_font_size(lines) -> float:
    """Most common font size, weighted by number of characters."""
    sizes = Counter()
    for text, size, _ in lines:
        sizes[size] += len(text)
    return sizes.most_common(1)[0][0] if sizes else 0.0


CAPTION_RE = re.compile(r"^(figure|fig\.|table|algorithm)\s*\d", re.IGNORECASE)
NUMBERING_RE = re.compile(r"^[\dIVX]+(\.\d+)*\.?\s+")  # "2.1 ", "IV. "
BODY_START = {"abstract", "introduction"}


def _normalize(text: str) -> str:
    return " ".join(NUMBERING_RE.sub("", text).lower().split())


def _is_heading(text, size, bold, body_size, max_heading_words=15) -> bool:
    """A heading is a short, bold line at least as big as the body font,
    or any short line clearly bigger than the body font."""
    if word_count(text) > max_heading_words:
        return False
    if sum(c.isalpha() for c in text) < 2:  # page numbers, "a"/"b" panel labels
        return False
    if CAPTION_RE.match(text):  # bold "Figure 1:" captions are not sections
        return False
    return (bold and size >= body_size) or size >= body_size + 2


def _join_line(buffer: str, line: str) -> str:
    """Append a line to a text buffer, repairing hyphenated line breaks."""
    if not buffer:
        return line
    if buffer.endswith("-"):
        return buffer[:-1] + line
    return buffer + " " + line


def extract_pdf_sections(pdf_path):
    """Split a PDF into (heading_path, text) sections using font size and bold.

    heading_path is the list of headings from the outermost to the current
    one, e.g. ["2 Method", "2.1 Data"]. Heading levels come from font size:
    a heading closes every open heading of the same or smaller size.

    Returns:
        (title, sections)
    """
    with fitz.open(pdf_path) as doc:
        lines = list(_pdf_lines(doc))
        meta_title = (doc.metadata or {}).get("title", "").strip()

    body_size = _body_font_size(lines)
    title = meta_title
    if not title and lines:  # fall back to the biggest text on the first lines
        top = lines[:30]
        biggest = max(size for _, size, _ in top)
        title = " ".join(t for t, s, _ in top if s == biggest)
    title = title or Path(pdf_path).stem

    sections = []
    stack = []          # open headings: [(size, heading_text), ...]
    text = ""           # body text of the current section
    last_was_heading = False
    body_started = False

    for line, size, bold in lines:
        if _is_heading(line, size, bold, body_size):
            # A heading split over several lines: extend the previous heading.
            if last_was_heading and stack and stack[-1][0] == size and not text:
                stack[-1] = (size, stack[-1][1] + " " + line)
                continue
            if text.strip():
                sections.append(([h for _, h in stack], text.strip()))
            text = ""
            if not body_started and _normalize(line) in BODY_START:
                # Bold title/author/affiliation lines before the Abstract are
                # front matter, not parents of the real sections.
                body_started = True
                stack = []
            while stack and stack[-1][0] <= size:
                stack.pop()
            stack.append((size, line))
            last_was_heading = True
        else:
            text = _join_line(text, line)
            last_was_heading = False

    if text.strip():
        sections.append(([h for _, h in stack], text.strip()))

    # The title usually shows up as the first heading: drop it from the paths.
    sections = [
        (path[1:] if path and _normalize(path[0]) == _normalize(title) else path, body)
        for path, body in sections
    ]
    return title, sections


def _pdf_date_to_iso(value: str | None) -> str:
    """Convert a PDF date like 'D:20240423120000Z' to '2024-04-23' ('' if absent)."""
    m = re.match(r"(?:D:)?(\d{4})(\d{2})?(\d{2})?", value or "")
    if not m:
        return ""
    year, month, day = m.group(1), m.group(2) or "01", m.group(3) or "01"
    return f"{year}-{month}-{day}"


def _pdf_info(pdf_path) -> dict:
    """Author and publication date from the PDF's metadata."""
    with fitz.open(pdf_path) as doc:
        meta = doc.metadata or {}
    return {
        "author": (meta.get("author") or "").strip(),
        "publication_date": _pdf_date_to_iso(meta.get("creationDate") or meta.get("modDate")),
    }


MANIFEST_FIELDS = ("doc_id", "version", "version_id", "effective_from", "effective_until",
                   "supersedes", "is_current", "category", "allowed")


def load_manifest(manifest_path):
    """file name -> manifest entry (version, effective dates, access groups).

    The manifest (data/corpus.json) lists every PDF with:
        doc_id, version, version_id ("returns-refunds@3.0"), effective_from,
        effective_until (null while current), supersedes, is_current,
        category, allowed (access groups, e.g. ["anyone"], ["group:support"])
    """
    if not manifest_path or not Path(manifest_path).exists():
        return {}
    with open(manifest_path, encoding="utf-8") as f:
        entries = json.load(f)
    return {Path(entry["path"]).name: entry for entry in entries}


def get_data_from_file(path, manifest_path=None):
    """Read every supported file in a folder and split it into sections.

    Args:
        path: folder to scan (a single file path also works). Only PDFs are
            supported for now; other files are skipped.
        manifest_path: optional corpus.json. Each PDF's manifest entry (version,
            effective dates, access groups) is attached to its document, so it
            ends up on every chunk. A PDF missing from the manifest is skipped:
            without access groups it is unsafe to serve.

    Returns:
        List of dicts, one per file:
            {"source": str, "title": str, "file_type": str,
             "author": str, "publication_date": str,
             "sections": [(heading_path, text), ...],
             + the manifest fields when a manifest is given}
        Pass doc["sections"] and doc["title"] to chunk_by_section_and_sentence.
    """
    root = Path(path)
    items = [root] if root.is_file() else sorted(root.iterdir())
    manifest = load_manifest(manifest_path)
    documents = []

    for item in items:
        if not item.is_file() or item.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        entry = manifest.get(item.name)
        if manifest and entry is None:
            print(f"Skipping {item.name}: not listed in the manifest")
            continue
        try:
            title, sections = extract_pdf_sections(item)
            info = _pdf_info(item)
        except Exception as e:  # a broken file must not stop the whole folder
            print(f"Skipping {item.name}: {e}")
            continue
        doc = {
            "source": str(item),
            "title": title,
            "file_type": item.suffix.lower().lstrip("."),
            "sections": sections,
            **info,
        }
        if entry:
            doc.update({field: entry.get(field) for field in MANIFEST_FIELDS})
            # The manifest's effective date is the document's publication date.
            doc["publication_date"] = entry.get("effective_from") or doc["publication_date"]
        documents.append(doc)

    return documents