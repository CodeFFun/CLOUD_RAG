from dataclasses import dataclass, asdict
import hashlib
import uuid
import json
from nltk.tokenize import sent_tokenize
from pathlib import Path

@dataclass(frozen=True)
class metadata:
    """metadata for document to search with the metadata"""
    chunk_id: str
    source_id: str
    chunk_index: int
    title: str
    publication_date: str
    author: str
    category: str
    source: str | None = None
    url: str | None = None
    permission: str | None = None
    section: str = ""               # heading path inside the source, "A > B"
    file_type: str = ""
    content_hash: str = ""          # sha256 of the chunk text
    source_hash: str = ""           # sha256 of the whole source file


# Fixed namespace so the same source/chunk always gets the same UUID, on any machine.
ID_NAMESPACE = uuid.UUID("6f1c2a52-3b8e-4d7a-9a4e-2c5d8b7e1f30")

def word_count(text: str) -> int:
    return len(text.split())


def merge_small_sections(sections, min_words=100):
    """Merge sections shorter than min_words into the next section.

    The small section's heading is kept as a line inside the merged text,
    so its context is not lost. A small section at the very end is merged
    into the previous one instead.
    """
    merged = []
    carry = ""  # text from small sections waiting to be merged forward

    for heading_path, text in sections:
        text = text.strip()
        if not text:
            continue
        if carry:
            text = carry + "\n" + text
            carry = ""
        if word_count(text) < min_words:
            heading_line = " > ".join(heading_path)
            carry = f"{heading_line}\n{text}" if heading_line else text
            continue
        merged.append((heading_path, text))

    if carry:
        if merged:
            last_path, last_text = merged[-1]
            merged[-1] = (last_path, last_text + "\n" + carry)
        else:  # the whole document is small: keep it as one section
            merged.append(([], carry))

    return merged

def chunk_by_section_and_sentence(sections, doc_title, target_words=500, min_words=100):
    """Chunk text by dividing them by section if exists and grouping sentences to target word count.

    Args:
        text: Document text to chunk
        target_words: Target words per chunk (default 500)
        min_words: Minimum words for valid chunk (default 100)
        sections: List of sections name

    Returns:
        List of text chunks"""
    return [text for _, text in chunk_sections_with_paths(sections, doc_title, target_words, min_words)]


def chunk_sections_with_paths(sections, doc_title, target_words=500, min_words=100):
    """Same chunking as chunk_by_section_and_sentence, but each chunk comes
    with the heading path of the section it came from.

    Returns:
        List of (heading_path, chunk_text)"""
    chunks = []

    for heading_path, text in merge_small_sections(sections, min_words):
        path = " > ".join([doc_title, *heading_path])
        prefix = f"{path}\n"
        budget = target_words - word_count(prefix)  # the prefix counts toward the limit

        section_chunks = []
        current_chunk, current_count = [], 0

        for sentence in sent_tokenize(text):
            sentence_words = word_count(sentence)
            if current_chunk and current_count + sentence_words > budget:
                section_chunks.append(" ".join(current_chunk))
                current_chunk, current_count = [], 0
            current_chunk.append(sentence)
            current_count += sentence_words

        # Section ended: flush what is left (runs once, after the loop).
        if current_chunk:
            leftover = " ".join(current_chunk)
            if section_chunks and current_count < min_words:
                section_chunks[-1] += " " + leftover  # too small alone: attach to previous chunk
            else:
                section_chunks.append(leftover)

        chunks.extend((heading_path, prefix + c) for c in section_chunks)

    return chunks


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_source_id(source: str) -> str:
    """Stable ID of a source document, from its location (file path or URL).

    The same file keeps the same source_id when its content changes, so a
    re-ingest can find and replace that document's old chunks.
    """
    if "://" not in source:  # local file: use its absolute path as a file:// URI
        source = Path(source).resolve().as_uri()
    return str(uuid.uuid5(ID_NAMESPACE, source))


def make_chunk_id(source_id: str, chunk_index: int, text: str) -> str:
    """Stable ID of a chunk: same source + position + text gives the same ID,
    so re-ingesting an unchanged file upserts instead of duplicating."""
    return str(uuid.uuid5(ID_NAMESPACE, f"{source_id}:{chunk_index}:{_sha256_text(text)}"))


def build_chunk_records(documents, category="", permission=None, target_words=500, min_words=100):
    """Chunk documents and attach stable IDs and source metadata to every chunk.

    Args:
        documents: output of read_pdf_data.get_data_from_file
        category, permission: stored on every chunk of these documents

    Returns:
        List of {"id": chunk_id, "text": chunk_text, "metadata": {...}}, ready
        to embed and upsert into the vector DB (use "id" as the point/vector ID).
    """
    records = []
    for doc in documents:
        source = doc["source"]
        is_url = "://" in source
        source_id = make_source_id(source)
        source_hash = "" if is_url else _sha256_file(source)
        url = source if is_url else Path(source).resolve().as_uri()

        chunks = chunk_sections_with_paths(doc["sections"], doc["title"], target_words, min_words)
        for index, (heading_path, text) in enumerate(chunks):
            meta = metadata(
                chunk_id=make_chunk_id(source_id, index, text),
                source_id=source_id,
                chunk_index=index,
                title=doc["title"],
                publication_date=doc.get("publication_date", ""),
                author=doc.get("author", ""),
                category=category,
                source=source,
                url=url,
                permission=permission,
                section=" > ".join(heading_path),
                file_type=doc.get("file_type", ""),
                content_hash=_sha256_text(text),
                source_hash=source_hash,
            )
            records.append({"id": meta.chunk_id, "text": text, "metadata": asdict(meta)})
    return records


def store_chunks(records, store_path="dummy_data/chunks.jsonl"):
    """Save chunk records to a JSONL file, one record per line.

    Re-storing a document replaces its old chunks: every record in the file
    whose source_id is in the new batch is dropped before the new ones are
    written, so the store never holds stale or duplicate chunks.

    Returns:
        (added, removed): IDs that are new in the store and IDs that were dropped.
        Use these to upsert/delete the same chunks in the vector DB.
    """
    store_path = Path(store_path)
    existing = []
    if store_path.exists():
        with open(store_path, encoding="utf-8") as f:
            existing = [json.loads(line) for line in f if line.strip()]

    new_sources = {r["metadata"]["source_id"] for r in records}
    new_ids = {r["id"] for r in records}
    kept = [r for r in existing if r["metadata"]["source_id"] not in new_sources]
    old_ids = {r["id"] for r in existing if r["metadata"]["source_id"] in new_sources}

    # Write to a temp file then swap, so a crash never leaves a half-written store.
    store_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = store_path.with_suffix(store_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for r in kept + records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_path.replace(store_path)

    return sorted(new_ids - old_ids), sorted(old_ids - new_ids)



