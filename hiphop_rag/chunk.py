"""Section-aware chunking.

Each article is split on its headings first, so a chunk never mixes
"Recording" with "Reception". Long sections are then packed into chunks of
about cfg.chunk_words words, breaking on paragraph boundaries where possible,
with some overlap so a fact that spans a boundary still lands in one chunk.

The text that gets embedded starts with "Title > Section", which gives each
chunk its context: a paragraph that only says "the album" is otherwise
anonymous to the embedding model.
"""
import json
import re

from .config import Config

HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")

# Sections with no useful prose (or only tables, which extracts drop anyway)
SKIP = {"references", "external links", "see also", "notes", "further reading",
        "citations", "sources", "bibliography", "footnotes", "charts",
        "weekly charts", "year-end charts", "certifications",
        "certifications and sales", "release history", "accolades"}
# Mostly lists of names: kept, but tagged so they can be filtered or moved to
# a database in phase 3
STRUCTURED = {"track listing", "personnel", "credits", "sample credits",
              "discography", "production discography", "albums", "singles"}


def split_sections(text: str) -> list[tuple[list[str], str]]:
    """Return [(section_path, body)], skipping SKIP sections and their children."""
    sections: list[tuple[list[str], list[str]]] = [([], [])]
    path: list[str] = []
    skip_level: int | None = None
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            level = len(m.group(1))  # 2 for ==, 3 for ===, ...
            name = m.group(2)
            depth = level - 2
            path = path[:depth] + [name]
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and name.lower() in SKIP:
                skip_level = level
            sections.append((list(path), []))
            continue
        if skip_level is None:
            sections[-1][1].append(line)
    out = []
    for p, lines in sections:
        body = "\n".join(lines).strip()
        if body:
            out.append((p, body))
    return out


def pack(body: str, max_words: int, overlap: int) -> list[str]:
    """Pack paragraphs into chunks of about max_words, with word overlap."""
    # Plain-text extracts put one paragraph per line
    words_by_para = [p.split() for p in body.splitlines() if p.strip()]
    # Break up any single paragraph longer than max_words
    pieces: list[list[str]] = []
    step = max(1, max_words - overlap)
    for words in words_by_para:
        if len(words) <= max_words:
            pieces.append(words)
        else:
            pieces.extend(words[i:i + max_words] for i in range(0, len(words), step))

    chunks: list[list[str]] = []
    current: list[str] = []
    for words in pieces:
        if current and len(current) + len(words) > max_words:
            chunks.append(current)
            carry = current[-overlap:] if overlap else []
            # Pieces cut from one long paragraph already overlap each other,
            # so only carry overlap forward if it still fits
            current = carry if len(carry) + len(words) <= max_words else []
        current = current + words
    if current:
        chunks.append(current)
    return [" ".join(c) for c in chunks]


def chunk_page(page: dict, cfg: Config) -> list[dict]:
    chunks = []
    for path, body in split_sections(page["text"]):
        section = " > ".join(path) if path else "Introduction"
        leaf = path[-1].lower() if path else ""
        kind = "structured" if leaf in STRUCTURED else "prose"
        for text in pack(body, cfg.chunk_words, cfg.overlap_words):
            meta = {
                "title": page["title"],
                "url": page["url"],
                "page_type": page.get("page_type", "other"),
                "section": section,
                "kind": kind,
            }
            # Chroma metadata values must be str/int/float/bool, never None
            if page.get("year"):
                meta["year"] = int(page["year"])
            for key in ("artists", "producers", "labels"):
                if page.get(key):
                    meta[key] = "; ".join(page[key])
            chunks.append({
                "id": f"{page['title']}#{len(chunks)}",
                "text": text,
                "embed_text": f"{page['title']} > {section}\n{text}",
                "metadata": meta,
            })
    return chunks


def run(cfg: Config) -> None:
    if not cfg.pages_path.exists():
        raise SystemExit(f"{cfg.pages_path} not found. Run ingest first.")
    total_pages = total_chunks = 0
    with cfg.pages_path.open(encoding="utf-8") as src, \
            cfg.chunks_path.open("w", encoding="utf-8") as out:
        for line in src:
            if not line.strip():
                continue
            page = json.loads(line)
            chunks = chunk_page(page, cfg)
            for c in chunks:
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
            total_pages += 1
            total_chunks += len(chunks)
    print(f"{total_pages} pages -> {total_chunks} chunks at {cfg.chunks_path}")
