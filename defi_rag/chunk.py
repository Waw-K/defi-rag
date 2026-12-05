"""Clean raw Markdown/MDX pages and split them into heading-aware chunks (data/chunks.jsonl)."""

import json
import re
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/chunks.jsonl")
MAX_CHARS = 1500  # about 350 tokens, under the 512 token limit of small embedders
MIN_CHARS = 200

FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
FENCE = re.compile(r"^(```|~~~)", re.M)
# shortcut: also drops `<T>` in inline code and <https://...> autolinks, fine for retrieval, revisit if answers need them
TAG = re.compile(r"</?[A-Za-z][^<>]*/?>")
HEADING = re.compile(r"^[ \t]*(#{1,6})\s+(.+?)\s*#*\s*$")


def split_fences(text: str) -> list[tuple[bool, str]]:
    """(is_code, part) pieces; code fences are kept whole so nothing inside them is touched."""
    parts, in_code, start = [], False, 0
    for m in FENCE.finditer(text):
        if in_code:
            end = text.index("\n", m.end()) + 1 if "\n" in text[m.end():] else len(text)
            parts.append((True, text[start:end]))
            start = end
        else:
            parts.append((False, text[start:m.start()]))
            start = m.start()
        in_code = not in_code
    parts.append((in_code, text[start:]))
    return [p for p in parts if p[1]]


def clean(text: str) -> tuple[str | None, str]:
    """Return (frontmatter title, body without frontmatter, MDX imports and HTML/JSX tags)."""
    title = None
    if m := FRONTMATTER.match(text):
        if t := re.search(r"^title:\s*['\"]?(.+?)['\"]?\s*$", m.group(1), re.M):
            title = t.group(1)
        text = text[m.end():]
    out = []
    for is_code, part in split_fences(text):
        if not is_code:
            part = re.sub(r"^(import|export) .*$", "", part, flags=re.M)
            part = TAG.sub("", part)
            part = re.sub(r"\n[ \t]*(?=\n)", "\n", part)
            part = re.sub(r"\n{3,}", "\n\n", part)
        out.append(part)
    return title, "".join(out).strip()


def pieces(body: str) -> list[str]:
    """Split a section body into parts of at most MAX_CHARS, on paragraph breaks when possible."""
    units: list[tuple[str, str]] = []  # (separator before it, text)
    for block in re.split(r"\n\n+", body):
        if len(block) <= MAX_CHARS:
            units.append(("\n\n", block))
        else:  # a long table or list has no blank lines: split it on lines before any hard cut
            units += [("\n\n" if i == 0 else "\n", line) for i, line in enumerate(block.split("\n"))]
    out, cur = [], ""
    for sep, text in units:
        while len(text) > MAX_CHARS:  # a single huge line
            if cur:
                out.append(cur)
                cur = ""
            out.append(text[:MAX_CHARS])
            text = text[MAX_CHARS:]
        if cur and len(cur) + len(sep) + len(text) > MAX_CHARS:
            out.append(cur)
            cur = ""
        cur = f"{cur}{sep}{text}" if cur else text
    out.append(cur)
    return [p.strip() for p in out if p.strip()]


def chunk_page(page: dict) -> list[dict]:
    title, body = clean(page["text"])
    path: list[str] = []
    sections: list[tuple[str, list[str]]] = [("", [])]
    for is_code, part in split_fences(body):
        if is_code:
            sections[-1][1].append(part)
            continue
        for line in part.splitlines(keepends=True):
            if m := HEADING.match(line):
                level = len(m.group(1))
                heading = re.sub(r"(\s*\\?\[(#[^\]]*|!toc)\\?\])+$", "", m.group(2))  # Morpho: [#anchor], \[!toc]
                path = path[: level - 1] + [""] * (level - 1 - len(path)) + [heading]
                sections.append((" > ".join(h for h in path if h), []))
            else:
                sections[-1][1].append(line)
    title = title or (path[0] if path else page["url"].rsplit("/", 1)[-1])
    items: list[tuple[str, str]] = []  # (section, text)
    for section, lines in sections:
        for text in pieces("".join(lines).strip()):
            if items and len(text) < MIN_CHARS and len(items[-1][1]) + len(section) + len(text) + 3 <= MAX_CHARS:
                # a lone line is a poor retrieval unit: glue it to the previous chunk with its heading
                prev_section, prev = items[-1]
                heading = section.rsplit(" > ", 1)[-1]
                items[-1] = (prev_section, f"{prev}\n\n{heading}\n{text}" if section != prev_section else f"{prev}\n\n{text}")
            else:
                items.append((section, text))
    return [
        {
            "id": f"{page['url']}#{i}",
            "protocol": page["protocol"],
            "url": page["url"],
            "title": title,
            "section": section,
            "text": text,
        }
        for i, (section, text) in enumerate(items)
    ]


def main() -> None:
    n_pages, seen = 0, set()
    with OUT.open("w") as out:
        for raw in sorted(RAW.glob("*.jsonl")):
            for line in raw.open():
                n_pages += 1
                for c in chunk_page(json.loads(line)):
                    if c["text"] not in seen:  # boilerplate repeated across pages would blur the evals
                        seen.add(c["text"])
                        out.write(json.dumps(c) + "\n")
    print(f"{n_pages} pages -> {len(seen)} chunks in {OUT}")


if __name__ == "__main__":
    main()
