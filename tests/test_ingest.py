from defi_rag.chunk import MAX_CHARS, chunk_page, clean
from defi_rag.fetch import md_links

PAGE = """---
title: "Fees"
faqs:
  - question: ignored
---
import Tabs from '@theme/Tabs'

# Fees

<Callout type="info">Swap fees go to LPs.</Callout>

## Protocol fee

The protocol fee is off by default.

```python
# not a heading
x: list[int] = []
```

## Empty

### Deep
Deep text.
"""


def page(text: str) -> dict:
    return {"protocol": "uniswap", "url": "https://example.org/docs/fees", "text": text}


def test_clean_strips_frontmatter_imports_and_tags_but_not_code():
    title, body = clean(PAGE)
    assert title == "Fees"
    assert "faqs" not in body and "import Tabs" not in body
    assert "Callout" not in body and "Swap fees go to LPs." in body
    assert "# not a heading\nx: list[int] = []" in body


def test_chunks_follow_headings_and_ignore_code_comments():
    long = "Long fee text. " * 20
    chunks = chunk_page(page(PAGE.replace("off by default.", "off by default. " + long)))
    assert [c["section"] for c in chunks] == ["Fees", "Fees > Protocol fee"]
    assert "# not a heading" in chunks[1]["text"]
    assert chunks[1]["text"].endswith("Deep\nDeep text.")  # tiny section glued with its heading
    assert all(c["title"] == "Fees" for c in chunks)
    assert [c["id"] for c in chunks] == [f"https://example.org/docs/fees#{i}" for i in range(2)]


def test_long_sections_are_split_under_max_chars():
    para = "word " * 100
    chunks = chunk_page(page("# T\n\n" + "\n\n".join([para] * 20) + "\n\n" + "x" * (3 * MAX_CHARS)))
    assert len(chunks) > 3
    assert all(len(c["text"]) <= MAX_CHARS for c in chunks)


def test_long_table_is_split_on_rows_not_mid_word():
    rows = [f"| row {i} | value {i} |" for i in range(200)]
    chunks = chunk_page(page("# T\n\n" + "\n".join(rows)))
    assert len(chunks) > 1
    assert all(c["text"].startswith("| row") and c["text"].endswith("|") for c in chunks)


def test_anchor_suffix_is_removed_from_headings():
    assert chunk_page(page("# Rewards [#rewards]\n\n" + "x " * 150))[0]["section"] == "Rewards"
    assert chunk_page(page("    ### Indented [#i]\n\n" + "x " * 150))[0]["section"] == "Indented"
    assert chunk_page(page("# Net APY \\[!toc] [#net-apy]\n\n" + "x " * 150))[0]["section"] == "Net APY"


def test_title_falls_back_to_first_heading_then_url():
    assert chunk_page(page("# Hello\n\ntext"))[0]["title"] == "Hello"
    assert chunk_page(page("just text"))[0]["title"] == "fees"


def test_md_links_keeps_same_site_markdown_pages_once():
    txt = (
        "- [A](https://docs.x.org/a.md): a\n- [B](https://docs.x.org/b/c.md)\n"
        "- [A again](https://docs.x.org/a.md)\n- [Other](https://other.org/z.md)\n"
        "- [Html](https://docs.x.org/page)\n"
    )
    assert md_links(txt, "https://docs.x.org/llms.txt") == ["https://docs.x.org/a.md", "https://docs.x.org/b/c.md"]
