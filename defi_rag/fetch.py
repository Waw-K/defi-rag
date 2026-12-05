"""Download the raw docs of the four protocols into data/raw/<protocol>.jsonl.

Aave and Morpho publish every docs page as Markdown and list them in llms.txt.
Lido and Uniswap are read from their public GitHub docs repos: Lido's robots.txt
disallows `*.md` on its site, and Uniswap's repo is MIT licensed.
"""

import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RAW = Path("data/raw")
USER_AGENT = "defi-rag/0.1 (open source portfolio project, polite one-off fetch)"
DELAY_S = 1.0

LLMS_TXT = {
    "aave": "https://aave.com/docs/llms.txt",
    "morpho": "https://docs.morpho.org/llms.txt",
}

# protocol -> (repo, {folder in repo: public url prefix})
REPOS = {
    "lido": (
        "https://github.com/lidofinance/docs",
        {
            "docs": "https://docs.lido.fi",
            "earn": "https://docs.lido.fi/earn",
            "run-on-lido": "https://docs.lido.fi/run-on-lido",
            "lend": "https://docs.lido.fi/lend",
        },
    ),
    "uniswap": ("https://github.com/Uniswap/docs", {"content": "https://developers.uniswap.org/docs"}),
}


def md_links(llms_txt: str, llms_url: str) -> list[str]:
    """Markdown page links of the same site as llms_url, in order, without duplicates."""
    site = re.match(r"https://[^/]+", llms_url)
    assert site, llms_url
    links = re.findall(r"\((https://[^)\s]+\.md)\)", llms_txt)
    return list(dict.fromkeys(u for u in links if u.startswith(site.group() + "/")))


def get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def fetch_llms_site(llms_url: str) -> tuple[list[dict], dict]:
    pages, failed = [], []
    for url in md_links(get(llms_url), llms_url):
        time.sleep(DELAY_S)
        try:
            pages.append({"url": url.removesuffix(".md"), "text": get(url)})
        except Exception as e:  # one missing page must not stop the run, but it is reported
            failed.append(f"{url}: {e}")
    return pages, {"source": llms_url, "failed": failed}


def fetch_repo(protocol: str, repo: str, folders: dict[str, str]) -> tuple[list[dict], dict]:
    dest = RAW / "repos" / protocol  # repo names collide (lidofinance/docs, Uniswap/docs)
    if not dest.exists():
        run = lambda *args: subprocess.run(args, check=True, capture_output=True)  # noqa: E731
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", repo, str(dest))
        run("git", "-C", str(dest), "sparse-checkout", "set", *folders)
    commit = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    pages = []
    for folder, prefix in folders.items():
        for path in sorted((dest / folder).rglob("*.md*")):
            if path.suffix not in (".md", ".mdx"):
                continue
            slug = path.relative_to(dest / folder).with_suffix("").as_posix().removesuffix("index")
            pages.append({"url": f"{prefix}/{slug}".rstrip("/"), "text": path.read_text("utf-8")})
    return pages, {"source": repo, "commit": commit, "failed": []}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = {p: (fetch_llms_site, (u,)) for p, u in LLMS_TXT.items()}
    jobs |= {p: (fetch_repo, (p, *args)) for p, args in REPOS.items()}
    for protocol, (fn, args) in jobs.items():
        out = RAW / f"{protocol}.jsonl"
        if out.exists():
            print(f"{protocol}: already fetched, delete {out} to refetch")
            continue
        pages, meta = fn(*args)
        out.write_text("".join(json.dumps({"protocol": protocol, **p}) + "\n" for p in pages))
        (RAW / f"{protocol}.meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{protocol}: {len(pages)} pages, {len(meta['failed'])} failed", file=sys.stderr)


if __name__ == "__main__":
    main()
