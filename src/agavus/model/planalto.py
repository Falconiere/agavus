"""Every federal law Planalto indexes, in its newest consolidated text (docs/llm-lab.md §3).

Index pages lead to law pages. A law page that links a `compilado` or `cons` version is
replaced by that version; otherwise Planalto keeps the page itself up to date. Each capture
keeps the ETag and Last-Modified Planalto sent, so a rerun only downloads what changed.

The new legislation portal lists decree-laws but refuses non-browser clients: save its
listing pages under `indexes/` with a browser, and their links join the crawl.
"""

import json
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from agavus.corpus.statutes import decode_html
from agavus.model.extra import without_leaks
from agavus.model.federal import PUBLIC_DOMAIN, FederalLaw, articles, save_bytes

SITE = "https://www.planalto.gov.br/ccivil_03/"
AGENT = "Mozilla/5.0 (compatible; agavus-lab/0.1)"
PLANALTO_DIR = Path("lab/text/planalto")
INDEXES = (
  "leis/_Lei-Ordinaria.htm",
  "leis/lcp/quadro_lcp.htm",
  "leis/ldl/quadro_ldl.htm",
  "codigos/quadro_cod.htm",
)
FIXED = ("constituicao/constituicaocompilado.htm",)
INDEX = re.compile(r"(?:quadro[^/]*|/quadro/[^/]+|/_leis\d{4})\.htm$")
LAW = re.compile(r"/(?:l|lcp|ldl|del)[\d.]+[a-z]?\.htm$")
CONSOLIDATED = re.compile(r"(?:compilad[oa]|cons(?:olidad[oa])?)\.htm$")
HREF = re.compile(r"""href\s*=\s*["']([^"'#]+)""", re.IGNORECASE)


@dataclass(frozen=True)
class Crawl:
  """How politely to fetch: pause between requests, and the client to use."""

  client: httpx.Client
  interval: float = 0.5


def links(html: str, base: str) -> Iterator[str]:
  """Absolute, lowercased ccivil_03 URLs on a page, mapping the new portal to Planalto."""
  for href in HREF.findall(html):
    parts = urlsplit(urljoin(base, href.strip()))
    path = parts.path.lower()
    marker = path.find("/ccivil_03/")
    if parts.scheme in {"http", "https"} and marker >= 0:
      yield SITE + path[marker + len("/ccivil_03/") :]


def _get(crawl: Crawl, url: str) -> str:
  time.sleep(crawl.interval)
  response = crawl.client.get(url, headers={"User-Agent": AGENT}, follow_redirects=True)
  response.raise_for_status()
  return decode_html(response.content)


def discover(crawl: Crawl, captured: Sequence[Path] = ()) -> list[str]:
  """Law page URLs reachable from the Planalto indexes and the saved portal listings."""
  queue = [SITE + path for path in INDEXES]
  seen = set(queue)
  laws = {SITE + path for path in FIXED}
  pages = [(path.read_text(encoding="utf-8"), SITE) for path in captured]
  while queue or pages:
    if pages:
      html, base = pages.pop()
    else:
      base = queue.pop(0)
      html = _get(crawl, base)
    for url in links(html, base):
      if LAW.search(url):
        laws.add(url)
      elif INDEX.search(url) and url not in seen:
        seen.add(url)
        queue.append(url)
  return sorted(laws)


def _relative(url: str) -> str:
  return url.removeprefix(SITE)


def own_version(url: str, link: str) -> bool:
  """Whether `link` is the consolidated text of the law at `url` ('l13146.htm' ->
  'l13146compilado.htm'), not of a law the page amends: taking the first consolidated link had
  stored Lei 8.213 as Lei 13.146, and 533 other laws as some law they amend (2026-12-03)."""
  stem = url.rsplit("/", 1)[1].removesuffix(".htm")
  name = link.rsplit("/", 1)[1]
  return name.startswith(stem) and CONSOLIDATED.fullmatch(name[len(stem) :]) is not None


def _refresh(crawl: Crawl, url: str, folder: Path) -> tuple[bytes, bool]:
  """The newest capture of `url` and whether it changed since the last run."""
  capture = folder / "sources" / f"{_relative(url)}.html"
  sidecar = capture.with_suffix(".json")
  headers = {"User-Agent": AGENT}
  if capture.is_file() and sidecar.is_file():
    known = json.loads(sidecar.read_text(encoding="utf-8"))
    headers |= {
      key: value
      for key, value in (
        ("If-None-Match", known.get("etag")),
        ("If-Modified-Since", known.get("modified")),
      )
      if value
    }
  time.sleep(crawl.interval)
  response = crawl.client.get(url, headers=headers, follow_redirects=True)
  if response.status_code == httpx.codes.NOT_MODIFIED:
    return capture.read_bytes(), False
  response.raise_for_status()
  save_bytes(capture, response.content)
  state = {"etag": response.headers.get("etag"), "modified": response.headers.get("last-modified")}
  save_bytes(sidecar, json.dumps(state).encode())
  return response.content, True


def _newest(crawl: Crawl, url: str, folder: Path) -> tuple[str, bytes, bool]:
  """Follow a law page to its consolidated version, when Planalto links one."""
  payload, changed = _refresh(crawl, url, folder)
  versions = [link for link in links(decode_html(payload), url) if own_version(url, link)]
  if not versions:
    return url, payload, changed
  target = versions[0]
  newest, newer = _refresh(crawl, target, folder)
  return target, newest, changed or newer


type Extracted = tuple[list[str], int, list[str]]  # kept rows, articles found, withheld rows


def _rows(url: str, target: str, payload: bytes, statutes: Sequence[str]) -> Extracted:
  """JSONL rows of the articles that survive the leak check, how many articles there were, and
  the rows of those it withholds."""
  found = dict(articles(FederalLaw(_relative(url), _relative(target)), payload))
  if any("\ufffd" in body for body in found.values()):
    raise ValueError("undecodable article text")
  clean = set(without_leaks(tuple(found.values()), statutes))
  kept: list[str] = []
  withheld: list[str] = []
  for ref, body in found.items():
    row = {"license": PUBLIC_DOMAIN, "url": target, "origin_ref": ref, "text": body}
    (kept if body in clean else withheld).append(json.dumps(row, ensure_ascii=False) + "\n")
  return kept, len(found), withheld


def _store(folder: Path, out: Path, extracted: Extracted, counts: dict[str, int]) -> None:
  """Write one law's rows; a law with no articles left is revoked, and its empty file says so.

  The leak check's withheld rows go under `withheld/`: never training text (`load_planalto`
  reads only `articles/`), but the chat may still quote them (`load_withheld`)."""
  rows, found, withheld = extracted
  save_bytes(out, "".join(rows).encode())
  aside = folder / "withheld" / out.relative_to(folder / "articles")
  if withheld:
    save_bytes(aside, "".join(withheld).encode())
  else:
    aside.unlink(missing_ok=True)
  if not found:
    # Planalto strikes out every article of a revoked law.
    counts["revoked"] += 1
    return
  counts["changed"] += 1
  counts["articles"] += len(rows)
  counts["dropped"] += found - len(rows)


def _counts() -> dict[str, int]:
  return dict.fromkeys(("changed", "unchanged", "revoked", "failed", "articles", "dropped"), 0)


def fetch_planalto(
  data_dir: Path, crawl: Crawl, statutes: Sequence[str], laws: Sequence[str]
) -> dict[str, int]:
  """Refresh every law and rewrite the articles of those that changed; returns counts."""
  if not statutes:
    raise ValueError("the statute reference bundle is empty")
  folder = data_dir / PLANALTO_DIR
  counts = _counts()
  for url in laws:
    out = folder / "articles" / f"{_relative(url)}.jsonl"
    try:
      target, payload, changed = _newest(crawl, url, folder)
      if not changed and out.is_file():
        counts["unchanged"] += 1
        continue
      _store(folder, out, _rows(url, target, payload, statutes), counts)
    except (httpx.HTTPError, ValueError) as error:
      counts["failed"] += 1
      print(f"planalto: {url}: {error}")
  return counts


def reextract_planalto(data_dir: Path, statutes: Sequence[str]) -> dict[str, int]:
  """Rebuild every saved law's articles from its captures, without the network."""
  folder = data_dir / PLANALTO_DIR
  counts = _counts()
  for out in sorted((folder / "articles").rglob("*.jsonl")):
    url = SITE + out.relative_to(folder / "articles").as_posix().removesuffix(".jsonl")
    page = folder / "sources" / f"{_relative(url)}.html"
    if not page.is_file():
      continue
    payload, target = page.read_bytes(), url
    for link in links(decode_html(payload), url):
      newest = folder / "sources" / f"{_relative(link)}.html"
      if own_version(url, link) and newest.is_file():
        payload, target = newest.read_bytes(), link
        break
    try:
      _store(folder, out, _rows(url, target, payload, statutes), counts)
    except ValueError as error:
      counts["failed"] += 1
      print(f"planalto: {url}: {error}")
  return counts


def _saved(data_dir: Path, kind: str) -> list[dict[str, str]]:
  """Every saved row under `articles/` or `withheld/`, in path order."""
  return [
    json.loads(line)
    for path in sorted((data_dir / PLANALTO_DIR / kind).rglob("*.jsonl"))
    for line in path.read_text(encoding="utf-8").splitlines()
    if line
  ]


def load_withheld(data_dir: Path) -> list[dict[str, str]]:
  """The rows the leak check withheld from training: license, url, origin_ref and text."""
  return _saved(data_dir, "withheld")


def load_planalto(data_dir: Path) -> tuple[str, ...]:
  """Saved article texts, in path order; empty until fetched."""
  return tuple(str(row["text"]) for row in _saved(data_dir, "articles"))
