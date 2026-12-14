from __future__ import annotations

import html
import io
import posixpath
import re
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

from qwen_colab.novel import ChapterChunk, split_novel_into_chapters


@dataclass
class ParsedBook:
    title: str
    format: str
    chapters: list[ChapterChunk]


class _HTMLTextExtractor(HTMLParser):
    BLOCK_TAGS = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "section", "article", "br", "tr"}
    SKIP_TAGS = {"script", "style", "head", "title"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []
        self.first_heading: str = ""
        self._in_heading = False
        self._heading_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0:
            if t in {"h1", "h2", "h3"} and not self.first_heading:
                self._in_heading = True
                self._heading_buf = []
            if t in self.BLOCK_TAGS:
                self._parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._in_heading and t in {"h1", "h2", "h3"}:
            self._in_heading = False
            heading = "".join(self._heading_buf).strip()
            if heading and not self.first_heading:
                self.first_heading = heading
        if self._skip_depth == 0 and t in self.BLOCK_TAGS:
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_heading:
            self._heading_buf.append(data)
        self._parts.append(data)

    def get_text(self) -> str:
        raw = html.unescape("".join(self._parts))
        lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in raw.splitlines()]
        paras: list[str] = []
        for ln in lines:
            if ln:
                paras.append(ln)
        return "\n\n".join(paras)


def decode_text_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "utf-16", "gb18030", "big5"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _resolve_epub_href(base_dir: str, href: str) -> str:
    clean_href = urllib.parse.unquote(href.split("#", 1)[0])
    return posixpath.normpath(posixpath.join(base_dir, clean_href)).lstrip("/")


def _parse_epub(stem: str, data: bytes, max_chars: int) -> ParsedBook:
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        names = set(zf.namelist())
        opf_path = ""
        if "META-INF/container.xml" in names:
            c_root = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in c_root.iter():
                if _strip_ns(elem.tag) == "rootfile" and elem.attrib.get("full-path"):
                    opf_path = elem.attrib["full-path"]
                    break
        if not opf_path:
            opf_candidates = [n for n in names if n.lower().endswith(".opf")]
            if not opf_candidates:
                raise ValueError("Invalid EPUB: missing package .opf file")
            opf_path = opf_candidates[0]

        opf_dir = posixpath.dirname(opf_path)
        opf_root = ET.fromstring(zf.read(opf_path))

        book_title = ""
        manifest: dict[str, tuple[str, str, str]] = {}  # id -> (resolved_path, media_type, properties)
        spine_ids: list[str] = []
        toc_id = ""

        for elem in opf_root.iter():
            t = _strip_ns(elem.tag)
            if t == "title" and (elem.text or "").strip() and not book_title:
                book_title = (elem.text or "").strip()
            elif t == "item":
                iid = elem.attrib.get("id", "")
                href = elem.attrib.get("href", "")
                mtype = elem.attrib.get("media-type", "")
                props = elem.attrib.get("properties", "")
                if iid and href:
                    manifest[iid] = (_resolve_epub_href(opf_dir, href), mtype, props)
            elif t == "spine":
                toc_id = elem.attrib.get("toc", "")
            elif t == "itemref":
                idref = elem.attrib.get("idref", "")
                if idref:
                    spine_ids.append(idref)

        # Build href -> title lookup from NCX or EPUB3 nav
        toc_titles: dict[str, str] = {}
        if toc_id and toc_id in manifest and manifest[toc_id][0] in names:
            ncx_path = manifest[toc_id][0]
            ncx_dir = posixpath.dirname(ncx_path)
            ncx_root = ET.fromstring(zf.read(ncx_path))
            for np in ncx_root.iter():
                if _strip_ns(np.tag) == "navPoint":
                    label = ""
                    src = ""
                    for child in np:
                        ct = _strip_ns(child.tag)
                        if ct == "navLabel":
                            for sub in child.iter():
                                if _strip_ns(sub.tag) == "text" and (sub.text or "").strip():
                                    label = (sub.text or "").strip()
                                    break
                        elif ct == "content" and child.attrib.get("src"):
                            src = _resolve_epub_href(ncx_dir, child.attrib["src"])
                    if src and label and src not in toc_titles:
                        toc_titles[src] = label

        for _iid, (rpath, _mtype, props) in manifest.items():
            if "nav" in props.split() and rpath in names:
                nav_dir = posixpath.dirname(rpath)
                try:
                    nav_root = ET.fromstring(zf.read(rpath))
                    for a in nav_root.iter():
                        if _strip_ns(a.tag) == "a" and a.attrib.get("href"):
                            label = "".join(a.itertext()).strip()
                            target = _resolve_epub_href(nav_dir, a.attrib["href"])
                            if target and label and target not in toc_titles:
                                toc_titles[target] = label
                except ET.ParseError:
                    pass

        chapters: list[ChapterChunk] = []
        for idref in spine_ids:
            if idref not in manifest:
                continue
            rpath, mtype, props = manifest[idref]
            if "nav" in props.split() or rpath not in names:
                continue
            if "html" not in mtype and not rpath.lower().endswith((".xhtml", ".html", ".htm")):
                continue

            raw_html = decode_text_bytes(zf.read(rpath))
            extractor = _HTMLTextExtractor()
            extractor.feed(raw_html)
            body = extractor.get_text().strip()
            if len(body) < 15:
                continue

            ch_title = toc_titles.get(rpath) or extractor.first_heading or f"第 {len(chapters) + 1} 节"
            # Remove duplicate leading heading line if body starts with identical heading
            first_nl = body.find("\n\n")
            if first_nl != -1 and body[:first_nl].strip() == ch_title.strip():
                body = body[first_nl + 2 :].strip()

            if not body:
                continue
            sub_chunks = split_novel_into_chapters(body, max_chars=max_chars)
            if len(sub_chunks) == 1 and sub_chunks[0].title == "正文":
                chapters.append(ChapterChunk(len(chapters) + 1, ch_title, sub_chunks[0].text))
            else:
                for pt_idx, sc in enumerate(sub_chunks, start=1):
                    t_label = ch_title if sc.title == "正文" and len(sub_chunks) == 1 else (
                        f"{ch_title} ({pt_idx})" if sc.title.startswith("正文") else sc.title
                    )
                    chapters.append(ChapterChunk(len(chapters) + 1, t_label, sc.text))

        return ParsedBook(title=book_title or stem, format="epub", chapters=chapters)


def _default_pdf_page_extractor(data: bytes) -> list[str]:
    try:
        import pypdf  # type: ignore
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pypdf"], check=True)
        import pypdf  # type: ignore

    reader = pypdf.PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(txt)
    return pages


def _parse_pdf(
    stem: str,
    data: bytes,
    max_chars: int,
    pdf_page_extractor: Callable[[bytes], list[str]] | None,
) -> ParsedBook:
    extractor = pdf_page_extractor or _default_pdf_page_extractor
    pages = extractor(data)
    combined = "\n\n".join(pages)
    chapters = split_novel_into_chapters(combined, max_chars=max_chars)
    # If PDF had no traditional chapter headings, label chunks by section clearly
    if chapters and all(ch.title.startswith("正文") for ch in chapters):
        for i, ch in enumerate(chapters, start=1):
            ch.title = f"第 {i} 节"
    return ParsedBook(title=stem, format="pdf", chapters=chapters)


def parse_book_bytes(
    filename: str,
    data: bytes,
    *,
    max_chars: int = 25000,
    pdf_page_extractor: Callable[[bytes], list[str]] | None = None,
) -> ParsedBook:
    p = Path(filename)
    ext = p.suffix.lower()
    stem = p.stem or "Untitled"

    if ext == ".epub":
        return _parse_epub(stem, data, max_chars=max_chars)
    if ext == ".pdf":
        return _parse_pdf(stem, data, max_chars=max_chars, pdf_page_extractor=pdf_page_extractor)
    if ext in {".txt", ".md", ""}:
        text = decode_text_bytes(data)
        chapters = split_novel_into_chapters(text, max_chars=max_chars)
        return ParsedBook(title=stem, format="txt", chapters=chapters)

    raise ValueError(f"Unsupported book format '{ext}'. Upload .epub, .pdf, or .txt.")
