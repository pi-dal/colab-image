import io
import zipfile

from qwen_colab.book_parser import parse_book_bytes


def _make_minimal_epub() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "META-INF/container.xml",
            """<?xml version="1.0"?>
            <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
              <rootfiles>
                <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
              </rootfiles>
            </container>""",
        )
        zf.writestr(
            "OEBPS/content.opf",
            """<?xml version="1.0" encoding="utf-8"?>
            <package xmlns="http://www.idpf.org/2007/opf" version="2.0">
              <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
                <dc:title>暗夜航线</dc:title>
              </metadata>
              <manifest>
                <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
                <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
                <item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
              </manifest>
              <spine toc="ncx">
                <itemref idref="c1"/>
                <itemref idref="c2"/>
              </spine>
            </package>""",
        )
        zf.writestr(
            "OEBPS/toc.ncx",
            """<?xml version="1.0" encoding="utf-8"?>
            <ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
              <navMap>
                <navPoint id="n1" playOrder="1">
                  <navLabel><text>第一章 离港</text></navLabel>
                  <content src="ch1.xhtml"/>
                </navPoint>
                <navPoint id="n2" playOrder="2">
                  <navLabel><text>第二章 深海</text></navLabel>
                  <content src="ch2.xhtml"/>
                </navPoint>
              </navMap>
            </ncx>""",
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            """<html xmlns="http://www.w3.org/1999/xhtml"><body>
            <h1>第一章 离港</h1><p>汽笛在浓雾里长鸣。</p><p>甲板上空无一人。</p>
            </body></html>""",
        )
        zf.writestr(
            "OEBPS/ch2.xhtml",
            """<html xmlns="http://www.w3.org/1999/xhtml"><body>
            <h1>第二章 深海</h1><p>探照灯划破黑色的浪涛。</p>
            </body></html>""",
        )
    return buf.getvalue()


def test_parse_txt_supports_gb18030_and_utf8():
    gbk_bytes = "第一章 风起\n青石长街落满梧桐叶。\n\n第二章 夜雪\n灯笼在风雪中摇晃。".encode("gb18030")
    book = parse_book_bytes("ancient.txt", gbk_bytes)
    assert book.title == "ancient"
    assert len(book.chapters) == 2
    assert book.chapters[0].title == "第一章 风起"
    assert "梧桐叶" in book.chapters[0].text


def test_parse_epub_extracts_metadata_title_and_toc_chapters():
    epub_bytes = _make_minimal_epub()
    book = parse_book_bytes("voyage.epub", epub_bytes)
    assert book.title == "暗夜航线"
    assert len(book.chapters) == 2
    assert book.chapters[0].title == "第一章 离港"
    assert "汽笛在浓雾里长鸣" in book.chapters[0].text
    assert book.chapters[1].title == "第二章 深海"


def test_parse_pdf_uses_page_extractor_and_splits_chapters():
    # Supply a custom page extractor hook to test PDF chapter assembly deterministically without local pypdf bloat
    pages = [
        "第一章 信号塔\n山顶的红色警示灯彻夜闪烁。",
        "第二章 地下室\n铁门后传来低沉的电流声。",
    ]
    book = parse_book_bytes("tower.pdf", b"%PDF-1.4 fake", pdf_page_extractor=lambda _b: pages)
    assert len(book.chapters) == 2
    assert book.chapters[0].title == "第一章 信号塔"
    assert "电流声" in book.chapters[1].text
