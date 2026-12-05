"""extract_document: text out of PDF / DOCX / plain-text files."""

from __future__ import annotations

from ..registry import ToolSpec
from ..runner import Tool, ToolContext, ToolError, ToolResult, Value

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def read_pdf(path, max_pages: int) -> tuple[str, int, bool]:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError:
        raise ToolError("pypdf is not installed (uv pip install pypdf)") from None
    try:
        r = PdfReader(str(path))
        if r.is_encrypted:
            raise ToolError("the PDF is password protected")
        n = len(r.pages)
        parts = [(r.pages[i].extract_text() or "") for i in range(min(n, max_pages))]
    except PyPdfError as e:
        raise ToolError(f"could not read the PDF ({e.__class__.__name__})") from None
    return "\n\n".join(p.strip() for p in parts if p.strip()), n, n > max_pages


def read_docx(path) -> str:
    try:
        import docx
    except ImportError:
        raise ToolError("python-docx is not installed (uv pip install python-docx)") from None
    try:
        d = docx.Document(str(path))
    except Exception as e:  # noqa: BLE001  python-docx raises several unrelated types on bad input
        raise ToolError(f"could not read the DOCX ({e.__class__.__name__})") from None
    lines = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def make_extract_document(spec: ToolSpec, doc_pages: int = 100) -> Tool:
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        v = ins[0]
        meta: dict = {}
        if v.text is not None:                                     # a plain-text upload is already text
            text = v.text
        else:
            mime = v.meta.get("mime", "")
            if mime == PDF:
                text, pages, cut = read_pdf(v.path, doc_pages)
                meta.update(pages=pages, pages_read=min(pages, doc_pages))
                if cut:
                    meta["note"] = f"only the first {doc_pages} of {pages} pages were read"
                if not text.strip():
                    raise ToolError("no text found in the PDF (it may be scanned images)")
            elif mime == DOCX:
                text = read_docx(v.path)
                if not text.strip():
                    raise ToolError("the document has no text")
            else:
                raise ToolError(f"unsupported document type ({v.meta.get('format') or mime or 'unknown'}); PDF, DOCX and text work")
        limit = int(params.get("max_chars", 20000))
        if len(text) > limit:
            text, meta["truncated"] = text[:limit], True
        meta["chars"] = len(text)
        return ToolResult(Value("text", text=text, meta=meta), model="extractor", meta=meta)
    return Tool(spec, run)