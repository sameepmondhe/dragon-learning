"""Tools to explore an archive like a developer.

Po's spec (2026-11-29): unzip (first 20 names + the total), separate readers for text (line ranges, numbered),
CSV, Excel, and media (images; PDFs as the first 5 pages' text + the same 5 pages as images, sent to a vision model
with the question), grep, every error back to the LLM as text, the workspace wiped before and after each run. The
agent's LLM picks which files to read, from the names (Po's call). Patterns from mini-coder: paths are confined
to the workspace, errors are strings.

Revision 1 (Po, after the first review): a workspace per problem and per user (data/workspaces/<user>/<run>/), holding only
that problem's attachment, deleted when the problem ends; the tools find it in the run record (context.state), so the
model never chooses it. Output caps: 200 lines per read, 50 grep matches, 20,000 characters per reply, each with a note
saying how to get the rest.
"""
import base64
import re
import shutil
import uuid
import zipfile
from pathlib import Path

import pandas as pd
import pymupdf

import labkit
from agent import tool

DATA = Path(__file__).resolve().parent.parent / "data"
CACHE = DATA / "attachments"            # pristine copies: the agent never touches these
WORKSPACES = DATA / "workspaces"        # data/workspaces/<user>/<run>/: one per problem, only its attachment (git-ignored)
VISION_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
LIST_CAP = 20                           # names shown after an unzip
ROW_CAP = 200                           # table rows shown per sheet
LINE_CAP = 200                          # lines per read_text_file call
MATCH_CAP = 50                          # matches per grep call
CHAR_CAP = 20_000                       # characters in any tool's reply
PDF_PAGES = 5                           # pages sent as text and as images
IMAGE_TYPES = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".gif": "gif", ".webp": "webp", ".bmp": "bmp"}
READER_FOR = {".csv": "read_csv_file", ".xlsx": "read_excel_file", ".xls": "read_excel_file",
              ".pdf": "read_media_file", **{ext: "read_media_file" for ext in IMAGE_TYPES}}


# ── the workspace ───────────────────────────────────────────────────────────────────────────────────────────────
def open_workspace(attachment: str, user: str = "default") -> Path:
    """A new, empty folder for one problem, with a fresh copy of that problem's attachment and nothing else."""
    ws = WORKSPACES / user / uuid.uuid4().hex[:8]
    ws.mkdir(parents=True)
    source = CACHE / attachment
    if source.is_file():
        shutil.copy2(source, ws / attachment)
    return ws


def close_workspace(ws: Path) -> None:
    shutil.rmtree(ws, ignore_errors=True)


def _root(context) -> Path:
    return Path(context.state["workspace"]).resolve()


def _inside(context, path: str) -> Path | str:
    """A path the model gave, resolved inside this run's workspace; outside it comes back as an error string."""
    root = _root(context)
    p = Path(path)
    p = (p if p.is_absolute() else root / p).resolve()
    if not p.is_relative_to(root):
        return f"Error: '{path}' is outside the workspace. Use paths inside {root}."
    return p


def _file(context, path: str) -> Path | str:
    p = _inside(context, path)
    if isinstance(p, str):
        return p
    if not p.is_file():
        return f"Error: File not found: {path}. Use list_files to see what's there."
    return p


def _rel(context, p: Path) -> str:
    return str(p.relative_to(_root(context)))


def _cap(text: str) -> str:
    """No tool reply longer than CHAR_CAP characters."""
    if len(text) <= CHAR_CAP:
        return text
    return text[:CHAR_CAP] + (f"\n… truncated: {len(text) - CHAR_CAP:,} more characters. Read a smaller range, or "
                              f"narrow the pattern.")


# ── explore ─────────────────────────────────────────────────────────────────────────────────────────────────────
@tool
def unzip_file(context, zip_path: str) -> str:
    """Extract a zip archive into a folder named after it, next to it. Returns where, how many files, and the first
    20 names."""
    p = _file(context, zip_path)
    if isinstance(p, str):
        return p
    target = p.with_suffix("")
    try:
        with zipfile.ZipFile(p) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            z.extractall(target)
    except zipfile.BadZipFile:
        return f"Error: {zip_path} is not a valid zip file."
    shown = "\n".join(f"  {n}" for n in names[:LIST_CAP])
    more = f"\n  … and {len(names) - LIST_CAP} more files" if len(names) > LIST_CAP else ""
    return f"Extracted {len(names)} files to {_rel(context, target)}/\n{shown}{more}"


@tool
def list_files(context, path: str = ".") -> str:
    """List one folder: subfolders first (with a /), then files. Hidden entries are skipped."""
    p = _inside(context, path)
    if isinstance(p, str):
        return p
    if not p.is_dir():
        return f"Error: '{path}' is not a folder."
    entries = sorted((e for e in p.iterdir() if not e.name.startswith(".")), key=lambda e: (e.is_file(), e.name))
    return "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries) or "(empty folder)"


@tool
def grep(context, pattern: str, file_path: str) -> str:
    """Find the lines of a text file that match a regular expression. Returns them numbered, at most 50."""
    p = _file(context, file_path)
    if isinstance(p, str):
        return p
    try:
        rx = re.compile(pattern)
    except re.error as e:
        return f"Error: bad pattern {pattern!r}: {e}"
    text = _text_or_error(p)
    if text.startswith("Error:"):
        return text
    hits = [f"{n:5} | {line}" for n, line in enumerate(text.splitlines(), 1) if rx.search(line)]
    if not hits:
        return f"No lines match {pattern!r}."
    more = (f"\n… and {len(hits) - MATCH_CAP} more matches. Narrow the pattern, or read a line range."
            if len(hits) > MATCH_CAP else "")
    return _cap("\n".join(hits[:MATCH_CAP]) + more)


# ── read ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _text_or_error(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        hint = READER_FOR.get(p.suffix.lower())
        return (f"Error: {p.name} is not a text file." + (f" Use {hint} instead." if hint else
                " Its format isn't supported by any tool."))


@tool
def read_text_file(context, file_path: str, start_line: int = 1, end_line: int = -1) -> str:
    """Read a text file, whole or a range of lines (1-based; end_line -1 means to the end). Lines come back
    numbered, at most 200 per call."""
    p = _file(context, file_path)
    if isinstance(p, str):
        return p
    text = _text_or_error(p)
    if text.startswith("Error:"):
        return text
    lines = text.splitlines()
    first = max(start_line, 1)
    last = len(lines) if end_line == -1 else min(end_line, len(lines))
    chosen = lines[first - 1:last][:LINE_CAP]
    if not chosen:
        return "(no lines in that range)"
    shown_to = first + len(chosen) - 1
    more = (f"\n… truncated at {LINE_CAP} lines; lines {shown_to + 1}–{last} not shown. Call again with "
            f"start_line={shown_to + 1}." if shown_to < last else "")
    return _cap("\n".join(f"{n:5} | {line}" for n, line in enumerate(chosen, first)) + more)


def _table(df: pd.DataFrame) -> str:
    shown = df.head(ROW_CAP).to_markdown(index=False)
    return _cap(shown + (f"\n… and {len(df) - ROW_CAP} more rows" if len(df) > ROW_CAP else ""))


@tool
def read_csv_file(context, file_path: str) -> str:
    """Read a CSV file as a Markdown table."""
    p = _file(context, file_path)
    if isinstance(p, str):
        return p
    try:
        return _table(pd.read_csv(p))
    except Exception as e:
        return f"Error: couldn't read {p.name} as CSV: {e}"


@tool
def read_excel_file(context, file_path: str) -> str:
    """Read an Excel file (.xlsx or .xls): every sheet as a Markdown table."""
    p = _file(context, file_path)
    if isinstance(p, str):
        return p
    try:
        sheets = pd.read_excel(p, sheet_name=None)
    except Exception as e:
        return f"Error: couldn't read {p.name} as Excel: {e}"
    return "\n\n".join(f"## Sheet: {name}\n{_table(df)}" for name, df in sheets.items())


@tool
def read_media_file(context, file_path: str, query: str) -> str:
    """Analyse an image or a PDF with a vision model. Say in query what to look for. PDFs: the first 5 pages are sent
    as text and as page images."""
    p = _file(context, file_path)
    if isinstance(p, str):
        return p
    ext = p.suffix.lower()
    try:
        if ext in IMAGE_TYPES:
            parts = [_image_part(p.read_bytes(), IMAGE_TYPES[ext])]
        elif ext == ".pdf":
            parts = _pdf_parts(p)
        else:
            return (f"Error: Unsupported media format: {ext or 'no extension'}. Supported: images "
                    f"({' '.join(IMAGE_TYPES)}) and .pdf.")
        reply = labkit.nvidia_client().chat.completions.create(
            model=VISION_MODEL, messages=[{"role": "user", "content": [{"type": "text", "text": query}, *parts]}])
        return _cap(reply.choices[0].message.content or "Error: the vision model returned no text.")
    except Exception as e:
        return f"Error: couldn't analyse {p.name}: {e}"


def _image_part(data: bytes, kind: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{base64.b64encode(data).decode()}"}}


def _pdf_parts(p: Path) -> list[dict]:
    """The first 5 pages, twice: as extracted text, and as PNG images at 2x zoom."""
    with pymupdf.open(p) as doc:
        pages = list(doc)[:PDF_PAGES]
        text = "\n\n".join(f"--- page {i} ---\n{page.get_text()}" for i, page in enumerate(pages, 1))
        images = [_image_part(page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png"), "png") for page in pages]
        total = len(doc)
    note = f" (first {PDF_PAGES} of {total} pages)" if total > PDF_PAGES else ""
    return [{"type": "text", "text": f"Extracted text{note}:\n{text}"}, *images]


# ── write ───────────────────────────────────────────────────────────────────────────────────────────────────────
@tool
def write_file(context, file_path: str, content: str) -> str:
    """Write text to a file in the workspace (created, or replaced if it exists). Returns where and how much."""
    p = _inside(context, file_path)
    if isinstance(p, str):
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Wrote {len(content):,} characters to {_rel(context, p)}"     # added for compaction


TOOLS = [unzip_file, list_files, grep, read_text_file, read_csv_file, read_excel_file, read_media_file, write_file]
