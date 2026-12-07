"""File exploration: the done-when checks, revision included.   python -m checks.check_explore"""
import asyncio
from types import SimpleNamespace

from toolbox.files import (WORKSPACES, close_workspace, grep, list_files, open_workspace, read_excel_file,
                        read_media_file, read_text_file, unzip_file)
from agent import ToolCall
from main import explore as solve
from data.make_sample import ANSWER, QUESTION

READERS = {"read_text_file", "read_csv_file", "read_excel_file", "read_media_file", "grep"}


def check(n, name: str, ok: bool, detail: str = "") -> None:
    print(f"{'🟩' if ok else '🟥'} {n} · {name}" + (f"\n     {detail}" if detail else ""))


def run(tool, ws, **kwargs) -> str:
    """The plain function inside the @tool wrapper, with a run record that only holds the workspace."""
    return tool.func(context=SimpleNamespace(state={"workspace": str(ws)}, items=[]), **kwargs)


def workspaces_left() -> list[str]:
    return sorted(str(p.relative_to(WORKSPACES)) for p in WORKSPACES.glob("*/*")) if WORKSPACES.exists() else []


# 1 · extract and list before reading; read only what the question needs; the right answer
result = asyncio.run(solve("hiring.zip", QUESTION))
calls = [(i.name, i.arguments) for i in result.record.items if isinstance(i, ToolCall)]
names = [c[0] for c in calls]
first_read = next((k for k, n in enumerate(names) if n in READERS), len(names))
read_paths = {str(a.get("file_path", "")).split("/")[-1] for n, a in calls if n in READERS}
answered = all(name in str(result.output) for name in ANSWER)
check(1, "extract → list → read only what's needed → answer",
      "unzip_file" in names[:first_read] and read_paths <= {"Job Listing.pdf", "Applicants.xlsx"} and answered,
      f"tools in order: {names}\n     files read: {sorted(read_paths)}\n     answer names both of {sorted(ANSWER)}: "
      f"{answered}")

# 2 · a spreadsheet as a table; a long text file by line range, numbered
ws = open_workspace("hiring.zip")
run(unzip_file, ws, zip_path="hiring.zip")
table = run(read_excel_file, ws, file_path="hiring/Applicants.xlsx")
lines = run(read_text_file, ws, file_path="hiring/notes/interview_log.txt", start_line=150, end_line=152)
check(2, "table, and a line range with numbers", table.count("|") > 20 and lines.splitlines()[0].strip().startswith("150 |")
      and len(lines.splitlines()) == 3, f"{table.splitlines()[1]}\n     {table.splitlines()[3]}\n     " +
      "\n     ".join(lines.splitlines()))

# 3 · an image and a PDF analysed by a model that gets the file and what to look for
img = run(read_media_file, ws, file_path="hiring/branding/logo.png", query="What slogan is written in this image?")
pdf = run(read_media_file, ws, file_path="hiring/Job Listing.pdf", query="List the required qualifications.")
check(3, "image and PDF through a vision model, with the query",
      "money moves" in img.lower() and "german" in pdf.lower(), f"image → {img[:90]!r}\n     pdf → {pdf[:90]!r}")

# R2 · caps: a whole long file, and a grep that matches every line
whole = run(read_text_file, ws, file_path="hiring/notes/interview_log.txt")
every = run(grep, ws, pattern=".", file_path="hiring/notes/interview_log.txt")
check("R2", "reads and greps are capped, with a note on how to get the rest",
      whole.count(" | ") == 200 and "start_line=201" in whole and every.count(" | ") == 50 and "250 more" in every,
      f"whole 300-line file → {whole.count(' | ')} lines · {whole.splitlines()[-1]!r}\n     "
      f"grep '.' → {every.count(' | ')} lines · {every.splitlines()[-1]!r}")

# 4 · every problem starts from a fresh copy, holding only its own attachment; deleted when it ends
(ws / "hiring" / "Applicants.xlsx").unlink()                    # this problem deleted a file…
(ws / "junk.txt").write_text("left behind")                     # …and left another
close_workspace(ws)
ws2 = open_workspace("hiring.zip")
fresh = sorted(p.name for p in ws2.iterdir())
close_workspace(ws2)
asyncio.run(solve("hiring.zip", "How many files are in the archive?"))
check(4, "fresh copy per problem, deleted at the end", fresh == ["hiring.zip"] and workspaces_left() == [],
      f"next problem starts with: {fresh} · workspaces left after runs end: {workspaces_left()}")

# R1 · isolation: a missing attachment finds nothing else; two users at once never see each other's files
lost = asyncio.run(solve("missing.zip", "What's in the attached archive?"))
lost_calls = [i.name for i in lost.record.items if isinstance(i, ToolCall)]
a, b = open_workspace("hiring.zip", "alice"), open_workspace("budget.zip", "bob")
seen = (run(list_files, a), run(list_files, b), run(read_text_file, a, file_path=str(b / "budget.zip")))
close_workspace(a), close_workspace(b)
check("R1", "a workspace holds only its own problem's attachment",
      "hiring" not in str(lost.output).lower() and seen[0] == "hiring.zip" and seen[1] == "budget.zip"
      and seen[2].startswith("Error:") and "outside the workspace" in seen[2],
      f"missing.zip run: tools {lost_calls} → {str(lost.output)[:100]!r}\n     alice sees {seen[0]!r} · bob sees "
      f"{seen[1]!r} · alice reading bob's file → {seen[2][:60]!r}")

# 5 · a missing file, an unknown format, an unsupported media type → a message, and the run carries on
ws = open_workspace("hiring.zip")
run(unzip_file, ws, zip_path="hiring.zip")
(ws / "data.bin").write_bytes(bytes(range(256)))
(ws / "memo.mp3").write_bytes(b"ID3fake")
msgs = [run(read_text_file, ws, file_path="nope.txt"), run(read_text_file, ws, file_path="data.bin"),
        run(read_text_file, ws, file_path="hiring/Applicants.xlsx"), run(read_media_file, ws, file_path="memo.mp3", query="?"),
        run(list_files, ws, path="../.."), run(grep, ws, pattern="(", file_path="hiring/notes/interview_log.txt"),
        run(unzip_file, ws, zip_path="memo.mp3")]
close_workspace(ws)
check(5, "errors come back as messages; the run carries on",
      all(m.startswith("Error:") for m in msgs) and lost.output is not None,
      "\n     ".join(m[:110] for m in msgs) + f"\n     the agent on a missing zip still answered: {lost.output is not None}")
