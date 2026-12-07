"""Build the sample attachments the file tools are tested on:  python -m data.make_sample

attachments/hiring.zip, the pristine copy (never touched by the agent):
    Job Listing.pdf                 2 pages: the required qualifications on page 1, boilerplate on page 2
    Applicants.xlsx                 six candidates
    archive/old_applicants.csv      last year's round (a distractor)
    notes/interview_log.txt         300 lines of log (a distractor; long, for line ranges)
    branding/logo.png               an image with a slogan in it (a distractor; used to test read_media_file)
The question: "Which applicants meet every required qualification in the job listing?"  Answer: Asha Rao, Mateo Klein.

attachments/budget.zip, another problem's attachment (one CSV), so a run can be checked to see only its own.
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
import pymupdf

HERE = Path(__file__).resolve().parent
ZIP = HERE / "attachments" / "hiring.zip"
QUESTION = "Which applicants meet every required qualification in the job listing?"
ANSWER = {"Asha Rao", "Mateo Klein"}


def pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Job Listing: Senior Platform Engineer", fontsize=16)
    lines = ["Required qualifications (all of them):",
             "  1. At least 5 years of professional Python.",
             "  2. A current AWS certification.",
             "  3. Fluent German.",
             "",
             "Nice to have: Kubernetes, Terraform."]
    for i, line in enumerate(lines):
        page.insert_text((72, 130 + 22 * i), line, fontsize=12)
    page2 = doc.new_page()
    page2.insert_text((72, 80), "About us: we build payment platforms. Equal opportunity employer.", fontsize=11)
    return doc.tobytes()


def xlsx() -> bytes:
    df = pd.DataFrame([
        ("Asha Rao", 7, "yes", "English, German"),
        ("Ben Okafor", 9, "no", "English, German"),
        ("Chen Wei", 3, "yes", "German, Mandarin"),
        ("Dana Silva", 6, "yes", "English, Portuguese"),
        ("Mateo Klein", 5, "yes", "German, Spanish"),
        ("Ola Nordmann", 12, "yes", "Norwegian, English"),
    ], columns=["name", "years_python", "aws_certified", "languages"])
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


def png() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=360, height=120)
    page.insert_text((20, 70), "ACME PAYMENTS: money moves", fontsize=22)
    return page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")


def main() -> None:
    ZIP.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP, "w") as z:
        z.writestr("Job Listing.pdf", pdf())
        z.writestr("Applicants.xlsx", xlsx())
        z.writestr("archive/old_applicants.csv", "name,years_python\nLee Park,4\nSam Ito,8\n")
        z.writestr("notes/interview_log.txt",
                   "\n".join(f"2026-11-{1 + i // 20:02d} 09:{i % 60:02d} room B · slot {i} booked" for i in range(300)))
        z.writestr("branding/logo.png", png())
    with zipfile.ZipFile(ZIP.parent / "budget.zip", "w") as z:
        z.writestr("budget_2025.csv", "quarter,spend\nQ1,120\nQ2,135\n")
    print(f"wrote {ZIP.relative_to(HERE)} and attachments/budget.zip")


if __name__ == "__main__":
    main()
