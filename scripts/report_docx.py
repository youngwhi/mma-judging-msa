"""
report_docx.py — 보고서 md → 게시판 붙여넣기용 .docx (제목 크기·볼드, 표, 그림)

    python scripts/report_docx.py --md 40_산출물/보고서/W04_2026-10-02_중간보고2.md \
        --img 40_산출물/보고서/그림/진행현황_2026-10-02.png --out 40_산출물/보고서/W04_2026-10-02_중간보고2.docx
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Inches

FONT = "맑은 고딕"


def set_font(run, size=None, bold=None, color=None):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_rich(par, text, size=10.5):
    """**볼드** 와 `코드` 를 처리해 run 으로 나눠 넣는다."""
    pos = 0
    for m in re.finditer(r"\*\*(.+?)\*\*|`([^`]+)`", text):
        if m.start() > pos:
            set_font(par.add_run(text[pos:m.start()]), size)
        if m.group(1) is not None:
            set_font(par.add_run(m.group(1)), size, bold=True)
        else:
            r = par.add_run(m.group(2)); set_font(r, size); r.font.name = "Consolas"
        pos = m.end()
    if pos < len(text):
        set_font(par.add_run(text[pos:]), size)


def add_table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\|\s*-", r)]
    ncol = max(len(r) for r in cells)
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(cells):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            add_rich(p, r[j] if j < len(r) else "", size=9.5)
            if i == 0:
                for run in p.runs:
                    run.font.bold = True
    doc.add_paragraph()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path, required=True)
    ap.add_argument("--img", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = FONT; st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT); st.font.size = Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9)

    lines = a.md.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            add_table(doc, lines[i:j]); i = j; continue
        if ln.startswith("# "):
            p = doc.add_paragraph(); set_font(p.add_run(ln[2:]), 16, bold=True)
        elif ln.startswith("## "):
            p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(14)
            set_font(p.add_run(ln[3:]), 13.5, bold=True, color=(0x1f, 0x3a, 0x5f))
        elif ln.startswith("### "):
            p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(8)
            set_font(p.add_run(ln[4:]), 11.5, bold=True)
        elif ln.strip() == "---":
            pass
        elif re.match(r"^!\[(.*)\]\((.+)\)$", ln.strip()):        # 마크다운 그림 줄 (2026-12-07)
            m_ = re.match(r"^!\[(.*)\]\((.+)\)$", ln.strip())
            ip = Path(a.md).parent / m_.group(2)
            if ip.exists():
                doc.add_picture(str(ip), width=Inches(6.3))
                set_font(doc.add_paragraph().add_run(m_.group(1)), size=9, color=(0x66, 0x66, 0x66))
        elif ln.startswith("(첨부 그림") and a.img:
            doc.add_picture(str(a.img), width=Inches(6.5))
            p = doc.add_paragraph(); set_font(p.add_run("그림. 16주 로드맵 위의 현재 위치"), 9)
        elif ln.startswith("- "):
            p = doc.add_paragraph(style="List Bullet"); add_rich(p, ln[2:])
        elif re.match(r"^\d+\. ", ln):
            p = doc.add_paragraph(style="List Number"); add_rich(p, re.sub(r"^\d+\. ", "", ln))
        elif ln.strip():
            p = doc.add_paragraph(); add_rich(p, ln)
        i += 1
    doc.save(a.out)
    print("저장:", a.out)


if __name__ == "__main__":
    main()
