"""Build `reports/summary_th.docx`: a plain-language Thai summary of the study, told as a story.

The order is problem -> starting point -> one run -> main result -> late, not wrong -> why
(the queue) -> recovery -> the median trap -> proposals -> wrap-up. Every figure file under
`figures/` is placed where the narrative needs it: 20 PNG files, 18 unique images.

    uv run --no-project --with python-docx python reports/build_summary_th.py [project_root]

`python-docx` is used through an ephemeral uv environment, so it is not a project
dependency. The prose and its numbers were written from `analysis.md` and
`results/`. Only the per-block captions in the "does it repeat?" grids are read live
from `results/main/run_summary.csv`. If the results change, re-check the text.

Thai text is complex script. Word renders it with the `w:cs` font and the
`bCs`/`iCs`/`szCs` properties, so every run and style sets those explicitly
(Leelawadee UI, with the language tagged th-TH).
"""
import csv
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "summary_th.docx"
FONT, CODE_FONT = "Leelawadee UI", "Consolas"
INK2 = RGBColor(0x55, 0x55, 0x55)
USED_FIGS: list[str] = []


# ------------------------------------------------------------------ Thai-safe font helpers
def _rfonts(rpr, name):
    """Set every font slot (ascii, hAnsi, eastAsia, cs) of a run/style property element to `name`, dropping theme fonts."""
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(att)) is not None:
            del rf.attrib[qn(att)]
    for att in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(att), name)


def _cs_twins(rpr):
    """Mirror bold, italic and size onto their complex-script twins (bCs, iCs, szCs), which Word uses for Thai text."""
    for src, dst in (("w:b", "w:bCs"), ("w:i", "w:iCs")):
        if rpr.find(qn(src)) is not None and rpr.find(qn(dst)) is None:
            rpr.append(OxmlElement(dst))
    sz = rpr.find(qn("w:sz"))
    if sz is not None:
        szcs = rpr.find(qn("w:szCs"))
        if szcs is None:
            szcs = OxmlElement("w:szCs")
            rpr.append(szcs)
        szcs.set(qn("w:val"), sz.get(qn("w:val")))


def style_fonts(doc):
    """Give the built-in styles used here a Thai-capable font, sizes, Thai language tag, spacing and heading colour."""
    sizes = {"Normal": 10.5, "Title": 22, "Subtitle": 12.5, "Heading 1": 15, "Heading 2": 12.5,
             "Heading 3": 11, "Caption": 9, "List Bullet": 10.5, "List Number": 10.5, "Quote": 10.5}
    for name, size in sizes.items():
        st = doc.styles[name]
        st.font.size = Pt(size)
        rpr = st.element.get_or_add_rPr()
        _rfonts(rpr, FONT)
        lang = rpr.find(qn("w:lang"))
        if lang is None:
            lang = OxmlElement("w:lang")
            rpr.append(lang)
        lang.set(qn("w:bidi"), "th-TH")
        _cs_twins(rpr)
    pf = doc.styles["Normal"].paragraph_format
    pf.space_after, pf.line_spacing = Pt(5), 1.2
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        doc.styles[name].font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)
        doc.styles[name].paragraph_format.space_before = Pt(14 if name == "Heading 1" else 9)
        doc.styles[name].paragraph_format.space_after = Pt(4)


def run(par, text, bold=False, italic=False, code=False, size=None, color=None):
    """Append one formatted text run to paragraph `par` and return it (code=True uses a monospace font)."""
    r = par.add_run(text)
    r.bold, r.italic = bold or None, italic or None
    if size:
        r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    rpr = r._element.get_or_add_rPr()
    _rfonts(rpr, CODE_FONT if code else FONT)
    _cs_twins(rpr)
    return r


def rich(par, text, **kw):
    """Append `text` to `par`, turning **bold** and `code` markup into formatted runs."""
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            run(par, part[2:-2], bold=True, **kw)
        elif part.startswith("`"):
            run(par, part[1:-1], code=True, **kw)
        else:
            run(par, part, **kw)


def P(doc, text, style=None, **kw):
    """Add a paragraph (optionally with a style) containing `text` with inline markup; returns the paragraph."""
    p = doc.add_paragraph(style=style)
    rich(p, text, **kw)
    return p


def BUL(doc, items):
    """Add one bulleted paragraph per item."""
    for it in items:
        P(doc, it, style="List Bullet")


def NUM(doc, items):
    """Add one numbered paragraph per item."""
    for it in items:
        P(doc, it, style="List Number")


def H(doc, text, level):
    """Add a heading of the given level with inline markup."""
    h = doc.add_heading(level=level)
    rich(h, text)
    return h


def shade(cell, fill):
    """Fill a table cell's background with the hex colour `fill`."""
    tcpr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def TABLE(doc, header, rows, widths_cm=None, font_size=9.5):
    """Add a bordered table with a shaded bold header row, optional column widths in cm, and a blank paragraph after it."""
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.paragraphs[0].text = ""
        rich(c.paragraphs[0], f"**{h}**", size=font_size)
        shade(c, "E9E9E9")
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].paragraphs[0].text = ""
            rich(cells[i].paragraphs[0], str(v), size=font_size)
    if widths_cm:
        for row in t.rows:
            for i, w in enumerate(widths_cm):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def CALLOUT(doc, text):
    """Add a full-width, lightly shaded one-cell box holding `text` (used for the story's summary)."""
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    shade(c, "F3F3F3")
    c.paragraphs[0].text = ""
    rich(c.paragraphs[0], text)
    c.width = Cm(17.0)
    doc.add_paragraph()


def FIGURE(doc, rel, label, caption, read=None, see=None, caution=None, width=16.5):
    """Insert one figure file centred at `width` cm, record it in USED_FIGS, and add a caption plus optional 'how to read / what you see / caution' paragraphs."""
    path = ROOT / rel
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    USED_FIGS.append(rel)
    p = doc.add_paragraph(style="Caption")
    run(p, f"{label} ", bold=True)
    rich(p, caption)
    run(p, f"  (ไฟล์ {rel})", color=INK2, size=8)
    for title, text in (("อ่านอย่างไร", read), ("เห็นอะไร", see), ("ข้อควรระวัง", caution)):
        if text:
            q = doc.add_paragraph()
            run(q, title + ": ", bold=True)
            rich(q, text)


def GRID(doc, items, cols=2, width=8.1):
    """items: list of (rel_path, caption_lines). Images in a borderless table, captions below each."""
    rows = (len(items) + cols - 1) // cols
    t = doc.add_table(rows=rows, cols=cols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, (rel, lines) in enumerate(items):
        cell = t.rows[k // cols].cells[k % cols]
        cell.width = Cm(width + 0.3)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(ROOT / rel), width=Cm(width))
        USED_FIGS.append(rel)
        for i, line in enumerate(lines):
            q = cell.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            q.paragraph_format.space_after = Pt(1)
            rich(q, line, size=8.5 if i else 9, color=None if i == 0 else INK2)
    doc.add_paragraph()


# ------------------------------------------------------------------ numbers for the per-block grid
summary = list(csv.DictReader(open(ROOT / "results" / "main" / "run_summary.csv")))
blk: dict = {}
for r in summary:
    blk.setdefault((r["load"], int(r["budget"]), int(r["seed"])), {})[r["arm"][0]] = r


def block_items(load):
    """Return (figure path, caption lines) for the six timelines of one load. Seeds are rows and budgets columns; the P95 and peak-waiting numbers are read from run_summary.csv."""
    items = []
    for s in (101, 202, 303):
        for b in (512, 2048):
            x = blk[(load, b, s)]
            p95 = " · ".join(f"{k} {float(x[k]['probe_exposure_ttft_sched_p95']):.2f}" for k in "ABC")
            wait = " · ".join(f"{k} {float(x[k]['peak_waiting']):.0f}" for k in "ABC")
            items.append((f"figures/timelines/timeline_s{s}_{load}_b{b}.png",
                          [f"**seed {s} · โควตา {b}**", f"P95 (วินาที): {p95}", f"รอคิวสูงสุด: {wait} คำขอ"]))
    return items


# ------------------------------------------------------------------ the story
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.0)
style_fonts(doc)

rich(doc.add_paragraph(style="Title"), "งานเท่าเดิม แต่บางคนรอนานขึ้น 13–22 เท่า")
rich(doc.add_paragraph(style="Subtitle"), "เรื่องเล่าจากการทดลอง: เมื่อ prompt ยาวมาพร้อมกันใน vLLM")
P(doc, "ทดลองจริงบน NVIDIA GeForce RTX 3080 12 GB (WSL2) · vLLM 0.34.0 · โมเดล Qwen2.5-1.5B-Instruct · ข้อมูล LongBench-E "
       "(hotpotqa_e) · 36 รอบ รอบละ 7 นาที · 27 พฤศจิกายน 2026", size=9, color=INK2)

CALLOUT(doc, "**เรื่องย่อ** เราส่งคำถามชุดเดียวกัน จำนวน token เท่ากัน ในเวลาเดียวกัน เข้าเซิร์ฟเวอร์ LLM สามแบบ ต่างกันแค่จังหวะที่"
             "คำถามยาวเข้ามา ตอนเครื่องทำงานหนัก การปล่อยให้คำถามยาวมากองพร้อมกันในนาทีเดียว ทำให้คำถามสั้นกลุ่มที่โชคร้ายที่สุด 5% "
             "ต้องรอคำแรกของคำตอบ 19–32 วินาที แทนที่จะเป็น 1–2 วินาที คำตอบที่ถูกหายไปรอบละ 10–13 ข้อจาก 140 ข้อเพราะมาไม่ทันกำหนด "
             "ทั้งที่ค่าเฉลี่ยและค่ากลางดูปกติดี สาเหตุคือคิวที่ล้นจากงานที่มาเกินกำลังเครื่องชั่วคราว และการเพิ่มโควตา token ต่อรอบช่วยลดได้ราวหนึ่งในสาม")

# ---------------------------------------------------------------- 1 problem
H(doc, "1. ปัญหา: ค่าเฉลี่ยบอกเราไม่หมด", 1)
P(doc, "ลองนึกถึง**ร้านอาหารที่มีครัวเดียว รับออเดอร์แบบมาก่อนได้ก่อน** ลูกค้าบางคนสั่งเมนูเดียว (คำถามสั้น) บางคนสั่งโต๊ะจีน (คำถามยาวที่แนบเอกสาร"
       "หลายหน้า) ถ้าโต๊ะจีนมาแบบเว้นระยะ ครัวทำทัน ลูกค้าเมนูเดียวรอนิดเดียว แต่ถ้าโต๊ะจีนหลายสิบโต๊ะมาพร้อมกันในนาทีเดียว ครัวทำไม่ทัน "
       "ออเดอร์เล็กที่มาตอนนั้นต้องไปต่อท้ายแถว")
P(doc, "เซิร์ฟเวอร์ LLM ที่ใช้ vLLM ทำงานคล้ายกัน คนดูแลระบบมักวัดสุขภาพด้วยตัวเลขเฉลี่ย เช่น จำนวน token ต่อวินาที เวลาตอบเฉลี่ย หรือค่ากลาง "
       "(median) ตัวเลขพวกนี้บอกว่า **\"งานทั้งหมดมากแค่ไหน\"** แต่ไม่บอกว่า **\"งานมาพร้อมกันแค่ไหน\"**")
P(doc, "คำถามที่เราอยากตอบจึงเป็น: **ถ้างานรวมเท่าเดิมทุกอย่าง แค่จังหวะที่คำถามยาวเข้ามาต่างกัน คนที่ส่งคำถามสั้นจะได้รับผลกระทบแค่ไหน "
       "และถ้าได้รับผล ต้องรอนานแค่ไหนกว่าระบบจะกลับมาปกติ**")
P(doc, "เรื่องนี้สำคัญเพราะผู้ใช้ที่รอตัวอักษรแรกของคำตอบนานครึ่งนาทีคือประสบการณ์ที่แย่ และถ้าระบบมีกำหนดเวลา (deadline) คำตอบที่มาช้าก็เท่ากับ"
       "ไม่ได้คำตอบ แต่ dashboard ที่ดูแค่ค่าเฉลี่ยอาจไม่เห็นปัญหานี้เลย")

# ---------------------------------------------------------------- 2 starting point
H(doc, "2. เราเริ่มจากอะไร", 1)
H(doc, "สิ่งที่รู้อยู่แล้ว และช่องว่างที่ยังไม่มีใครวัด", 2)
BUL(doc, [
    "งานวิจัยและเอกสารของ vLLM อธิบายไว้แล้วว่าเมื่อจัดคิวแบบมาก่อนได้ก่อน คำขอสั้นอาจต้องรอหลังคำขอยาว (head-of-line blocking) "
    "และข้อมูลจากระบบจริงก็แสดงว่าคำขอมักมาเป็นระลอก",
    "แต่เราไม่เจอการทดลองที่**ล็อกทุกอย่างไว้เท่ากัน** (คำขอชุดเดียวกัน token เท่ากัน เวลาส่งเท่ากัน) แล้วเปลี่ยนแค่**ลำดับ** "
    "เพื่อดูว่า \"จังหวะ\" อย่างเดียวมีผลแค่ไหน การทดลองนี้จึงเป็นการทำซ้ำแบบควบคุมและต่อยอด ไม่ใช่การค้นพบกลไกใหม่",
])
H(doc, "คำถามของการทดลอง", 2)
NUM(doc, [
    "ถ้าคำขอ จำนวน token และเวลาส่งเหมือนกันทุกอย่าง แค่ให้คำถามยาวมากระจุกกัน คำถามสั้นจะช้าลงแค่ไหน (ดูกลุ่มที่ช้าที่สุด 5% หรือ P95)",
    "หลังคำถามยาวหยุดเข้ามา ต้องใช้เวลานานเท่าไรกว่าคำถามสั้นจะกลับมาเร็วเหมือนเดิม",
    "การตั้ง**โควตา token ต่อรอบ** (`max_num_batched_tokens` คือจำนวน token สูงสุดที่ vLLM ทำได้ในหนึ่งรอบการทำงาน) ที่ 512 กับ 2048 "
    "เปลี่ยนผลนี้อย่างไร",
])
H(doc, "ออกแบบการทดลองให้ยุติธรรม", 2)
P(doc, "แต่ละรอบยาว 7 นาที: **baseline** 60 วินาที (มีแต่คำถามทดสอบ) → **exposure** 240 วินาที (คำถามทดสอบ + งานอื่น ซึ่งหนึ่งในสี่เป็น"
       "คำถามยาว) → **recovery** 120 วินาที (กลับมามีแต่คำถามทดสอบ) \"คำถามทดสอบ\" (probe) คือคำถามสั้นที่ส่งทุก 3 วินาที เหมือนกันทุกแบบทุกวินาที "
       "ใช้เป็นลูกค้าทดสอบวัดว่าระบบตอบเร็วแค่ไหน")
P(doc, "สามแบบที่เปรียบเทียบ ต่างกันแค่ว่าคำถามยาวอยู่ตรงไหน:")
BUL(doc, [
    "**A กระจาย**: คำถามยาวเว้นระยะเท่า ๆ กันตลอดช่วง exposure",
    "**B กระจุก**: คำถามยาวทั้งหมดมาติดกันในนาทีสุดท้ายของ exposure",
    "**C สุ่ม**: สุ่มลำดับ",
])
P(doc, "ทำครบ 3 แบบ × โควตา 2 ค่า × ระดับงาน 2 ระดับ (**งานหนัก** = เฉลี่ยราว 71% ของกำลังเครื่อง, **งานเบา** = ราว 35%) × ทำซ้ำ 3 ชุด "
       "= **36 รอบ** ทุกรอบสำเร็จ ไม่มีคำขอล้มเหลว และโปรแกรมส่งคำขอตรงเวลา")
FIGURE(doc, "figures/fig1_length_histogram.png", "รูปที่ 1",
       "งานของทั้งสามแบบเท่ากันทุกแท่ง",
       read="แท่งสีเทาอ่อนคือคำถามสั้น (ไม่เกิน 6,000 token) แท่งสีเข้มคือคำถามยาว (14,000 token ขึ้นไป) แถวบนคืองานเบา แถวล่างคืองานหนัก",
       see="ทั้งสามแบบมีจำนวนคำถามและ token รวมเท่ากันเป๊ะ (เช่น 2,383,338 token ตอนงานหนัก) สิ่งเดียวที่ต่างคือ**ลำดับเวลา** "
           "ซึ่งเราตรวจด้วยโปรแกรมทั้งก่อนและหลังรัน")

# ---------------------------------------------------------------- 3 one run
H(doc, "3. เกิดอะไรขึ้นในหนึ่งรอบ", 1)
P(doc, "ภาพนี้คือ 7 นาทีของรอบหนึ่งตอนงานหนัก (โควตา 512) ทั้งสามแบบวางเทียบกัน เรื่องสำคัญเกิดในนาทีสุดท้ายของช่วง exposure")
FIGURE(doc, "figures/fig2_timeline_high_b512.png", "รูปที่ 2",
       "เหตุการณ์ตลอดหนึ่งรอบ งานหนัก โควตา 512 (seed 101)",
       read="แถวที่ 1 token ที่ส่งเข้ามาต่อวินาที · แถวที่ 2 จุดละหนึ่งคำถามทดสอบ ความสูงคือเวลารอตัวอักษรแรก (สเกล log: 0.1, 1, 10 วินาที) · "
            "แถวที่ 3 จำนวนคำขอที่รอคิวในเซิร์ฟเวอร์ · แถวที่ 4 หน่วยความจำ KV cache ที่ใช้ · พื้นเทาคือช่วง exposure · "
            "เส้นดำคือเวลาที่คำถามยาวตัวสุดท้ายมาถึง",
       see="ใน B พอคำถามยาวเริ่มมากองกัน (แถว 1 แท่งสูงเกือบ 18,000 token/วินาที ขณะที่เครื่องทำได้ราว 12,300) คิวโตขึ้นเรื่อย ๆ จนมีคำขอรอ"
           "พร้อมกันราว 30 คำขอ เวลารอของคำถามทดสอบพุ่งจากไม่ถึง 1 วินาทีเป็นราว 30 วินาที และลดลงเมื่อคิวระบายหมด ราว 40 วินาทีหลังคำถามยาว"
           "ตัวสุดท้ายมาถึง ส่วน A และ C ไม่มีคิวสะสม",
       caution="หน่วยความจำไม่เคยเต็ม (ไม่ถึง 40%) ปัญหาจึงไม่ได้มาจากหน่วยความจำ")

# ---------------------------------------------------------------- 4 main result
H(doc, "4. ผลหลัก: กลุ่มที่โชคร้ายที่สุดรอนานขึ้น 13–22 เท่า (เฉพาะตอนงานหนัก)", 1)
FIGURE(doc, "figures/fig3_p95_ttft.png", "รูปที่ 3",
       "เวลารอตัวอักษรแรกของกลุ่มที่ช้าที่สุด 5% (P95) ของคำถามทดสอบในช่วง exposure",
       read="4 ช่องคือ งานเบา/หนัก × โควตา 512/2048 · จุดละหนึ่งรอบ · ขีดดำคือค่าเฉลี่ยของ 3 ชุดซ้ำ · เส้นเทาเชื่อมรอบในชุดเดียวกัน · "
            "แกนตั้งเป็นสเกล log",
       see="งานหนัก: B สูงกว่า A ราว 13–22 เท่า และเป็นแบบนี้ครบทั้ง 3 ชุด · งานเบา: ไม่ต่างกันชัด · C สูงกว่า A เล็กน้อย")
TABLE(doc, ["ระดับงาน", "โควตา", "A กระจาย", "B กระจุก", "C สุ่ม", "B ช้ากว่า A"], [
    ["หนัก", "512", "1.4–1.7", "27.6–31.5", "1.9–2.2", "16–22 เท่า"],
    ["หนัก", "2048", "1.1–1.5", "18.6–21.7", "1.5–1.7", "13–19 เท่า"],
    ["เบา", "512", "1.2–1.5", "1.3–1.6", "1.3–1.7", "ไม่ต่างชัด"],
    ["เบา", "2048", "0.9–1.3", "1.0–1.3", "1.2–1.6", "ไม่ต่างชัด"],
], widths_cm=[2.2, 1.8, 2.6, 2.6, 2.4, 5.4])
P(doc, "ตัวเลขคือ P95 เป็นวินาที ช่วงตัวเลขคือค่าต่ำสุดถึงสูงสุดจาก 3 ชุดซ้ำ ทำไมงานเบาไม่มีผล? เพราะแม้นาทีที่กระจุกที่สุดก็ใช้กำลังเครื่องแค่ราว 62% "
       "คิวจึงไม่เกิด ผลนี้เป็นเรื่องของ**ช่วงที่งานเข้ามาเกินกำลังเครื่อง** ไม่ใช่เรื่องลำดับเฉย ๆ", size=10, color=INK2)

H(doc, "ผลนี้เกิดซ้ำไหม? ดูครบทั้ง 12 block", 2)
P(doc, "เพื่อให้แน่ใจว่าไม่ใช่เรื่องบังเอิญของรอบเดียว นี่คือ timeline ของทุก block (อ่านแบบเดียวกับรูปที่ 2) ตอนงานหนักทุก block ของ B มี \"ภูเขา\" "
       "ของคิวในนาทีสุดท้ายเหมือนกันหมด ตอนงานเบาไม่มี block ไหนมีคิวสะสมเลย (แถว seed 101 ในรูปที่ 4ก คือรอบเดียวกับรูปที่ 2 และรูปที่ 9)")
P(doc, "**รูปที่ 4ก** งานหนัก: แถวคือ seed 101 / 202 / 303 คอลัมน์ซ้ายโควตา 512 ขวาโควตา 2048", style="Caption")
GRID(doc, block_items("high"))
P(doc, "**รูปที่ 4ข** งานเบา: จัดวางแบบเดียวกัน", style="Caption")
GRID(doc, block_items("low"))

# ---------------------------------------------------------------- 5 late not wrong
H(doc, "5. คำตอบไม่ได้ผิด แต่มาไม่ทัน", 1)
P(doc, "คำถามต่อมาคือ ความช้านี้ทำให้คำตอบแย่ลงด้วยหรือเปล่า? คำตอบคือ**ไม่** คำตอบของคำถามทดสอบ**เหมือนกันทุกตัวอักษร**ทั้งสามแบบ "
       "(เทียบ 1,680 คู่ ไม่ต่างกันเลย) แต่คำตอบเหล่านั้น**มาช้า**")
FIGURE(doc, "figures/fig5_quality_deadline.png", "รูปที่ 5",
       "ทันเวลาและความถูกต้องของคำขอทั้งหมดในรอบ",
       read="แต่ละแถว: ทำเสร็จ / ทันกำหนด 6 วินาที / ถูกและทันเวลา / ถูกแบบตรงเป๊ะ (EM) / คะแนน F1 · จุดละหนึ่งรอบ ขีดดำคือค่าเฉลี่ย",
       see="งานหนัก: B ทันเวลาเหลือราว 78–80% (A และ C เกือบ 100%) และ \"ถูกและทันเวลา\" ลดลง แต่แถวความถูกต้อง (EM, F1) แทบเท่ากันทุกแบบ",
       caution="แกนตั้งแต่ละแถวซูมไม่เท่ากัน และรูปนี้รวมงานอื่นด้วย ตารางด้านล่างนับเฉพาะคำถามทดสอบ")
TABLE(doc, ["โควตา (งานหนัก)", "A กระจาย", "B กระจุก", "คำตอบถูกที่หายไปเพราะมาช้า"], [
    ["512", "61–63 ข้อ", "48–50 ข้อ", "12–13 ข้อต่อรอบ (19–21% ของที่ A ทำได้)"],
    ["2048", "61–63 ข้อ", "50–52 ข้อ", "10–11 ข้อต่อรอบ (16–18%)"],
], widths_cm=[3.0, 2.8, 2.8, 8.4])
P(doc, "ตารางนับคำตอบที่ \"ถูกและทันกำหนด 6 วินาที\" จากคำถามทดสอบทั้งรอบ 140 ข้อ (รวม 20 ข้อช่วง baseline ที่ไม่โดนผลกระทบ) "
       "คำถามที่มาช้าอยู่ในช่วง exposure 16–18 ข้อ และช่วง recovery 7–12 ข้อ A และ C ไม่เสียเลยสักข้อ", size=10, color=INK2)

# ---------------------------------------------------------------- 6 why
H(doc, "6. ทำไมถึงช้า: เพราะรอคิว ไม่ใช่เพราะคำนวณช้า", 1)
P(doc, "vLLM บอกเวลาของแต่ละคำขอแยกเป็นสองส่วน: **เวลารอคิว** กับ**เวลาตั้งแต่ได้เริ่มทำจนได้คำแรก** เราจึงแยกได้ว่าเวลาหายไปไหน")
FIGURE(doc, "figures/fig6_probe_ttft_decomposition.png", "รูปที่ 6",
       "แยกเวลารอตัวอักษรแรกของคำถามทดสอบช่วง exposure",
       read="แถวบนเวลารอคิว · แถวกลางเวลาตั้งแต่ได้เริ่มทำจนได้คำแรก · แถวล่างเวลารวมที่ฝั่งผู้ส่งเห็น (ทุกแถวเป็นค่า P95)",
       see="B รอคิวราว 20–30 วินาที ส่วนเวลาเริ่มทำจนได้คำแรกใกล้เคียงกันทุกแบบ (ราว 0.6–0.8 วินาที)",
       caution="P95 ของแต่ละส่วนบวกกันไม่ได้ เพราะอาจมาจากคนละคำถาม เราจึงตรวจรายข้อเพิ่ม: คำถามที่เป็นค่า P95 ใน B ใช้เวลา 95–98% "
               "ไปกับการรอคิว (เช่น รอ 27.0 จาก 27.6 วินาที)")
P(doc, "แล้วคิวมาจากไหน? เราลองนับ**งานค้าง** คือ token ที่เข้ามาแล้วแต่ยังไม่ได้เริ่มตอบ (วิเคราะห์หลังเห็นผล: post hoc)")
FIGURE(doc, "figures/posthoc/figP1_backlog_high_load.png", "รูปที่ 7",
       "งานค้างและเวลารอคิวรายข้อ ตอนงานหนัก (post hoc)",
       read="แถวบนงานค้างตลอดรอบ ทุกชุด (เส้นหนาคือ seed 101) · แถวล่างเวลารอคิวของคำถามทดสอบแต่ละข้อ (seed 101) · ซ้ายโควตา 512 ขวาโควตา 2048",
       see="งานค้างของ B เป็นรูปภูเขา ขึ้นถึงราว 400,000 token (โควตา 512) แล้วลดลงเกือบเป็นเส้นตรง เวลารอคิวของคำถามทดสอบขึ้นลงตามภูเขานั้นพอดี "
           "แบบจำลองคิวง่าย ๆ (token ที่เข้ามา ลบ token ที่เครื่องทำได้) ทำนายเวลาที่คิวจะหมดได้ใกล้ค่าจริงภายในราว 1 วินาที",
       caution="นับงานแบบทั้งคำขอ คือนับว่าเสร็จเมื่อเห็นคำแรก เส้นจึงเป็นขั้นบันไดและสูงกว่าความจริงเล็กน้อย ไม่ใช่ความเร็วของ GPU แบบต่อเนื่อง")
P(doc, "สรุปกลไก: ในนาทีที่กระจุก งานเข้ามา 17,600 token/วินาที แต่เครื่องทำได้ราว 11,000–12,400 (แล้วแต่โควตา) งานส่วนเกินจึงสะสมเป็นคิว "
       "และคำถามสั้นที่มาทีหลังต้องต่อแถว"
       "ตามลำดับ ไม่มีปัญหาหน่วยความจำ (ใช้ไม่ถึง 40%) และไม่มีการพักงานกลางคัน (preemption = 0)")

# ---------------------------------------------------------------- 7 recovery
H(doc, "7. นานแค่ไหนกว่าระบบจะกลับมาปกติ", 1)
BUL(doc, [
    "**B**: หลังคำถามยาวตัวสุดท้ายมาถึง คิวต้องใช้เวลา **41–44 วินาที** (โควตา 512) หรือ **28–30 วินาที** (โควตา 2048) จึงจะว่าง",
    "**A และ C**: คิวว่างภายในครึ่งวินาที",
])
FIGURE(doc, "figures/fig4_recovery.png", "รูปที่ 8",
       "เวลากลับสู่ปกติตามตัววัดหลักที่กำหนดไว้ก่อนทดลอง",
       read="จุดละหนึ่งรอบ ค่าต่ำสุดที่เป็นไปได้คือ 36 วินาที (ต้องเร็วเท่าปกติติดกัน 3 ช่วง ช่วงละ 12 วินาที) จุดโปร่งที่ 120 วินาทีคือยังไม่กลับมาภายใน "
            "120 วินาที ขีดดำคือค่ามัธยฐานของ 3 ชุด",
       see="งานหนัก B ใช้ 60–96 วินาทีหรือเกิน 120 แต่ A และ C ก็มีบางรอบที่ช้าหรือไม่ผ่าน ทั้งที่ไม่มีคิวเลย",
       caution="เกณฑ์ของตัววัดนี้ (ห่างจากปกติไม่เกิน 10%) แคบกว่าความแกว่งปกติของเครื่องนี้ ส่วนหนึ่งเพราะ GPU ลดความเร็วเมื่อว่างเกิน 2 วินาที "
               "เรารายงานตามนิยามเดิมโดยไม่แก้ย้อนหลัง แต่ \"เวลาที่คิวว่าง\" ด้านบนตอบคำถามนี้ได้ชัดกว่า และถ้าใช้เกณฑ์ที่หลวมขึ้นที่กำหนดไว้ล่วงหน้า "
               "(25% หรือ 50%) A และ C กลับมาปกติที่ 36 วินาทีเกือบทุกรอบ ส่วน B ใช้ 60–84 วินาที")

# ---------------------------------------------------------------- 8 median trap
H(doc, "8. กับดักของค่ากลาง: ทำไม dashboard จะไม่เห็นปัญหา", 1)
P(doc, "ช่วงงานหนัก ค่ากลางเวลารอของ B (0.35–0.38 วินาที) กลับ**ต่ำที่สุด**ในสามแบบ (A 0.37–0.52 วินาที) และต่ำกว่าช่วง baseline (0.47–0.57) ด้วย "
       "เพราะสามนาทีแรกของ exposure ใน B ไม่มีคำถามยาวเลย และ GPU ที่ทำงานต่อเนื่องไม่ลดความเร็ว ถ้าดูแค่ค่ากลางกับจำนวน token รวม "
       "B จะดูเป็นแบบที่สุขภาพดีที่สุด ทั้งที่คำถามทดสอบ 24–30 จาก 140 ข้อได้คำตอบเกินกำหนด (ดูรูปที่ 2 และ 3 ประกอบ)")

# ---------------------------------------------------------------- 9 proposals
H(doc, "9. แนวทางที่เสนอ", 1)
H(doc, "9.1 แนวทางที่ทดสอบแล้ว: เพิ่มโควตา token ต่อรอบ", 2)
P(doc, "เราเทียบโควตา token ต่อรอบ (`max_num_batched_tokens`) 512 กับ 2048 ภายใต้งานเดียวกัน ผลคือโควตา 2048 ลดเวลารอของกลุ่มที่โชคร้ายใน B "
       "ได้ **31–33%** (เช่น 27.6 → 18.6 วินาที) คิวว่างเร็วขึ้น 31–33% และคำตอบที่หายไปลดจาก 12–13 เหลือ 10–11 ข้อ")
FIGURE(doc, "figures/fig2_timeline_high_b2048.png", "รูปที่ 9",
       "รอบเดียวกับรูปที่ 2 แต่ใช้โควตา 2048",
       see="\"ภูเขา\" ของ B เตี้ยลงและจบเร็วขึ้น: คำขอรอคิวสูงสุดราว 23 (เดิมราว 30) เวลารอสูงสุดราว 20 วินาที (เดิมราว 30) "
           "คิวว่างราว 28 วินาทีหลังคำถามยาวตัวสุดท้ายมาถึง (เดิมราว 41)",
       caution="ช่วยได้ราวหนึ่งในสาม แต่ไม่ได้ทำให้ปัญหาหายไป B ยังช้ากว่า A ราว 13–19 เท่า")
BUL(doc, [
    "**ทำไมช่วยได้มากกว่าที่คิด** (post hoc): เครื่องเร็วขึ้นแค่ราว 13% แต่ส่วนที่ \"เกินกำลัง\" ของนาทีที่กระจุกหดลง 21% และคิวระบายเร็วขึ้น 15% "
    "สองอย่างรวมกันทำให้เวลารอคิวลดลงราว 31% (ดูภูเขาซ้ายกับขวาในรูปที่ 7)",
    "**ราคาที่ต้องจ่าย**: คำถามที่ไม่ต้องรอคิวใช้เวลาตั้งแต่เริ่มทำจนได้คำแรกนานขึ้นเล็กน้อย (P95 ราว 0.71–0.79 วินาที เทียบกับ 0.56–0.58) "
    "ในการทดลองนี้ผลดีมากกว่าผลเสีย",
])
H(doc, "9.2 แนวทางที่ข้อมูลชี้ (ยังไม่ได้ทดสอบเป็นมาตรการโดยตรง)", 2)
BUL(doc, [
    "**อย่าให้งานยาวมากองพร้อมกัน**: แบบ A ที่งานรวมเท่ากันแต่กระจายเท่า ๆ กันไม่มีคิวเลย การกระจายงานยาวตั้งแต่ต้นทาง (เช่น จำกัดจำนวน"
    "คำขอยาวที่รับต่อช่วงเวลา) จึงน่าจะช่วยได้ แต่ในระบบจริงต้องหน่วงงานยาวบางส่วนไว้ ซึ่งเรายังไม่ได้วัดผลต่องานยาวเหล่านั้น",
    "**วางกำลังเครื่องเผื่อช่วงพีคของงานยาว ไม่ใช่ค่าเฉลี่ย**: ตอนงานเบา แม้นาทีที่กระจุกที่สุดก็ไม่เกินกำลังเครื่อง จึงไม่มีปัญหาเลย",
    "**เฝ้าดูให้ถูกตัว**: ดูอัตรา token ที่เข้ามาในช่วงสั้น ๆ (เช่น ทุก 10 วินาที) เทียบกับกำลังเครื่อง และดูเวลารอของกลุ่มที่ช้าที่สุด (P95) "
    "กับสัดส่วนที่ทันกำหนด แทนที่จะดูแค่ค่าเฉลี่ยหรือค่ากลาง",
    "**วัดผลให้เห็นคิว**: เวลาทดสอบระบบ ให้ส่งงานตามเวลาจริงโดยไม่รอคำตอบ (open loop) และนับเวลาจากเวลาที่ควรส่ง และระวังว่า GPU บางรุ่น"
    "ลดความเร็วเมื่อว่าง ซึ่งทำให้ผลช่วงงานเบาแกว่ง",
])
H(doc, "9.3 แนวทางที่น่าลองต่อ", 2)
BUL(doc, [
    "นโยบายจัดคิวที่ไม่ใช่มาก่อนได้ก่อนล้วน ๆ เช่น ให้คำขอสั้นได้ก่อน (priority) หรือข้อเสนอ shortest-remaining-prefill-first ของ vLLM",
    "จำกัดสัดส่วน token ที่คำขอยาวตัวเดียวใช้ได้ต่อรอบ (`--long-prefill-token-threshold`) ซึ่งมีรายงานข้อควรระวังในรุ่นปัจจุบัน",
    "หาจุดเปลี่ยนระหว่างงานเบากับงานหนัก ว่าที่ระดับงานเท่าไรปัญหาเริ่มเกิด และทดสอบบน GPU หรือโมเดลอื่น",
])

# ---------------------------------------------------------------- 10 wrap-up
H(doc, "10. สรุปทั้งเรื่อง", 1)
NUM(doc, [
    "**ปัญหา**: ค่าเฉลี่ยและค่ากลางบอกว่างานมากแค่ไหน แต่ไม่บอกว่างานมาพร้อมกันแค่ไหน",
    "**สิ่งที่พบ**: ตอนงานหนัก งานยาวที่มากองพร้อมกันทำให้คำถามสั้นกลุ่มที่โชคร้ายรอนานขึ้น 13–22 เท่า และคำตอบที่ถูกหายไปรอบละ 10–13 ข้อเพราะมาช้า "
    "ตอนงานเบาไม่มีผล",
    "**สาเหตุ**: คิวที่ล้นในช่วงที่งานเข้ามาเกินกำลังเครื่อง ใช้เวลาระบาย 28–44 วินาทีหลังงานยาวหยุดเข้ามา",
    "**แนวทาง**: เพิ่มโควตา token ต่อรอบช่วยได้ราวหนึ่งในสาม (ทดสอบแล้ว) และควรกระจายงานยาว วางกำลังเครื่องเผื่อช่วงพีค "
    "และเฝ้าดู tail กับอัตรา token รายช่วงสั้น (จากหลักฐาน ยังไม่ได้ทดสอบเป็นมาตรการ)",
])
H(doc, "ข้อจำกัด", 2)
BUL(doc, [
    "ทดลองบนเครื่องเดียว (RTX 3080 บน WSL2) โมเดลเล็กหนึ่งตัว งานชนิดเดียว และ vLLM รุ่นเดียว ตัวเลขอาจต่างบนระบบอื่น",
    "ทำซ้ำแค่ 3 ชุด และลองแค่ 2 ระดับงาน ยังไม่รู้จุดเปลี่ยนที่แน่นอน",
    "คุมได้แค่ input token (output token ต่างกันเล็กน้อย ไม่เกิน 25 token ต่อรอบ)",
    "ไม่ได้รัน pilot เต็มรูปแบบ ทำให้เกณฑ์ของตัววัดการกลับสู่ปกติแคบเกินไป",
    "ส่วนที่เขียนว่า post hoc คือการวิเคราะห์หลังเห็นผล ใช้อธิบาย ไม่ได้ใช้แทนผลหลัก",
])

# ---------------------------------------------------------------- appendices
doc.add_page_break()
H(doc, "ภาคผนวก ก: ศัพท์ที่ใช้", 1)
TABLE(doc, ["คำ", "ความหมายแบบง่าย"], [
    ["token", "ชิ้นเล็ก ๆ ของข้อความที่โมเดลอ่าน ประมาณหนึ่งคำหรือส่วนของคำ"],
    ["prompt สั้น / ยาว", "คำถามพร้อมเอกสารประกอบ \"สั้น\" ไม่เกิน 6,000 token \"ยาว\" 14,000 token ขึ้นไป"],
    ["คำถามทดสอบ (probe)", "คำถามสั้นที่ส่งทุก 3 วินาที เหมือนกันทุกแบบ ใช้วัดว่าระบบตอบเร็วแค่ไหน"],
    ["TTFT", "เวลาตั้งแต่ \"เวลาที่ควรส่งคำถาม\" จนได้ตัวอักษรแรกของคำตอบ"],
    ["P95", "95% ของคำถามรอไม่เกินค่านี้ ใช้ดูกลุ่มที่โชคร้ายที่สุด 5%"],
    ["ค่ากลาง (median)", "ครึ่งหนึ่งเร็วกว่า ครึ่งหนึ่งช้ากว่า บอกคนทั่วไป ไม่บอกคนที่รอนาน"],
    ["กำหนดเวลา (deadline)", "6 วินาที ได้คำตอบครบหลังจากนี้ถือว่าไม่ทัน"],
    ["งานหนัก / งานเบา", "งานเฉลี่ยราว 71% / 35% ของกำลังเครื่อง"],
    ["คิว / งานค้าง", "งานที่เข้ามาแล้วแต่ยังไม่ได้เริ่มทำหรือยังทำไม่เสร็จ"],
    ["โควตา token ต่อรอบ", "`max_num_batched_tokens` จำนวน token สูงสุดที่ vLLM ทำได้ในหนึ่งรอบการทำงาน"],
    ["seed / block", "ชุดทดลองซ้ำ 3 ชุด (101, 202, 303) แต่ละชุดสุ่มรายละเอียดต่างกัน"],
    ["post hoc", "การวิเคราะห์ที่คิดขึ้นหลังเห็นผล ใช้อธิบาย ไม่ได้ใช้แทนผลหลัก"],
], widths_cm=[4.0, 13.0])

H(doc, "ภาคผนวก ข: รายการไฟล์กราฟทั้งหมดและตำแหน่งในเรื่อง", 1)
TABLE(doc, ["ไฟล์กราฟ (ในโฟลเดอร์ figures/)", "อยู่ในเรื่องตรงไหน"], [
    ["fig1_length_histogram", "รูปที่ 1 (บทที่ 2 เราเริ่มจากอะไร)"],
    ["fig2_timeline_high_b512", "รูปที่ 2 (บทที่ 3 เกิดอะไรขึ้นในหนึ่งรอบ)"],
    ["fig3_p95_ttft", "รูปที่ 3 (บทที่ 4 ผลหลัก)"],
    ["timelines/ ทั้ง 12 ไฟล์", "รูปที่ 4ก–4ข (บทที่ 4 ผลนี้เกิดซ้ำไหม)"],
    ["fig5_quality_deadline", "รูปที่ 5 (บทที่ 5 คำตอบไม่ผิดแต่มาไม่ทัน)"],
    ["fig6_probe_ttft_decomposition", "รูปที่ 6 (บทที่ 6 ทำไมถึงช้า)"],
    ["posthoc/figP1_backlog_high_load", "รูปที่ 7 (บทที่ 6 ทำไมถึงช้า)"],
    ["fig4_recovery", "รูปที่ 8 (บทที่ 7 นานแค่ไหนกว่าจะกลับมาปกติ)"],
    ["fig2_timeline_high_b2048", "รูปที่ 9 (บทที่ 9 แนวทางที่ทดสอบแล้ว)"],
], widths_cm=[7.5, 9.5])
P(doc, "ทุกรูปมีไฟล์ PNG, SVG และ PDF รายละเอียดเชิงเทคนิคอยู่ใน `analysis.md`, `results/main/tables.md` และ `results/posthoc/posthoc.md` "
       "แผนการทดลองและการเปลี่ยนแปลงระหว่างทางอยู่ใน `protocol.md`", size=9.5, color=INK2)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print("wrote", OUT, "| figures placed:", len(USED_FIGS), "| unique:", len(set(USED_FIGS)))
