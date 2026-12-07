"""
Build the manuscript for Radiological Physics and Technology (Springer; Research Article) from manuscript.txt and refs.py:
  Manuscript.docx  - submission file: title page, abstract + keywords, double-spaced text with continuous line numbers,
                     page numbers, figures and tables in the text, numbered [n] citations, Springer Vancouver references
  Manuscript.pdf   - the same document converted with LibreOffice
  Online_Resource_1.pdf - electronic supplementary material (tables S1-S8, note S1), via HTML + headless Chrome
Usage: python build.py
"""
import re, html, subprocess, shutil
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from refs import REFS

D = Path(__file__).resolve().parent
FIG = D / 'figures'
WORK = D.parent / 'work'
JOURNAL = 'Radiological Physics and Technology'
META_KEYS = ('TITLE', 'AUTHOR', 'AFFIL', 'EMAIL', 'ACK', 'KEYWORDS')


# ----------------------------------------------------------------------------------------- parsing
def parse_manuscript():
    lines = (D / 'manuscript.txt').read_text().split('\n')
    meta, blocks, legends, tables = {}, [], {}, {}
    i = 0
    while i < len(lines):
        l = lines[i]
        if l.startswith('#TABLEDEF'):
            n, cap = [x.strip() for x in l[len('#TABLEDEF'):].split('|', 1)]
            rows = []; i += 1
            while not lines[i].startswith('#ENDTABLE'):
                if lines[i].strip(): rows.append([c.strip() for c in lines[i].split('|')])
                i += 1
            tables[n] = (cap, rows)
        elif l.startswith('#FIGLEGEND'):
            n, f, leg = [x.strip() for x in l[len('#FIGLEGEND'):].split('|', 2)]
            legends[n] = (f, leg)
        elif l.startswith('#') and not l.startswith('##') and l[1:].split(' ')[0] in META_KEYS:
            k, v = l[1:].split(' ', 1); meta[k] = v
        elif l.startswith('#FIG '):
            blocks.append(('fig', l.split()[1]))
        elif l.startswith('#TABLE '):
            blocks.append(('tab', l.split()[1]))
        elif l.startswith('### '):
            blocks.append(('h3', l[4:]))
        elif l.startswith('## '):
            blocks.append(('h2', l[3:]))
        elif l.strip():
            blocks.append(('p', l.strip()))
        i += 1
    import tables_method as TM
    out = []
    for b in blocks:
        if b[0] == 'tab' and tables[b[1]][1] and tables[b[1]][1][0][0].startswith('@'):
            cap, rows = tables[b[1]]; tables[b[1]] = (cap, TM.make(rows[0][0][1:]))
        if b[0] == 'fig':
            f, leg = legends[b[1]]; out.append(('fig', b[1], FIG / f, leg))
        elif b[0] == 'tab':
            cap, rows = tables[b[1]]; out.append(('table', f'Table {b[1]}', cap, rows, None))
        else:
            out.append(b)
    return meta, out


def number_citations(blocks):
    order = []
    for b in blocks:
        texts = [b[1]] if b[0] == 'p' else [b[3]] if b[0] == 'fig' else []
        for tx in texts:
            for grp in re.findall(r'\[(@[^\]]+)\]', tx):
                for k in [x.strip()[1:] for x in grp.split(';')]:
                    if k not in REFS: raise KeyError(k)
                    if k not in order: order.append(k)
    return order


def cite_str(keys, order):
    nums = sorted(order.index(k) + 1 for k in keys); out = []; s = 0
    while s < len(nums):
        e = s
        while e + 1 < len(nums) and nums[e + 1] == nums[e] + 1: e += 1
        out.append(f'{nums[s]}–{nums[e]}' if e - s >= 2 else ', '.join(map(str, nums[s:e + 1])))
        s = e + 1
    return '[' + ', '.join(out) + ']'


def tokens(text, order):
    """Split text into (kind, string): plain, i (italic), b (bold), cite (numbered citation in square brackets)."""
    text = re.sub(r'\s*\[@', ' [@', text)          # one space before every citation
    pat = re.compile(r'\[(@[^\]]+)\]|\*\*(.+?)\*\*|\*(.+?)\*')
    pos = 0; out = []
    for m in pat.finditer(text):
        if m.start() > pos: out.append(('plain', text[pos:m.start()]))
        if m.group(1):
            out.append(('plain', cite_str([x.strip()[1:] for x in m.group(1).split(';')], order)))
        elif m.group(2): out.append(('b', m.group(2)))
        else: out.append(('i', m.group(3)))
        pos = m.end()
    if pos < len(text): out.append(('plain', text[pos:]))
    return out


def caption(leg):
    """Springer captions: no punctuation at the end."""
    return leg.rstrip().rstrip('.')


# ----------------------------------------------------------------------------------------- DOCX (submission file)
def d_inline(par, text, order, size=None, bold=False):
    for k, t in tokens(text, order):
        r = par.add_run(t); r.bold = bold or k == 'b'; r.italic = k == 'i'
        if size: r.font.size = Pt(size)


def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement('w:shd')
    s.set(qn('w:val'), 'clear'); s.set(qn('w:color'), 'auto'); s.set(qn('w:fill'), hexcol); tcPr.append(s)


def line_numbers_and_page_numbers(doc):
    sectPr = doc.sections[0]._sectPr
    ln = OxmlElement('w:lnNumType'); ln.set(qn('w:countBy'), '1'); ln.set(qn('w:restart'), 'continuous'); ln.set(qn('w:distance'), '284')
    pg = sectPr.find(qn('w:pgSz')); pg.addnext(ln) if pg is not None else sectPr.append(ln)
    p = doc.sections[0].footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for tag, txt in (('begin', None), (None, 'PAGE'), ('end', None)):
        if tag:
            f = OxmlElement('w:fldChar'); f.set(qn('w:fldCharType'), tag); r._r.append(f)
        else:
            it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = txt; r._r.append(it)


def no_numbering(par):
    pPr = par._p.get_or_add_pPr(); s = OxmlElement('w:suppressLineNumbers'); pPr.append(s)


def render_docx(meta, blocks, order, out):
    doc = Document()
    sec = doc.sections[0]; sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'): setattr(sec, m, Cm(2.5))
    st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    st.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE; st.paragraph_format.space_after = Pt(0)
    for s_, sz in (('Heading 1', 13), ('Heading 2', 12), ('Heading 3', 12)):
        hs = doc.styles[s_]; hs.font.name = 'Times New Roman'; hs.font.color.rgb = RGBColor(0, 0, 0); hs.font.size = Pt(sz)
        hs.font.bold = True; hs.font.italic = s_ == 'Heading 3'; hs.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
        hs.paragraph_format.space_before = Pt(12); hs.paragraph_format.space_after = Pt(0)
    line_numbers_and_page_numbers(doc)

    # title page
    p = doc.add_paragraph(); r = p.add_run(meta['TITLE']); r.bold = True; r.font.size = Pt(16)
    p = doc.add_paragraph(); p.add_run(meta['AUTHOR']); r = p.add_run('*'); r.font.superscript = True
    doc.add_paragraph(meta['AFFIL'])
    p = doc.add_paragraph(); p.add_run('*Corresponding author: ').italic = True; p.add_run(f'{meta["AUTHOR"]}, e-mail: {meta["EMAIL"]}')
    p = doc.add_paragraph(); p.add_run('Article type: ').bold = True; p.add_run('Research Article')
    if 'ACK' in meta:
        doc.add_heading('Acknowledgments', level=1); doc.add_paragraph(meta['ACK'])
    doc.add_page_break()

    in_abs = False
    for b in blocks:
        if b[0] == 'h2':
            if in_abs and b[1] != 'Abstract':         # leaving the abstract: keywords, new page
                p = doc.add_paragraph(); p.add_run('Keywords ').bold = True; p.add_run(meta['KEYWORDS'].replace(';', ' ·'))
                doc.add_page_break()
            in_abs = b[1] == 'Abstract'
            doc.add_heading(b[1], level=1)
        elif b[0] == 'h3': doc.add_heading(b[1], level=2)
        elif b[0] == 'p':
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; d_inline(p, b[1], order)
        elif b[0] == 'fig':
            _, n, f, leg = b
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing = 1.0
            p.add_run().add_picture(str(f), width=Cm(16.0)); no_numbering(p)
            p = doc.add_paragraph(); p.paragraph_format.line_spacing = 1.5
            r = p.add_run(f'Fig. {n} '); r.bold = True; r.font.size = Pt(10); d_inline(p, caption(leg), order, 10)
        elif b[0] == 'table':
            _, lab, cap, rows, note = b
            p = doc.add_paragraph(); p.paragraph_format.line_spacing = 1.5; p.paragraph_format.keep_with_next = True
            r = p.add_run(lab + ' '); r.bold = True; r.font.size = Pt(10); d_inline(p, caption(cap), order, 10)
            t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Table Grid'; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, row in enumerate(rows):
                for j, c in enumerate(row):
                    cell = t.cell(i, j); cell.text = ''; pp = cell.paragraphs[0]; pp.paragraph_format.line_spacing = 1.0
                    d_inline(pp, c, order, 8, bold=i == 0); no_numbering(pp)
                    if i == 0: shade(cell, 'EEF2F7')
            first = Cm(4.2 if len(rows[0]) > 5 else 3.4); rest = (Cm(16.0) - first) / (len(rows[0]) - 1)
            ws = [first if j == 0 else rest for j in range(len(rows[0]))]
            if len(rows[0]) == 6 and rows[0][1] == 'Model': ws = [Cm(x) for x in (2.0, 3.9, 1.5, 2.8, 2.9, 2.9)]
            t.autofit = False
            for j, col in enumerate(t.columns):
                for cell in col.cells: cell.width = int(ws[j])
            for j, gc in enumerate(t._tbl.tblGrid.findall(qn('w:gridCol'))): gc.set(qn('w:w'), str(int(ws[j] / 635)))
            p = doc.add_paragraph()
            if note: d_inline(p, note, order, 9)
    doc.add_heading('References', level=1)
    for i, k in enumerate(order, 1):
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
        p.add_run(f'{i}.\t'); d_inline(p, REFS[k], order)
    doc.save(out)


def docx_to_pdf(docx, pdf):
    tmp = D / '_lo'; tmp.mkdir(exist_ok=True)
    subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', '--outdir', str(tmp), str(docx)], check=True, capture_output=True)
    shutil.move(tmp / (docx.stem + '.pdf'), pdf); shutil.rmtree(tmp)


# ----------------------------------------------------------------------------------------- Online Resource (HTML -> PDF)
CSS = """
@page { size: A4; margin: 18mm; }
body { font-family: 'Times New Roman', Georgia, serif; font-size: 10.5pt; line-height: 1.4; color: #111; background: #fff; }
h1 { font-size: 15pt; margin: 0 0 6px; } h2 { font-size: 12pt; margin: 18px 0 6px; page-break-after: avoid; }
p { margin: 0 0 8px; text-align: justify; } .hdr { font-size: 10pt; margin-bottom: 14px; }
table { border-collapse: collapse; width: 100%; font-size: 8.5pt; margin: 4px 0; }
tr { page-break-inside: avoid; } thead { display: table-header-group; }
th, td { border-top: 1px solid #999; border-bottom: 1px solid #999; padding: 2.5px 5px; text-align: left; vertical-align: top; }
th { background: #eef2f7; } .tcap { font-size: 9.5pt; margin: 14px 0 3px; page-break-after: avoid; } .tnote { font-size: 8.5pt; margin: 2px 0 12px; }
"""


def h_inline(text, order):
    s = ''
    for k, t in tokens(text, order):
        t = html.escape(t); s += {'plain': t, 'i': f'<i>{t}</i>', 'b': f'<b>{t}</b>'}[k]
    return s


def online_resource(meta, blocks, order, out):
    o = [f'<!doctype html><html><head><meta charset="utf-8"><title>Online Resource 1</title><style>{CSS}</style></head><body>',
         f'<h1>Online Resource 1</h1><div class="hdr"><b>{html.escape(meta["TITLE"])}</b><br><i>{JOURNAL}</i><br>{meta["AUTHOR"]}, '
         f'{html.escape(meta["AFFIL"])}<br>Corresponding author: {meta["AUTHOR"]} ({meta["EMAIL"]})</div>']
    for b in blocks:
        if b[0] == 'h2': o.append(f'<h2>{html.escape(b[1])}</h2>')
        elif b[0] == 'p': o.append(f'<p>{h_inline(b[1], order)}</p>')
        elif b[0] == 'table':
            _, lab, cap, rows, note = b
            sty = ' style="page-break-inside: avoid"' if len(rows) <= 16 else ''
            o.append(f'<div{sty}><div class="tcap"><b>{lab}</b> {h_inline(caption(cap), order)}</div><table><thead><tr>'
                     + ''.join(f'<th>{h_inline(c, order)}</th>' for c in rows[0]) + '</tr></thead>')
            o += ['<tr>' + ''.join(f'<td>{h_inline(c, order)}</td>' for c in r) + '</tr>' for r in rows[1:]]
            o.append('</table>' + f'<div class="tnote">{h_inline(note, order) if note else ""}</div></div>')
    o.append('</body></html>')
    tmp = out.with_suffix('.html'); tmp.write_text('\n'.join(o))
    subprocess.run(['google-chrome', '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={out}', tmp.as_uri()],
                   check=True, capture_output=True)
    tmp.unlink()


# ----------------------------------------------------------------------------------------- main
def main():
    FIG.mkdir(exist_ok=True)
    for i, n in enumerate(['P2_Fig1_architecture', 'P2_audit', 'P2_Fig2_roc', 'P2_Fig3_forest', 'P2_Fig4_calibration_dca', 'P2_Fig5_km',
                           'P2_Fig6_matched_occlusion'], 1):
        shutil.copy(WORK / 'ms' / f'{n}.png', FIG / f'Fig{i}.png')
    meta, blocks = parse_manuscript()
    order = number_citations(blocks)
    render_docx(meta, blocks, order, D / 'Manuscript.docx')
    docx_to_pdf(D / 'Manuscript.docx', D / 'Manuscript.pdf')
    import supp_method as supp
    online_resource(meta, supp.blocks(order), order, D / 'Online_Resource_1.pdf')
    for old in ('Supplementary_Information.pdf', 'Supplementary_Information.docx'):
        (D / old).unlink(missing_ok=True)
    print('built', len(order), 'references')


if __name__ == '__main__':
    main()
