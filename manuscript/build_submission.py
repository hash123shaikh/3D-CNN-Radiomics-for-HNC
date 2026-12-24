"""Build the double-blind submission package from the same source as build.py -> ../submission/JIIM/.
Blinded: author, affiliation, e-mail, acknowledgements, author contributions, repository address and our own commit hashes.
Stops with an error if an identity clue is left in a blinded file.   python build_submission.py"""
import re, shutil, subprocess, sys, zipfile
from docx import Document
from docx.shared import Pt, Cm
from docx.oxml.ns import qn
import build as B, supp_method as supp

OUT = B.D.parent / 'submission' / 'JIIM'; REPO = 'https://github.com/hash123shaikh/3D-CNN-Radiomics-for-HNC'
CLUES = r'shaikh|hasan|aligarh|hash123|3D-CNN-Radiomics-for-HNC|a1f0f56|4c7fb19|116ae47|7adc9da|77e571b|v1\.0-revision'


def blind(x):
    if isinstance(x, (list, tuple)): return type(x)(blind(y) for y in x)
    if not isinstance(x, str): return x
    x = x.replace(REPO, '[repository address withheld for review]')
    x = re.sub(r'; the main analyses are tagged .*?frozen predictions are provided\.', '; the repository also holds the protocol of the additional candidates, the selection frozen before HN1 was scored and the HN1 results. The weights of the additional networks were not stored, but the code, seeds and frozen predictions are provided.', x)
    x = re.sub(r'\s*\(protocol a1f0f56, selection 4c7fb19, HN1 results 116ae47\)', '', x)
    x = re.sub(r',? commit 7adc9da', '', x); x = re.sub(r' \(commit a1f0f56\)', '', x)
    x = re.sub(r'^(Initial submission|\d+) \((?:[0-9a-f]{7}|tagged v1\.0-revision)\)$', r'\1', x)
    return x.replace('Revision (commit)', 'Revision').replace(' Commits refer to the code repository.', '')


def simple(paras, out, title=None):
    d = Document(); s = d.sections[0]; s.page_height, s.page_width = Cm(29.7), Cm(21.0)
    st = d.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12); st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    for h, t in paras:
        p = d.add_paragraph()
        if h: p.add_run(h + (' ' if t else '')).bold = True
        p.add_run(t)
    d.core_properties.author = 'Hasan Shaikh'; d.core_properties.comments = ''; d.save(out)


def text_of(f):
    if f.suffix == '.docx':
        with zipfile.ZipFile(f) as z: return ' '.join(re.sub(r'<[^>]+>', '', z.read(n).decode('utf8', 'ignore')) for n in z.namelist() if n.endswith(('.xml', '.rels')))
    return ''.join(subprocess.run(c + [str(f)] + e, capture_output=True, text=True).stdout for c, e in ((['pdftotext'], ['-']), (['pdfinfo'], [])))


def main():
    (OUT / 'figures').mkdir(parents=True, exist_ok=True)
    meta, blocks = B.parse_manuscript(); order = B.number_citations(blocks)
    M = {k: meta[k] for k in ('TITLE', 'KEYWORDS')}
    i = next(i for i, b in enumerate(blocks) if b == ('h3', 'Author contributions')); contrib = blocks[i + 1][1]
    bl = [blind(b) for b in blocks[:i] + blocks[i + 2:]]
    B.render_docx(M, bl, order, OUT / 'Manuscript_blinded.docx', blind=True); B.docx_to_pdf(OUT / 'Manuscript_blinded.docx', OUT / 'Manuscript_blinded.pdf')
    B.online_resource(M, [blind(b) for b in supp.blocks(order)], order, OUT / 'Online_Resource_1_blinded.pdf', blind=True)
    for f in sorted(B.FIG.glob('Fig*.png')): shutil.copy(f, OUT / 'figures' / f.name)
    stmt = {b[1]: blocks[j + 1][1] for j, b in enumerate(blocks) if b[0] == 'h3' and blocks[j + 1][0] == 'p'}
    simple([(meta['TITLE'], ''), ('Author:', meta['AUTHOR']), ('Affiliation:', meta['AFFIL']), ('Corresponding author:', f"{meta['AUTHOR']}, {meta['EMAIL']}"),
            ('ORCID:', '[author to add, if available]'), ('Article type:', 'Research article'), ('Acknowledgements:', meta['ACK'])] +
           [(k + ':', stmt[k]) for k in ('Funding', 'Competing interests', 'Ethics approval', 'Data availability', 'Code availability')] +
           [('Author contributions:', contrib)], OUT / 'Title_Page.docx')
    simple([('', meta['AUTHOR'] + '\n' + meta['AFFIL'] + '\n' + meta['EMAIL']), ('', 'To the Editor-in-Chief,\n' + B.JOURNAL), ('', 'Dear Editor,'),
        ('', f'Please consider the enclosed manuscript, "{meta["TITLE"]}", for publication as a research article in the {B.JOURNAL}.'),
        ('', 'Deep learning models that predict outcome in head and neck cancer from the radiotherapy planning CT are often benchmarked against earlier image models but rarely against simple clinical baselines, and their benchmarks are rarely checked. Using two public cohorts, we audited a published single-slice network and found that its released external test images included nodal tumour that its training images did not. We then compared it with a three-dimensional whole-disease network, features from a CT foundation model, clinical variables and tumour volume on the same patients.'),
        ('', 'Because simple networks could be blamed for a null result, we also tested five further methods, including a three-dimensional ResNet-18, a fine-tuned foundation model and radiomics. Their settings, the selection rule and the comparison were fixed before they were trained, and the external cohort was scored once after the selection had been frozen. None of the selected models improved on clinical variables with tumour volume, and for overall survival the selected network performed worse. All candidates and all null results are reported.'),
        ('', 'We believe the study suits a journal concerned with the validation of imaging informatics tools: it shows how input definitions, baselines and model selection determine the apparent value of an image-based model. All data are public, and the code is released.'),
        ('', 'The manuscript is submitted in blinded form. The code repository is public and names the author; its address appears only on the title page. Earlier versions of the analysis are visible in that repository.'),
        ('', 'The manuscript has not been published and is not under consideration elsewhere. The author declares no competing interests and received no funding. A large language model helped to write code and draft text and ran the scripts of the additional analyses under a plan approved by the author, as stated in the Methods. The author checked all content and takes full responsibility for it.'),
        ('', 'Thank you for your consideration.'), ('', 'Sincerely,\n' + meta['AUTHOR'])], OUT / 'Cover_Letter.docx')
    bad = {f.name: sorted(set(m.lower() for m in re.findall(CLUES, text_of(f), re.I))) for f in OUT.glob('*_blinded.*')}
    print(bad); print('files:', *sorted(p.name for p in OUT.iterdir())); sys.exit('identity clue left' if any(bad.values()) else 0)


if __name__ == '__main__':
    main()
