"""Version 2 (no line numbers). Build a Word file (Scientific Reports layout) from marked-up text. Usage: build_docx.py <dir> <src.txt> <out.docx> [refs from main src]
Markup: '# ' '## ' '### ' headings; EQ|tex; FIG|file|cm|key|caption; TABLE|key|label|title|note; PB; [@a;b] cites; {{value}}; $tex$; **b** *i* ^sup^; <<placeholder>>"""
import json, re, sys, html
from docx import Document; from docx.shared import Pt, Cm, RGBColor; from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_COLOR_INDEX, WD_BREAK; from docx.enum.table import WD_TABLE_ALIGNMENT; from docx.oxml.ns import qn; from docx.oxml import OxmlElement
from latex2mathml.converter import convert; from lxml import etree as E
root, src, out = sys.argv[1:4]; XSL = E.XSLT(E.parse(r'C:/Program Files (x86)/Microsoft Office/root/Office16/MML2OMML.XSL')); V = json.load(open(f'{root}/manuscript/v2/values.json', encoding='utf8')); TB = json.load(open(f'{root}/manuscript/v2/tables.json', encoding='utf8')); REF = json.load(open(f'{root}/manuscript/refs_v2.json', encoding='utf8'))
txt = open(src, encoding='utf8').read(); miss = [k for k in re.findall(r'\{\{([\w.\-]+)\}\}', txt) if k not in V]; assert not miss, miss; txt = re.sub(r'\{\{([\w.\-]+)\}\}', lambda m: str(V[m[1]]), txt)
sup = 'Supplementary' in out; pre = 'S' if sup else ''; lab = {}; nf = nt = 0
for L in txt.split('\n'):
    if L.startswith('FIG|'): nf += 1; lab['F:' + L.split('|')[3]] = f'{pre}{nf}'
    if L.startswith('TABLE|'): nt += 1; lab['T:' + L.split('|')[2]] = f'{pre}{nt}'
lf = f'{root}/manuscript/v2/labels_{"sup" if sup else "main"}.json'; json.dump(lab, open(lf, 'w')); json.dump([], open(f'{root}/manuscript/v2/order_{"sup" if sup else "main"}.json', 'w'))
try: other = json.load(open(f'{root}/manuscript/v2/labels_{"main" if sup else "sup"}.json'))
except FileNotFoundError: other = {}
txt = re.sub(r'\{([FT]:\w+)\}', lambda m: lab.get(m[1]) or other[m[1]], txt)
txt = re.sub(r'\bP (=|<) (?=[\d.])', '*P*\u00a0\\1\u00a0', txt); txt = re.sub(r'\bP values', '*P* values', txt); txt = re.sub(r'"([^"\n]*)"', '“\\1”', txt).replace("'", '’')
order = []
def cite(m):
    n = []
    for k in m[1].split(';'):
        assert k in REF, k
        if k not in order: order.append(k)
        n.append(order.index(k) + 1)
    n = sorted(n); r = []; i = 0
    while i < len(n):
        j = i
        while j + 1 < len(n) and n[j + 1] == n[j] + 1: j += 1
        r.append(f'{n[i]}–{n[j]}' if j - i > 1 else ','.join(map(str, n[i:j + 1]))); i = j + 1
    return '[' + ','.join(r) + ']'
def tcite(L):
    if L.startswith('TABLE|'):
        k = L.split('|')[1]; TB[k]['rows'] = [[re.sub(r'\[@([\w;]+)\]', cite, str(c)) for c in r] for r in TB[k]['rows']]
    return re.sub(r'\[@([\w;]+)\]', cite, L)
txt = '\n'.join(tcite(L) for L in txt.split('\n'))
D = Document(); s = D.sections[0]; s.page_width, s.page_height = Cm(21), Cm(29.7); s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.54); st = D.styles['Normal']; st.font.name = 'Times New Roman'; st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman'); st.font.size = Pt(11); st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.5
for i, z in ((1, 14), (2, 12), (3, 11)):
    h = D.styles[f'Heading {i}']; h.font.name = 'Arial'; h.element.rPr.rFonts.set(qn('w:asciiTheme'), 'Arial') if False else None
    rf = h.element.rPr.rFonts; [rf.attrib.pop(a, None) for a in list(rf.attrib) if 'Theme' in a]; rf.set(qn('w:ascii'), 'Arial'); rf.set(qn('w:hAnsi'), 'Arial'); h.font.size = Pt(z); h.font.bold = True; h.font.color.rgb = RGBColor(0, 0, 0); h.paragraph_format.space_before = Pt(12); h.paragraph_format.space_after = Pt(4); h.paragraph_format.keep_with_next = True
f = s.footer.paragraphs[0]; f.alignment = AL.CENTER
for t, x in (('begin', None), (None, 'PAGE'), ('end', None)):
    r = f.add_run()
    if t: e = OxmlElement('w:fldChar'); e.set(qn('w:fldCharType'), t)
    else: e = OxmlElement('w:instrText'); e.set(qn('xml:space'), 'preserve'); e.text = x
    r._r.append(e)
omml = lambda t: XSL(E.fromstring(convert(t))).getroot()
def runs(p, t, size=None, bold=False):
    for a in re.split(r'(\$[^$]+\$|\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|<<[^>]+>>)', t):
        if not a: continue
        if a[0] == '$' and len(a) > 2: p._p.append(omml(a[1:-1])); continue
        b = i = u = h = False
        if a.startswith('**'): a = a[2:-2]; b = True
        elif a.startswith('<<'): a = '[' + a[2:-2] + ']'; h = True
        elif a[0] == '*' and len(a) > 2: a = a[1:-1]; i = True
        elif a[0] == '^' and len(a) > 2: a = a[1:-1]; u = True
        r = p.add_run(a); r.bold = b or bold or None; r.italic = i or None; r.font.superscript = u or None
        if h: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        if size: r.font.size = Pt(size)
def para(t, size=None, al=None, ls=None, keep=False, after=None):
    p = D.add_paragraph(); runs(p, t, size)
    if al is not None: p.alignment = al
    if ls: p.paragraph_format.line_spacing = ls
    if after is not None: p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = keep; p.paragraph_format.keep_together = ls is not None; return p
def line(c, side, z=8):
    pr = c._tc.get_or_add_tcPr(); b = pr.find(qn('w:tcBorders'))
    if b is None: b = OxmlElement('w:tcBorders'); pr.append(b)
    e = OxmlElement(f'w:{side}'); [e.set(qn(f'w:{k}'), v) for k, v in (('val', 'single'), ('sz', str(z)), ('space', '0'), ('color', '000000'))]; b.append(e)
def table(k, key, title, note):
    R = TB[k]; W = R.get('w'); H, B = R['head'], R['rows']; para(f'**{"Supplementary " if sup else ""}Table {lab["T:" + key]}.** {title}', 10, ls=1, keep=True, after=3); t = D.add_table(1 + len(B), len(H)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False; W = W or [16 / len(H)] * len(H); z = R.get('size', 9)
    for i, row in enumerate([H] + B):
        tr = t.rows[i]._tr.get_or_add_trPr(); e = OxmlElement('w:cantSplit'); tr.append(e)
        if i == 0: e = OxmlElement('w:tblHeader'); tr.append(e)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Cm(W[j]); p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1; p.alignment = AL.LEFT if j == 0 or R.get('left') else AL.CENTER; runs(p, str(v).lstrip('#') or '\u00a0', z, i == 0 or str(row[0]).startswith('#')); p.paragraph_format.keep_with_next = i < len(B)
            if i == 0: line(c, 'top', 12); line(c, 'bottom', 6)
            if i == len(B): line(c, 'bottom', 12)
    para(note or '', 9, ls=1, after=10)
neq = 0
for L in txt.split('\n'):
    L = L.strip()
    if not L: continue
    if L.startswith('TITLE|'): p = para('**' + L[6:] + '**', 17, ls=1.1, after=10)
    elif m := re.match(r'(#+) (.*)', L): D.add_heading(m[2], len(m[1]))
    elif L == 'PB': D.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    elif L.startswith('EQ|'):
        neq += 1; p = D.add_paragraph(); p.paragraph_format.tab_stops.add_tab_stop(Cm(7.96), 1); p.paragraph_format.tab_stops.add_tab_stop(Cm(15.9), 2); p.add_run('\t'); [(p.add_run('      ') if q else None, p._p.append(omml(z.strip().rstrip(',')))) for q, z in enumerate(L[3:].split('\\quad'))]; p.add_run(f'\t({pre}{neq})')
    elif L.startswith('FIG|'):
        _, fn, cm, k, cap = L.split('|', 4); p = D.add_paragraph(); p.alignment = AL.CENTER; p.paragraph_format.keep_with_next = True; p.paragraph_format.line_spacing = 1; p.add_run().add_picture(f'{root}/figures/{fn}.png', width=Cm(float(cm))); q = D.inline_shapes[-1]._inline.docPr; q.set('descr', re.sub(r'[*$]', '', cap)[:250]); para(f'**{"Supplementary " if sup else ""}Figure {lab["F:" + k]}.** {cap}', 10, ls=1, after=12)
    elif L.startswith('TABLE|'): _, k, key, title, note = L.split('|', 4); table(k, key, title, note)
    elif L == 'REFERENCES':
        for i, k in enumerate(order): p = para(f'{i + 1}.\t{REF[k]}', 10, ls=1, after=3); p.paragraph_format.left_indent = Cm(.9); p.paragraph_format.first_line_indent = Cm(-.9); p.paragraph_format.tab_stops.add_tab_stop(Cm(.9))
    else: para(L)
json.dump(order, open(f'{root}/manuscript/v2/order_{"sup" if sup else "main"}.json', 'w')); D.core_properties.title = V.get('title', ''); D.core_properties.author = 'Sharaf Hani'; D.save(out)
main = txt.split('# Methods')[0].split('# Introduction')[-1]; main = '\n'.join(l for l in main.split('\n') if not l.startswith(('FIG|', 'TABLE|', 'EQ|'))); print(out.split('/')[-1], 'figures', nf, 'tables', nt, 'equations', neq, 'references', len(order), 'words Intro-Discussion', len(main.split()), 'all words', len(txt.split()))
