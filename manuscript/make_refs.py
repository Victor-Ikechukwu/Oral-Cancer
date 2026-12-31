"""refs.json in Scientific Reports style, from verified Crossref / DataCite records."""
import json, html, re, urllib.request as u, unicodedata
R = json.load(open('crossref_raw.json', encoding='utf8')); out = {}
J = {'CA: A Cancer Journal for Clinicians': 'CA Cancer J. Clin.', 'Oral Diseases': 'Oral Dis.', 'Head & Neck': 'Head Neck', 'Cochrane Database of Systematic Reviews': 'Cochrane Database Syst. Rev.', 'Scientific Reports': 'Sci. Rep.', 'Data in Brief': 'Data Br.', 'Computerized Medical Imaging and Graphics': 'Comput. Med. Imaging Graph.', 'The Lancet Regional Health - Americas': 'Lancet Reg. Health Am.', 'Journal of Dentistry': 'J. Dent.', 'Biomedical Signal Processing and Control': 'Biomed. Signal Process. Control', 'Scientific Data': 'Sci. Data', 'Intelligent Medicine': 'Intell. Med.', 'Oral Oncology': 'Oral Oncol.', 'npj Digital Medicine': 'npj Digit. Med.', 'Nature Medicine': 'Nat. Med.', 'Nature Reviews Cancer': 'Nat. Rev. Cancer', 'Briefings in Bioinformatics': 'Brief. Bioinform.', 'IEEE Journal of Biomedical and Health Informatics': 'IEEE J. Biomed. Health Inform.', 'Neural Computing and Applications': 'Neural Comput. Appl.', 'IEEE Transactions on Pattern Analysis and Machine Intelligence': 'IEEE Trans. Pattern Anal. Mach. Intell.', 'BMC Medicine': 'BMC Med.', 'PLOS ONE': 'PLoS One', 'International Journal of Computer Vision': 'Int. J. Comput. Vis.', 'Communications of the ACM': 'Commun. ACM', 'Nature Machine Intelligence': 'Nat. Mach. Intell.', 'PLOS Medicine': 'PLoS Med.', 'eClinicalMedicine': 'EClinicalMedicine', 'Technology and Health Care': 'Technol. Health Care', 'Cancer Screening and Prevention': 'Cancer Screen. Prev.'}
ini = lambda g: ' '.join('-'.join(q[0] + '.' for q in w.split('-') if q) for w in re.sub(r'\.', ' ', g).split())
def auth(a):
    n = [f"{html.unescape(x['family'])}, {ini(x.get('given', ''))}".strip(', ') if 'family' in x else x.get('name', '') for x in a]; n = [x for x in n if x]
    return n[0] + ' *et al.*' if len(n) > 5 else (', '.join(n[:-1]) + ' & ' + n[-1] if len(n) > 1 else n[0])
FA = {'calib': 'Van Calster, B. *et al.*', 'smartom': 'Madan Kumar, P. D. *et al.*'}; YR = {'opmd': 2021, 'iocca': 2020, 'boehm': 2022}; PG = {'delong': '837–845', 'memosa': '923', 'biomedclip': 'AIoa2400640', 'cochrane': 'CD010173', 'convnext': '11966–11976'}; VO = {'riley': '368'}
def clean(t):
    t = re.sub(r'<[^>]+>', '', html.unescape(t)); t = re.sub(r'\s+', ' ', t).strip().rstrip('.'); w = t.split(' '); caps = sum(x[:1].isupper() for x in w) / len(w)
    if caps > .6: t = ' '.join(x if i == 0 or w[i - 1].endswith(':') and False or re.search(r'[A-Z].*[A-Z]|\d', x) else x.lower() for i, x in enumerate(w)); t = re.sub(r'\broc\b', 'ROC', t); t = re.sub(r'\b(swin|convnet)\b', lambda m: {'swin': 'Swin', 'convnet': 'ConvNet'}[m[1]], t)
    return t
for k, m in R.items():
    if 'err' in m: continue
    j = html.unescape((m.get('container-title') or [''])[0]); y = YR.get(k) or m.get('published-print', m['issued'])['date-parts'][0][0]; pg = PG.get(k) or m.get('article-number') or m.get('page') or ''; pg = pg.replace('-', '–') if re.fullmatch(r'\d+-\d+', pg) else pg; v = VO.get(k) or m.get('volume'); a = FA.get(k) or auth(m['author']); d = m['DOI']
    if m['type'] == 'proceedings-article': out[k] = f"{a} {clean(m['title'][0])}. in *{j}* {pg}; https://doi.org/{d} ({y})."
    else: out[k] = f"{a} {clean(m['title'][0])}. *{J.get(j, j)}* " + (f'**{v},** ' if v else '') + f"{pg}; https://doi.org/{d} ({y})."
for k, d in dict(mil='10.48550/arXiv.1802.04712', effv2='10.48550/arXiv.2104.00298', adamw='10.48550/arXiv.1711.05101', dsA='10.6084/m9.figshare.31341790.v1', dsB='10.17632/bbmmm4wgr8.5').items():
    try: a = json.load(u.urlopen('https://api.datacite.org/dois/' + d, timeout=40))['data']['attributes']
    except Exception as e: print(k, d, 'ERR', e); continue
    n = [dict(family=c.get('familyName') or c['name'].split(',')[0].split()[-1], given=c.get('givenName') or ' '.join(c['name'].split()[:-1])) for c in a['creators']]; print(k, [c['name'] for c in a['creators']], a['titles'][0]['title'], a['publisher'], a['publicationYear'])
    out[k] = f"{auth(n)} {clean(a['titles'][0]['title'])}. " + (f"Preprint at https://doi.org/{d} ({a['publicationYear']})." if 'arXiv' in d else f"*{'figshare' if 'figshare' in d else 'Mendeley Data'}* https://doi.org/{d} ({a['publicationYear']}).")
FIX = {'AI-Assisted': 'AI-assisted', 'Smartphone-Based': 'smartphone-based', 'Multi-Modal': 'multi-modal', 'An Attention-Based': 'An attention-based', 'Image–Text': 'image–text', 'Scale-Invariant': 'scale-invariant', 'Swin transformer': 'Swin Transformer', 'meta‐analysis': 'meta-analysis', 'intelligence‐based': 'intelligence-based', 'P D, D. M. K.': 'Madan Kumar, P. D.', 'learning  - ICML': 'Learning - ICML', 'Precision-Recall plot': 'precision-recall plot', 'S.-o. P.': 'S. P.'}
for k in out:
    for a, b in FIX.items(): out[k] = out[k].replace(a, b)
json.dump(out, open('refs.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); print(len(out)); [print(k, '::', v) for k, v in out.items()]
