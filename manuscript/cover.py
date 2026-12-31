"""Cover letter draft. Usage: cover.py <dir>"""
import sys, json, re; from docx import Document; from docx.shared import Pt; from docx.enum.text import WD_COLOR_INDEX
root = sys.argv[1]; V = json.load(open(f'{root}/manuscript/values.json', encoding='utf8')); D = Document(); s = D.styles['Normal']; s.font.name = 'Times New Roman'; s.font.size = Pt(11)
T = f"""<<Date>>
The Editor, Scientific Reports
Dear Editor,
We submit the manuscript “{V['title']}” for consideration as an Article.
Multimodal models that combine images with patient information are widely promoted for oral cancer detection. We tested this at patient level in two public cohorts, against a tuned image-only model. With smartphone photographs, fusion raised the AUROC from {V['A.image.auroc']} to {V['A.gated.auroc']}, a gain whose confidence interval almost reached zero. With histopathology, fusion gave no gain ({V['B.gated.auroc']} against {V['B.image.auroc']}). We also show that recruitment site alone predicts the diagnosis with an AUROC of {V['A.camp']} in the photographic cohort, which matters to others who use this dataset.
The work is a secondary analysis of public, anonymised data. A large language model was used in coding, analysis and drafting, as described in Methods. <<Authors to confirm: the manuscript is not under consideration elsewhere, both authors have approved it, and there are no competing interests>>.
Suggested reviewers: <<to be added by the authors, if wanted>>
Yours sincerely,
<<Corresponding author, affiliation, e-mail>>"""
for l in T.split('\n'):
    p = D.add_paragraph()
    for a in re.split(r'(<<[^>]+>>)', l):
        r = p.add_run('[' + a[2:-2] + ']' if a.startswith('<<') else a)
        if a.startswith('<<'): r.font.highlight_color = WD_COLOR_INDEX.YELLOW
D.core_properties.author = 'Sharaf Hani'; D.save(f'{root}/Objective1_Cover_Letter_Draft.docx')
