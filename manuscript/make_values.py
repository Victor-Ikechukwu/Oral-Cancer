"""Every number and table in the paper, taken from results files. Usage: make_values.py <dir>. Writes values.json, tables.json, trace.csv"""
import json, sys, os, csv, pickle, numpy as np, pandas as pd
root = sys.argv[1]; V, SRC = {}, {}; T = {}
def J(n): p = f'{root}/results/{n}.json'; return json.load(open(p)) if os.path.exists(p) else None
mi = lambda s: s.replace('-', '\u2212'); f3 = lambda v: mi(f'{v:.3f}'); f2 = lambda v: mi(f'{v:.2f}'); sg = lambda v: mi(f'{v:+.3f}')
ci = lambda c, f=f3: f'{f(c[0])} to {f(c[1])}'; pv = lambda p: '< 0.001' if p < .001 else f'= {p:.3f}'; pt = lambda p: '< 0.001' if p < .001 else f'{p:.3f}'
def put(k, v, src): V[k] = v; SRC[k] = src
NM = {'meta': 'Metadata, network', 'meta_lr': 'Metadata, logistic regression', 'meta_gb': 'Metadata, gradient boosting', 'image': 'Image only', 'concat': 'Concatenation fusion', 'gated': 'Gated fusion (primary)', 'cross': 'Attention fusion', 'late': 'Late fusion'}; OR = ['meta', 'meta_lr', 'meta_gb', 'image', 'gated', 'concat', 'cross', 'late']; FU = ['gated', 'concat', 'cross', 'late']
EN = dict(convnext='ConvNeXt-Tiny', swinv2='Swin V2-Tiny', effnetv2='EfficientNetV2-S', resnet50='ResNet-50', densenet121='DenseNet-121', biomedclip='BiomedCLIP')
TAGS = ['A', 'B', 'B_tier2', 'A_noconflict', 'A_clinagree', 'A_exif']; MJ = {t: J('metrics_' + t) for t in TAGS}
for t, j in MJ.items():
    if not j: continue
    s = f'metrics_{t}.json'; put(f'{t}.n', j['n'], s); put(f'{t}.pos', j['positives'], s); put(f'{t}.neg', j['n'] - j['positives'], s); put(f'{t}.single', NM[j['best_single']], s)
    for m in j['models']:
        k = f"{t}.{m['model']}"
        for a in ('auroc', 'auprc', 'brier', 'brier_raw', 'ece', 'ece_raw', 'auroc_repeat_mean', 'auroc_repeat_sd', 'within'):
            if a in m: put(f'{k}.{a}', f3(m[a]), s)
        for a in ('auroc_ci', 'auprc_ci', 'brier_ci', 'within_ci'):
            if a in m: put(f'{k}.{a}', ci(m[a]), s)
        for a in ('sens', 'spec'): put(f'{k}.{a}', f"{100 * m[a]:.0f}%", s); put(f'{k}.{a}_ci', f"{100 * m[a + '_ci'][0]:.0f}% to {100 * m[a + '_ci'][1]:.0f}%", s)
        put(f'{k}.slope', f2(m['cal_slope']), s)
    for c in j['comparisons']:
        k = f"{t}.{c['a']}-{c['b']}"; put(k + '.d', sg(c['delta']), s); put(k + '.da', f3(abs(c['delta'])), s); put(k + '.ci', ci(c['ci'], sg), s); put(k + '.p', pv(c['p_boot']), s); put(k + '.pd', pv(c['p_delong']), s)
        if 'p_holm' in c: put(k + '.ph', pv(c['p_holm']), s)
        if 'within_delta' in c: put(k + '.wd', sg(c['within_delta']), s); put(k + '.wci', ci(c['within_ci'], sg), s); put(k + '.wp', pv(c['within_p']), s)
    for k in FU:                                                # fusion versus the best single modality, whatever it is
        for q in ('d', 'da', 'ci', 'p', 'pd', 'ph', 'wd', 'wci', 'wp'):
            a = f"{t}.{k}-{j['best_single']}.{q}"
            if a in V: put(f'{t}.{k}.vs.{q}', V[a], s)
    for z in ('camp', 'camera'):
        if 'shortcut_' + z in j: put(f'{t}.{z}', f3(j['shortcut_' + z]['auroc']), s); put(f'{t}.{z}_ci', ci(j['shortcut_' + z]['ci']), s)
def results(t, within):
    j = MJ[t]; r = []
    for k in OR:
        m = next(x for x in j['models'] if x['model'] == k); b = lambda v, c: f'{f3(v)} ({f3(c[0])}–{f3(c[1])})'
        r.append([NM[k], b(m['auroc'], m['auroc_ci'])] + ([b(m['within'], m['within_ci'])] if within else []) + [b(m['auprc'], m['auprc_ci']) if not within else f3(m['auprc']), f"{100 * m['sens']:.0f}", f"{100 * m['spec']:.0f}", f3(m['brier']), f2(m['cal_slope'])])
    h = ['Model', 'AUROC (95% CI)'] + (['Within-site AUROC (95% CI)'] if within else []) + ['AUPRC' if within else 'AUPRC (95% CI)', 'Sens. (%)', 'Spec. (%)', 'Brier score', 'Calib. slope']
    return dict(head=h, rows=r, size=8.5, w=[3.4, 3.4, 3.4, 1.6, 1.2, 1.2, 1.2, 1.2] if within else [4, 3.7, 3.7, 1.3, 1.3, 1.3, 1.3])
def comps(t):
    r = []
    for c in MJ[t]['comparisons']:
        r.append([NM[c['a']].replace(' (primary)', ''), NM[c['b']], f"{sg(c['delta'])} ({ci(c['ci'], sg)})", pt(c['p_boot']), pt(c['p_holm']) if 'p_holm' in c else '–', pt(c['p_delong'])] + ([f"{sg(c['within_delta'])} ({ci(c['within_ci'], sg)})", pt(c['within_p'])] if 'within_delta' in c else []))
    w = 'within_delta' in MJ[t]['comparisons'][0]; return dict(head=['Model', 'Compared with', 'Difference (95% CI)', 'P', 'Holm P', 'DeLong P'] + (['Within-site difference (95% CI)', 'P'] if w else []), rows=r, size=7.5 if w else 8, w=[2.3, 2.2, 3.4, 1.0, 1.3, 1.5, 3.4, 1.0] if w else [3.2, 3.4, 4.4, 1.5, 1.5, 1.6])
def encs(t):
    e, ch = MJ[t]['encoders'], MJ[t]['encoder_chosen']; tot = sum(ch.values()); return dict(head=['Encoder', 'Image only', 'Gated', 'Concatenation', 'Attention', 'Late', 'Times chosen'], rows=[[EN[k]] + [f3(e[m][k]) for m in ('image', 'gated', 'concat', 'cross', 'late')] + [f'{ch.get(k, 0)} of {tot}'] for k in EN], w=[3.4, 2, 2, 2.4, 2, 2, 2.2])
def calib(t): return dict(head=['Model', 'Brier, raw', 'Brier, recalibrated', 'ECE, raw', 'ECE, recalibrated', 'Slope', 'AUROC per repeat, mean ± s.d.'], rows=[[NM[m['model']], f3(m['brier_raw']), f3(m['brier']), f3(m['ece_raw']), f3(m['ece']), f2(m['cal_slope']), f"{f3(m['auroc_repeat_mean'])} ± {f3(m['auroc_repeat_sd'])}"] for k in OR for m in MJ[t]['models'] if m['model'] == k], size=8.5, w=[3.8, 1.7, 2.1, 1.6, 2.1, 1.4, 3.3])
for t in ('A', 'B', 'B_tier2'):
    if MJ[t]: T['res_' + t] = results(t, t == 'A'); T['cmp_' + t] = comps(t); T['enc_' + t] = encs(t); T['cal_' + t] = calib(t)
S = J('image_level_and_shortcuts'); s = 'image_level_and_shortcuts.json'
for k, v in S.items():
    if 'auroc' in v: put(f'I.{k}', f3(v['auroc']), s)
    if 'delta' in v: put(f'I.{k}', sg(v['delta']), s)
    if 'ci' in v: put(f'I.{k}.ci', ci(v['ci'], sg if 'delta' in v else f3), s)
    if 'p' in v: put(f'I.{k}.p', pv(v['p']), s)
    if 'n' in v: put(f'I.{k}.n', v['n'], s); put(f'I.{k}.pos', v['pos'], s)
IL = dict(opmd_image_split=('OPMD, all sites', 'Image, random split'), opmd_patient_split=('OPMD, all sites', 'Image, patient split'), opmd_site_only=('OPMD, all sites', 'Anatomical site only'), abnormal_image_split=('OPMD or variation, all sites', 'Image, random split'), abnormal_patient_split=('OPMD or variation, all sites', 'Image, patient split'), buccal_meta=('OPMD, buccal only', 'Metadata, patient split'), buccal_image=('OPMD, buccal only', 'Image, patient split'), buccal_fusion=('OPMD, buccal only', 'Image and metadata, patient split'))
T['image'] = dict(head=['Task', 'Input and split', 'Images', 'Positive', 'AUROC (95% CI)', 'AUPRC'], rows=[[a, b, f"{S[k]['n']}", S[k]['pos'], f"{f3(S[k]['auroc'])} ({ci(S[k]['ci'])})", f3(S[k]['auprc'])] for k, (a, b) in IL.items() if k in S], w=[3.8, 4, 1.5, 1.6, 3.7, 1.5], size=8.5)
SB = J('shortcuts_B')
for k, v in SB.items(): put(f'SB.{k}', f3(v['auroc']), 'shortcuts_B.json'); put(f'SB.{k}.ci', ci(v['ci']), 'shortcuts_B.json')
F = J('studyA_cohort_flow'); s = 'studyA_cohort_flow.json'
for k in ('images_released', 'excluded_no_patient_id', 'excluded_unlinked_images', 'duplicate_files_removed', 'near_duplicates_removed', 'images_final', 'patients_final', 'patients_opmd'): put('flow.' + k, f'{F[k]:,}' if F[k] > 9999 else F[k], s)
for i, k in enumerate(('normal', 'variation', 'opmd')): put('flow.' + k, F['image_classes'][str(i)], s)
T['flow'] = dict(head=['Step', 'Images removed', 'Images left'], left=False, w=[10, 3, 3], rows=(lambda n: [['Unannotated photographs released', '–', n], ['Oral cancer photographs with no patient identifier or metadata', 20, n - 20], ['Five patients who could not be linked to a single metadata row', F['excluded_unlinked_images'], n - 20 - F['excluded_unlinked_images']], ['Second copies of files placed in two class folders', F['duplicate_files_removed'], n - 20 - F['excluded_unlinked_images'] - F['duplicate_files_removed']], ['Near-duplicate photograph', F['near_duplicates_removed'], F['images_final']]])(F['images_released']))
assert F['images_released'] - 20 - F['excluded_unlinked_images'] - F['duplicate_files_removed'] - F['near_duplicates_removed'] == F['images_final'], 'flow does not add up'
P = pd.read_csv(f'{root}/data/processed/smartom/patients.csv', keep_default_na=False); s = 'data/processed/smartom/patients.csv'
for c, n in (('R', 'ranipet'), ('W', 'camps')): q = P[P.camp == c]; put(f'site.{n}.n', len(q), s); put(f'site.{n}.pos', int(q.opmd.sum()), s); put(f'site.{n}.pct', f'{100 * q.opmd.mean():.0f}%', s)
put('A.imgs_per_patient', f'{P.n_images.astype(int).mean():.1f}', s); put('A.clinagree_all', int((MJ['A_clinagree'] or {}).get('n', 316)), s)
X = J('extras'); s = 'extras.json'; LB = dict(age='Age (years)', male='Male', smoking='Smoking', smoking_years='Years of smoking', chewing='Chewing tobacco', chewing_years='Years of chewing', arecanut='Areca nut', arecanut_years='Years of areca nut', alcohol='Alcohol', alcohol_years='Years of alcohol', any_habit='Any habit', diabetes='Diabetes', hypertension='Hypertension', age_group='Age group (0, 1, 2)', tobacco='Tobacco use', sun='Sun exposure', habits_missing='Tobacco or alcohol not informed', skin_white='Skin colour: white', skin_black='Skin colour: black', skin_brown='Skin colour: brown', skin_missing='Skin colour not informed', site_buccal_mucosa='Site: buccal mucosa', site_floor_of_mouth='Site: floor of mouth', site_gingiva='Site: gingiva', site_lip='Site: lip', site_palate='Site: palate', site_tongue='Site: tongue', size_cm='Size (cm)')
def cell(r, w): n, v = r['n' + w], r[w]; return f'{v}/{n} ({100 * v / n:.0f})' if r['kind'] == 'binary' else f'{v[0]:.1f} ± {v[1]:.1f}'
def odds(rows): return dict(head=['Variable', 'Positive', 'Negative', 'Odds ratio (95% CI)', 'P'], rows=[[LB[r['var']], cell(r, 'pos'), cell(r, 'neg'), f"{r['odds']:.2f} ({r['ci'][0]:.2f}–{r['ci'][1]:.2f})" if r['kind'] == 'binary' else '–', pt(r['p'])] for r in rows], w=[5, 3.2, 3.2, 3.6, 1.6], size=8.5)
T['or_A'], T['or_B'] = odds(X['A']), odds(X['B'])
for t in 'AB':
    for r in X[t]:
        for w in ('pos', 'neg'): put(f'or.{t}.{r["var"]}.{w}', cell(r, w), s); put(f'or.{t}.{r["var"]}.{w}pct', f"{100 * r[w] / r['n' + w]:.0f}%" if r['kind'] == 'binary' else f'{r[w][0]:.1f}', s)
        if r['kind'] == 'binary': put(f'or.{t}.{r["var"]}', f"{r['odds']:.1f}", s); put(f'or.{t}.{r["var"]}.ci', f"{r['ci'][0]:.1f} to {r['ci'][1]:.1f}", s)
for z, w in (('Left buccal mucosa', 'lb'), ('Right buccal mucosa', 'rb')): put(f'att.{w}.opmd', f3(X['attention'][z]['opmd']), s); put(f'att.{w}.other', f3(X['attention'][z]['other']), s)
bu = {g: sum(X['attention'][z][g] for z in ('Left buccal mucosa', 'Right buccal mucosa')) for g in ('opmd', 'other')}; put('att.buccal.opmd', f"{100 * bu['opmd']:.0f}%", s); put('att.buccal.other', f"{100 * bu['other']:.0f}%", s); put('gate.opmd', f2(X['gate_image_weight']['opmd']), s); put('gate.other', f2(X['gate_image_weight']['other']), s)
LS = pd.read_csv(f'{root}/data/processed/ndb/lesions.csv', keep_default_na=False); IA = pd.read_csv(f'{root}/data/processed/ndb/images.csv', keep_default_na=False); xa, xb = {r['var']: r for r in X['A']}, {r['var']: r for r in X['B']}
row = lambda n, a, b: [n] + ([cell(xa[a], 'pos'), cell(xa[a], 'neg')] if a else ['–', '–']) + ([cell(xb[b], 'pos'), cell(xb[b], 'neg')] if b else ['–', '–'])
T['cohort'] = dict(head=['Characteristic', 'OPMD (n = 64)', 'No OPMD (n = 261)', 'OSCC (n = 29)', 'Leukoplakia (n = 48)'], w=[4.4, 2.9, 2.9, 2.9, 2.9], rows=[row(*q) for q in (('Age, years, mean ± s.d.', 'age', None), ('Male', 'male', 'male'), ('Smoking', 'smoking', None), ('Chewing tobacco', 'chewing', None), ('Tobacco use, any', None, 'tobacco'), ('Areca nut', 'arecanut', None), ('Alcohol', 'alcohol', 'alcohol'), ('Any habit', 'any_habit', None), ('Sun exposure', None, 'sun'), ('Tobacco or alcohol not informed', None, 'habits_missing'), ('Diabetes', 'diabetes', None), ('Hypertension', 'hypertension', None))])
T['cohort']['rows'].insert(0, ['Recruited at camps'] + [f'{k}/{n} ({100 * k / n:.0f})' for k, n in ((int(((P.camp == 'W') & (P.opmd == v)).sum()), int((P.opmd == v).sum())) for v in (1, 0))] + ['–', '–']); assert xa['age']['npos'] == 64 and xb['male']['npos'] == 29
SN = [r for r in [('All patients (main analysis)', 'A'), ('No patient with conflicting image labels', 'A_noconflict'), ('Image label agrees with clinical sheet', 'A_clinagree'), ('Camera data present in every photograph', 'A_exif')] if MJ[r[1]]]
def srow(n, t): j = MJ[t]; g = next(m for m in j['models'] if m['model'] == 'gated'); b = next(m for m in j['models'] if m['model'] == j['best_single']); c = next(c for c in j['comparisons'] if c['a'] == 'gated' and c['b'] == j['best_single']); return [n, f"{j['n']} ({j['positives']})", f"{f3(b['auroc'])}", f"{f3(g['auroc'])}", f"{sg(c['delta'])} ({ci(c['ci'], sg)})", pt(c['p_boot']), f"{sg(c['within_delta'])} ({ci(c['within_ci'], sg)})", pt(c['within_p'])]
T['sens'] = dict(head=['Cohort', 'Patients (OPMD)', 'Best single AUROC', 'Gated AUROC', 'Difference (95% CI)', 'P', 'Within-site difference (95% CI)', 'P'], rows=[srow(*r) for r in SN], size=7.5, w=[2.9, 1.5, 1.5, 1.5, 3.3, 1.0, 3.3, 1.0])
C = J('metrics_C'); s = 'metrics_C.json'
if C:
    for c in C:
        for k, v in C[c].items():
            q = f"C.{c}.{k.replace('|', '.')}"
            if 'delta' in v: put(q + '.d', sg(v['delta']), s); put(q + '.ci', ci(v['ci'], sg), s); put(q + '.p', pv(v['p']), s)
            else: put(q, f3(v['auroc']), s); put(q + '.ci', ci(v['ci']), s)
    g = lambda c, k: f"{f3(C[c][k]['auroc'])} ({ci(C[c][k]['ci'])})"
    T['joint'] = dict(head=['Training', 'Available at test time', 'SMART-OM AUROC (95% CI)', 'NDB-UFES AUROC (95% CI)'], w=[5, 3.6, 4, 4], rows=[[a, b, g('A', f'{x}|{y}'), g('B', f'{x}|{y}')] for x, a in (('separate', 'Separate'), ('joint', 'Shared'), ('separate_dropout', 'Separate, modality dropout'), ('joint_dropout', 'Shared, modality dropout')) for y, b in (('full', 'Both'), ('no_metadata', 'Images only'), ('no_images', 'Metadata only'))])
R3 = J('metrics_B_3class'); s = 'metrics_B_3class.json'
if R3:
    put('R3.single', NM[R3['best_single']], s)
    for k, m in R3['models'].items():
        for a, v in m.items():
            if a != 'confusion': put(f'R3.{k}.{a}', f3(v['v']), s); put(f'R3.{k}.{a}.ci', ci(v['ci']), s)
    for c in R3['comparisons']: put(f"R3.{c['a']}.d", sg(c['delta']), s); put(f"R3.{c['a']}.dci", ci(c['ci'], sg), s); put(f"R3.{c['a']}.p", pv(c['p']), s); put(f"R3.{c['a']}.ph", pv(c['p_holm']), s)
    T['risk'] = dict(head=['Model', 'Macro AUROC (95% CI)', 'No dysplasia', 'Dysplasia', 'OSCC', 'Balanced accuracy', 'Weighted kappa'], size=8.5, w=[4, 3.8, 1.8, 1.7, 1.5, 1.8, 1.7], rows=[[NM[k], f"{f3(R3['models'][k]['macro_auroc']['v'])} ({ci(R3['models'][k]['macro_auroc']['ci'])})"] + [f3(R3['models'][k][a]['v']) for a in ('auroc_nodysplasia', 'auroc_dysplasia', 'auroc_oscc', 'balanced_accuracy', 'qwk')] for k in OR])
for t, w in (('A', 'Study A'), ('B', 'Study B')):
    p = f'{root}/results/cv/{t}.pkl'
    if os.path.exists(p):
        r = pickle.load(open(p, 'rb')); ep = r['epoch']; b = r['best']; T['ep_' + t] = dict(head=['Model', '40 epochs', '80 epochs', '120 epochs', '160 epochs'], w=[5, 2.5, 2.5, 2.5, 2.5], rows=[[NM[k]] + [sum(int(ep[k][b[o]][o]) == c for o in range(len(b))) for c in (40, 80, 120, 160)] for k in ('image', 'meta', 'gated', 'concat', 'cross')])
sys.path.insert(0, f'{root}/manuscript'); from static_tables import T as ST; T.update(ST); put('title', 'Adding patient metadata to images gives little or no gain in oral lesion classification across two public cohorts', 'text')
json.dump(V, open(f'{root}/manuscript/values.json', 'w', encoding='utf8'), ensure_ascii=False, indent=0); json.dump(T, open(f'{root}/manuscript/tables.json', 'w', encoding='utf8'), ensure_ascii=False)
with open(f'{root}/manuscript/trace.csv', 'w', newline='', encoding='utf-8-sig') as f: w = csv.writer(f); w.writerow(['key', 'value in paper', 'results file']); [w.writerow([k, V[k], SRC[k]]) for k in V]
print(len(V), 'values', list(T))
