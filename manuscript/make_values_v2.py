"""Version 2 values and tables: version 1 plus results/metrics_v2.json. Usage: make_values_v2.py <dir>. Writes v2/values.json, v2/tables.json, v2/trace.csv"""
import json, sys, csv, re
root = sys.argv[1]; m = f'{root}/manuscript'; V = json.load(open(f'{m}/values.json', encoding='utf8')); T = json.load(open(f'{m}/tables.json', encoding='utf8')); X = json.load(open(f'{root}/results/metrics_v2.json')); SRC = {r[0]: r[2] for r in csv.reader(open(f'{m}/trace.csv', encoding='utf-8-sig'))}; N0 = len(V)
mi = lambda s: s.replace('-', '\u2212'); f3 = lambda v: mi(f'{v:.3f}'); f2 = lambda v: mi(f'{v:.2f}'); sg = lambda v: mi(f'{v:+.3f}'); sg = lambda v, s=sg: '0.000' if abs(v) < 5e-4 else s(v); ci = lambda c, f=f3: f'{f(c[0])} to {f(c[1])}'; pv = lambda p: '< 0.001' if p < .001 else f'= {p:.3f}'; pt = lambda p: '< 0.001' if p < .001 else f'{p:.3f}'; pc = lambda v: f'{100 * v:.0f}%'
def put(k, v): assert k not in V, k; V[k] = v; SRC[k] = 'metrics_v2.json'
slug = lambda k: re.sub(r'[^\w.]+', '_', k.replace('|', '.')).lower(); da = lambda r: f"{f3(r['auroc'])} ({ci(r['aci'])})"; dd = lambda r: f"{sg(r['delta'])} ({ci(r['ci'], sg)})"
def putd(k, r):
    put(k + '.d', sg(r['delta'])); put(k + '.ci', ci(r['ci'], sg)); put(k + '.p', pv(r['p'])); put(k + '.da', f3(abs(r['delta'])))
    if 'holm' in r: put(k + '.ph', pv(r['holm']))
    if 'within_delta' in r: put(k + '.wd', sg(r['within_delta'])); put(k + '.wci', ci(r['within_ci'], sg)); put(k + '.wp', pv(r['within_p']))
for t in ('A', 'B', 'B_tier2'):
    for k, r in X[t].items():
        if k in ('reference', 'finetune'): continue
        q = f'X.{t}.{slug(k)}'; put(q + '.auroc', f3(r['auroc'])); put(q + '.aci', ci(r['aci']))
        if 'ref' in r: putd(q, r)
        else: putd(q + '.vi', r['vs_image']); putd(q + '.vg', r['vs_gated'])
    if 'finetune' in X[t]:
        F = X[t]['finetune']; put(f'F.{t}.repeats', {1: 'one', 2: 'two', 3: 'three'}[F['repeats']])
        for g in ('tuned', 'frozen', 'chosen'):
            for k, r in F[g].items(): put(f'F.{t}.{g}.{k}', f3(r['auroc'])); put(f'F.{t}.{g}.{k}.ci', ci(r['ci']))
        for g in ('fusion_vs_image', 'tuned_vs_frozen', 'frozen_fusion_vs_image', 'tuned_vs_chosen'):
            for k, r in F[g].items(): putd(f'F.{t}.{g}.{k}', r)
    for k in ('image', 'gated'): put(f'X.{t}.ref.{k}.bacc', pc(X[t]['reference'][k]['bacc_avg']))
[put(f'MB.{t}.{k.split("|")[0]}', f3(v)) for t in 'AB' for k, v in X['metablock_runs_' + t].items()]; putd('X.lesion.vi', X['lesion_only_vs_image'])
PN = dict(metablock='MetaBlock', metanet='MetaNet', daft='DAFT', pathomic='Pathomic Fusion'); NM = dict(meta_lr='Metadata, logistic regression', image='Image only (reference)', gated='Gated fusion (primary)', concat='Concatenation', cross='Attention fusion', late='Late fusion')
MJ = {t: json.load(open(f'{root}/results/metrics_{t}.json')) for t in 'AB'}
def own(t, k):
    if k == 'image': return '–'
    c = next((c for c in MJ[t]['comparisons'] if c['a'] == k and c['b'] == 'image'), None)
    if c is None: c = next(c for c in MJ[t]['comparisons'] if c['a'] == 'image' and c['b'] == k); return f"{sg(-c['delta'])} ({ci([-c['ci'][1], -c['ci'][0]], sg)})"
    return f"{sg(c['delta'])} ({ci(c['ci'], sg)})"
md = lambda t, k: next(q for q in MJ[t]['models'] if q['model'] == k); a0 = lambda t, k: f"{f3(md(t, k)['auroc'])} ({ci(md(t, k)['auroc_ci'])})"
rows = [['#Models in this study', '', '', '', '']] + [[NM[k], a0('A', k), own('A', k), a0('B', k), own('B', k)] for k in ('meta_lr', 'image', 'gated', 'concat', 'cross', 'late')] + [['#Published fusion methods, re-run on the same folds', '', '', '', '']]
cite = dict(metablock='', metanet='', daft=' [@daft]', pathomic=' [@pathomic]')
rows += [[PN[k] + cite[k]] + [z for t in 'AB' for z in (da(X[t]['published|' + k]), dd(X[t]['published|' + k]['vs_image']))] for k in PN]
T['main1'] = dict(head=['Model', 'Study A: AUROC (95% CI)', 'Study A: difference from image only', 'Study B: AUROC (95% CI)', 'Study B: difference from image only'], rows=rows, size=8, w=[3.6, 3, 3.3, 3, 3.3])
VN = {'rerun': 'Unchanged model, trained again', 'mean pooling': 'Mean pooling', 'max pooling': 'Maximum pooling', 'PCA 16': '16 principal components', 'PCA 32': '32 principal components', 'PCA 128': '128 principal components', 'no view indicator': 'No view indicator', 'tiles only': 'Tiles only', 'whole field only': 'Whole field only', 'average of six encoders': 'Average of six encoders', 'only demographics': 'Demographics only', 'without demographics': 'Without demographics', 'only habits': 'Habits only', 'without habits': 'Without habits', 'only comorbidity': 'Comorbidity only', 'without comorbidity': 'Without comorbidity', 'only lesion': 'Lesion site and size only', 'without lesion': 'Without lesion site and size'}
def abl(t):
    r = []
    for g, h in (('image', 'Image model'), ('gated', 'Gated fusion'), ('meta', 'Metadata network')):
        ks = [k for k in X[t] if k.startswith(g + '|') and k.split('|')[1] in VN]
        if ks: ref = X[t]['reference'][g]; r.append([f'#{h}', '', '', '']); r.append(['Reported model', da(ref), '–', '–']); r += [[VN[k.split('|')[1]], da(X[t][k]), dd(X[t][k]), pt(X[t][k]['p'])] for k in sorted(ks, key=lambda k: list(VN).index(k.split('|')[1]))]
    return dict(head=['Variant', 'AUROC (95% CI)', 'Difference from reported model (95% CI)', 'P'], rows=r, size=8.5, w=[5.4, 4.2, 5, 1.4])
for t in ('A', 'B', 'B_tier2'): T['abl_' + t] = abl(t)
def pub(t):
    A = t == 'A'; r = []
    for k in PN: q = X[t]['published|' + k]; r.append([PN[k], dd(q['vs_image']), pt(q['vs_image']['holm']), dd(q['vs_gated']), pt(q['vs_gated']['holm'])] + ([f"{sg(q['vs_image']['within_delta'])} ({ci(q['vs_image']['within_ci'], sg)})"] if A else []))
    return dict(head=['Method', 'Difference from image only (95% CI)', 'Holm P', 'Difference from gated fusion (95% CI)', 'Holm P'] + (['Within-site difference from image only (95% CI)'] if A else []), rows=r, size=8, w=[2.6, 3.7, 1.3, 3.7, 1.3, 3.7] if A else [3.4, 4.6, 1.6, 4.6, 1.6])
T['pub_A'], T['pub_B'] = pub('A'), pub('B')
if all('finetune' in X[t] for t in 'AB'):  # not run in version 2
    r = []
    for t, h in (('A', 'Study A'), ('B', 'Study B')):
        F = X[t]['finetune']; r.append([f'#{h}', '', '', ''])
        for k, n in (('image', 'Image only'), ('concat', 'Concatenation'), ('gated', 'Gated fusion'), ('metablock', 'MetaBlock')): r.append([n, da(F['frozen'][k]) if k in F['frozen'] else '–', da(F['tuned'][k]), dd(F['fusion_vs_image'][k]) if k != 'image' else '–'])
    T['fine'] = dict(head=['Model', 'Frozen ResNet-50, AUROC (95% CI)', 'Fine-tuned ResNet-50, AUROC (95% CI)', 'Fine-tuned: difference from image only (95% CI)'], rows=r, size=8.5, w=[3, 4.2, 4.2, 4.6])
E = {t: X['explain_' + t] for t in 'AB'}
for t, e in E.items():
    put(f'E.{t}.auroc', f3(e['auroc'])); put(f'E.{t}.n', e['n']); put(f'E.{t}.cam_zero', e['cam_zero']); [put(f'E.{t}.{k}', v) for k, v in e['outcomes'].items()]
    for k, v in e.items():
        if isinstance(v, dict) and 'mean' in v: s = sg if '-' in k else f2; put(f'E.{t}.{k}', (sg if '-' in k else f2)(v['mean'])); put(f'E.{t}.{k}.ci', ci(v['ci'], s)); 'p' in v and put(f'E.{t}.{k}.p', pv(v['p']))
    for n_, v in zip(e['shapley']['names'], e['shapley']['mean_abs']): put(f'E.{t}.shap.{slug(n_)}', f2(v))
    tot = sum(e['shapley']['mean_abs']); put(f'E.{t}.shap.imgshare', pc(e['shapley']['mean_abs'][0] / tot))
    for k, v in e['permutation'].items(): put(f'E.{t}.perm.{slug(k)}', f3(v['drop']))
L = E['A']['loc']; [put(f'E.loc.{k}', pc(v['mean']) if '-' not in k else mi(f"{100 * v['mean']:+.0f}")) for k, v in L.items() if isinstance(v, dict)]; [put(f'E.loc.{k}.ci', f"{pc(v['ci'][0])} to {pc(v['ci'][1])}" if '-' not in k else mi(f"{100 * v['ci'][0]:+.0f} to {100 * v['ci'][1]:+.0f}")) for k, v in L.items() if isinstance(v, dict)]; put('E.loc.n', L['n']); put('E.loc.patients', L['patients']); put('E.loc.median_area', pc(L['median_area'])); put('E.top.k', E['A']['top_attention']['k'])
c2 = lambda v: f"{f2(v['mean'])} ({ci(v['ci'], f2)})"; ro = lambda n, k: [n, c2(E['A'][k]), c2(E['B'][k])]
T['xai'] = dict(head=['Measure', 'Study A', 'Study B'], w=[8, 4, 4], size=8.5, rows=[['#Deletion (lower is better)', '', '']] + [ro(n, 'del_' + k) for k, n in (('cam', 'Grad-CAM'), ('lime', 'LIME'), ('centre', 'Centre-weighted map'), ('random', 'Random map'))] + [['#Insertion (higher is better)', '', '']] + [ro(n, 'ins_' + k) for k, n in (('cam', 'Grad-CAM'), ('lime', 'LIME'), ('centre', 'Centre-weighted map'), ('random', 'Random map'))] + [['#Agreement of Grad-CAM and LIME', '', ''], ro('Rank correlation over superpixels', 'spearman'), ro('Overlap of the top 20% of pixels (0.11 expected by chance)', 'iou20'), ['#Rank correlation with the original map', '', ''], ro('Grad-CAM, encoder weights randomised', 'cam_vs_random_encoder'), ro('Grad-CAM, classifier weights randomised', 'cam_vs_random_head'), ro('LIME, encoder weights randomised', 'lime_vs_random_encoder'), ro('LIME, classifier weights randomised', 'lime_vs_random_head'), ro('LIME, repeated with other random samples', 'lime_vs_repeat'), ['#Fit', '', ''], ro('LIME surrogate, weighted R^2^', 'lime_r2')])
p1 = lambda v: f"{100 * v['mean']:.0f} ({100 * v['ci'][0]:.0f} to {100 * v['ci'][1]:.0f})"
T['loc'] = dict(head=['Map', 'Share of the map inside the outline, % (95% CI)', 'Peak inside the outline, % (95% CI)'], w=[5, 5.6, 5.4], size=8.5, rows=[['Grad-CAM', p1(L['cam_share']), p1(L['cam_hit'])], ['Grad-CAM, share of the strongest cell', '–', p1(L['cam_cell'])], ['LIME', p1(L['lime_share']), p1(L['lime_hit'])], ['Centre-weighted map', p1(L['centre_share']), p1(L['centre_hit'])], ['Expected by chance (area of the outline)', p1(L['area']), p1(L['area'])]])
LB = dict(age='Age', male='Male sex', smoking='Smoking', smoking_years='Years of smoking', chewing='Chewing tobacco', chewing_years='Years of chewing', arecanut='Areca nut', arecanut_years='Years of areca nut', alcohol='Alcohol', alcohol_years='Years of alcohol', any_habit='Any habit', diabetes='Diabetes', hypertension='Hypertension', age_group='Age group', tobacco='Tobacco use', sun='Sun exposure', habits_missing='Habits not informed', skin_white='Skin colour: white', skin_black='Skin colour: black', skin_brown='Skin colour: brown', skin_missing='Skin colour not informed', Images='Images'); json.dump(LB, open(f'{m}/v2/feature_labels.json', 'w'))
for t in 'AB':
    e = E[t]; pr = e['permutation']; o = sorted(zip(e['shapley']['names'], e['shapley']['mean_abs']), key=lambda q: -q[1]); T['imp_' + t] = dict(head=['Input', 'Mean absolute Shapley value (log-odds)', 'Fall in AUROC when permuted'], w=[6, 5, 5], size=8.5, rows=[[LB[n], f2(v), f3(pr[n]['drop']) if n in pr else '–'] for n, v in o] + [['#Groups permuted together', '', '']] + [[n, '–', f3(pr[n]['drop'])] for n in pr if n not in LB])
sys.path[:0] = [f'{m}/v2', m]; from static_tables_v2 import T as ST; T.update(ST); sub = lambda c: re.sub(r'\{\{([\w.\-]+)\}\}', lambda q: str(V[q[1]]), str(c)); [T[k].update(rows=[[sub(c) for c in r] for r in T[k]['rows']]) for k in ST]
Z = lambda x: re.sub(r'[\u2212-](0\.0+)(?!\d)', r'\1', x) if isinstance(x, str) else x; V = {k: Z(v) for k, v in V.items()}; [T[k].update(rows=[[Z(c) for c in r] for r in T[k]['rows']]) for k in T]
json.dump(V, open(f'{m}/v2/values.json', 'w', encoding='utf8'), ensure_ascii=False, indent=0); json.dump(T, open(f'{m}/v2/tables.json', 'w', encoding='utf8'), ensure_ascii=False)
with open(f'{m}/v2/trace.csv', 'w', newline='', encoding='utf-8-sig') as f: w = csv.writer(f); w.writerow(['key', 'value in paper', 'results file']); [w.writerow([k, V[k], SRC.get(k, '')]) for k in V]
print(N0, '->', len(V), 'values')
