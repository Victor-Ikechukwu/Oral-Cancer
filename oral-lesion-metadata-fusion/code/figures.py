"""All figures. Usage: figures.py <dir> [names...]"""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch; from PIL import Image; from sklearn.metrics import roc_curve
root = sys.argv[1]; want = sys.argv[2:]; INK, MUT, GRID = '#191919', '#666666', '#e7e7e7'; BL, OR, AQ = '#257de0', '#f47230', '#00b894'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': INK, 'xtick.color': MUT, 'ytick.color': MUT, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 1, 'savefig.dpi': 300, 'legend.frameon': False, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial'})
J = lambda t: json.load(open(f'{root}/results/{t}.json')); M = lambda j, k: next(m for m in j['models'] if m['model'] == k); lab = lambda a, s, x=-.12, y=1.06: a.text(x, y, s, transform=a.transAxes, fontweight='bold', fontsize=11, va='top')
def save(f, n): f.savefig(f'{root}/figures/{n}.png', bbox_inches='tight', facecolor='white'); f.savefig(f'{root}/figures/{n}.pdf', bbox_inches='tight', facecolor='white'); plt.close(f); print(n)
def fig1():
    f, a = plt.subplots(figsize=(7.2, 6.3)); a.set(xlim=(0, 100), ylim=(-1, 88)); a.axis('off'); tint = {BL: '#cce3fd', OR: '#fde0d1', AQ: '#c9f1e8', MUT: '#f2f2f2'}
    def box(x, y, w, h, t, c=MUT, z=8, b=False): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=tint[c], ec=c, lw=1)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=z, fontweight='bold' if b else None, linespacing=1.25)
    ar = lambda x0, y0, x1, y1: a.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=MUT, lw=1, shrinkA=0, shrinkB=0))
    a.text(0, 86, 'a', fontweight='bold', fontsize=11); a.text(4, 86, 'Two cohorts, each pairing one image type with metadata', fontsize=9)
    fl = J('studyA_cohort_flow'); box(4, 66, 28, 16, f"Study A: SMART-OM\n{fl['patients_final']} patients\n{fl['images_final']} photographs\n+ patient metadata", BL); box(37, 66, 28, 16, 'Study B: NDB-UFES\n69 patients, 77 lesions\n237 histology fields\n+ patient metadata', OR); box(70, 66, 28, 16, 'Study C: both cohorts\nshared layers,\nno patient pairing\nacross cohorts', AQ)
    a.text(18, 62.5, 'OPMD vs no OPMD', ha='center', fontsize=8, color=MUT); a.text(51, 62.5, 'OSCC vs leukoplakia', ha='center', fontsize=8, color=MUT); a.text(84, 62.5, 'reported within cohort', ha='center', fontsize=8, color=MUT)
    a.text(0, 55, 'b', fontweight='bold', fontsize=11); a.text(4, 55, 'Fusion model (gated variant)', fontsize=9)
    box(2, 38, 17, 11, 'Images of one\npatient or lesion', BL); box(24, 38, 17, 11, 'Frozen encoder\n(1 of 6), PCA', BL); box(46, 38, 17, 11, 'Attention\npooling', BL); box(2, 20, 17, 11, 'Metadata', OR); box(24, 20, 17, 11, 'Impute,\nstandardise', OR); box(46, 20, 17, 11, 'Dense layer', OR); box(69, 29, 12, 11, 'Learned\ngate', AQ); box(86, 29, 13, 11, 'Class\nprobability', AQ)
    for y in (43.5, 25.5): ar(19, y, 24, y); ar(41, y, 46, y)
    ar(63, 43.5, 69, 37.5); ar(63, 25.5, 69, 31.5); ar(81, 34.5, 86, 34.5)
    a.text(0, 13, 'c', fontweight='bold', fontsize=11); a.text(4, 13, 'Evaluation', fontsize=9)
    for i, t in enumerate(['Repeated 5-fold\nCV by patient', 'Inner 3-fold CV:\nencoder, epochs', 'Pooled held-out\npredictions', 'Patient bootstrap,\nDeLong, calibration', 'Shortcut and\nsensitivity checks']): box(2 + i * 19.6, 0, 17.4, 9.5, t, MUT, 7.5); (ar(2 + i * 19.6 - 2.2, 4.75, 2 + i * 19.6, 4.75) if i else None)
    save(f, 'fig1_design')
def fig2():
    d = pd.read_csv(f'{root}/data/processed/ndb/images.csv'); g = [d[(d.TaskIV == t)].iloc[i].img for t, i in (('Leukoplakia without dysplasia', 4), ('Leukoplakia with dysplasia', 6), ('OSCC', 8))]; print(g)
    f, ax = plt.subplots(2, 3, figsize=(7.2, 4.1)); T = [('S0720', 'Normal'), ('S2184', 'Variation from normal'), ('S2374', 'OPMD')]
    for j in range(3):
        for i, (p, t) in enumerate([(f'{root}/data/processed/smartom/img/{T[j][0]}.jpg', T[j][1]), (f'{root}/data/processed/ndb/img/{g[j]}.jpg', ['Leukoplakia, no dysplasia', 'Leukoplakia, dysplasia', 'OSCC'][j])]):
            im = Image.open(p); w, h = im.size; r = 1.33; (w, h, x, y) = (w, int(w / r), 0, int((h - w / r) / 2)) if w / h < r else (int(h * r), h, int((w - h * r) / 2), 0); ax[i, j].imshow(im.crop((x, y, x + w, y + h))); ax[i, j].axis('off'); ax[i, j].set_title(t, fontsize=9, pad=4)
    lab(ax[0, 0], 'a', -.07, 1.13); lab(ax[1, 0], 'b', -.07, 1.13); f.subplots_adjust(wspace=.05, hspace=.18); save(f, 'fig2_samples')
def fig3():
    f, ax = plt.subplots(2, 2, figsize=(7.2, 7)); f.subplots_adjust(hspace=.34, wspace=.3)
    for i, (t, n) in enumerate([('A', 'Study A: OPMD vs no OPMD'), ('B', 'Study B: OSCC vs leukoplakia')]):
        q = pd.read_csv(f'{root}/results/oof_{t}.csv'); j = J('metrics_' + t); a, b = ax[0, i], ax[1, i]
        for k, c, nm, mk in (('image', BL, 'Image only', 'o'), ('meta_lr', OR, 'Metadata only', 's'), ('gated', AQ, 'Gated fusion', '^')):
            x, y, _ = roc_curve(q.y, q['p_' + k]); a.plot(x, y, color=c, lw=2, label=f"{nm} ({M(j, k)['auroc']:.3f})"); B = np.array_split(np.argsort(q['c_' + k].values), 6 if t == 'A' else 5); b.plot([q['c_' + k].values[s].mean() for s in B], [q.y.values[s].mean() for s in B], color=c, lw=2, marker=mk, ms=6, mec='white', label=nm)
        for z in (a, b): z.plot([0, 1], [0, 1], color='#c2c2c2', lw=1, ls='--', zorder=0); z.set(xlim=(-.03, 1.02), ylim=(-.03, 1.02), aspect='equal'); z.grid(color=GRID, lw=.6); z.set_axisbelow(True)
        a.set(xlabel='1 - specificity', ylabel='Sensitivity'); a.set_title(n, fontsize=9); a.legend(title='Model (AUROC)', loc='lower right', fontsize=8, title_fontsize=8); b.set(xlabel='Predicted probability', ylabel='Observed proportion'); b.legend(loc='upper left', fontsize=8); lab(a, 'ab'[i], -.17); lab(b, 'cd'[i], -.17)
    save(f, 'fig3_roc_calibration')
def forest(a, rows, xl):
    n = len(rows)
    for i, (nm, d, ci, c, tx) in enumerate(rows):
        y = n - i
        if d is None: a.text(-.02, y, nm, transform=a.get_yaxis_transform(), ha='right', va='center', fontsize=8.5, fontweight='bold'); continue
        a.plot(ci, [y, y], color=c, lw=2, solid_capstyle='round'); a.plot(d, y, 'o', color=c, ms=7, mec='white'); a.text(-.02, y, nm, transform=a.get_yaxis_transform(), ha='right', va='center', fontsize=8.5); a.text(1.02, y, tx, transform=a.get_yaxis_transform(), va='center', fontsize=8, color=MUT)
    a.set_yticks([]); a.set_ylim(.4, n + .6); a.spines['left'].set_visible(False); a.set_xlabel(xl); a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True)
s = lambda d, c: f'{d:+.3f} ({c[0]:+.3f}, {c[1]:+.3f})'.replace('-', '\u2212')
def fig4():
    R = []; g = lambda t, k='gated': next(c for c in J('metrics_' + t)['comparisons'] if c['a'] == k); C = J('metrics_C')
    add = lambda n, d, c, col: R.append((n, d, c, col, s(d, c))); hd = lambda n: R.append((n, None, None, None, None))
    hd('Study A: fusion minus image only'); [add('  ' + n, g('A', k)['delta'], g('A', k)['ci'], AQ) for k, n in (('gated', 'Gated (primary)'), ('concat', 'Concatenation'), ('cross', 'Attention'), ('late', 'Late'))]; add('  Gated, within recruitment site', g('A')['within_delta'], g('A')['within_ci'], AQ)
    hd('Study A sensitivity (gated)'); [add('  ' + n, g(t)['delta'], g(t)['ci'], AQ) for t, n in (('A_noconflict', 'No label conflicts'), ('A_clinagree', 'Clinical sheet agrees'), ('A_exif', 'Camera data present'))]
    hd('Study B: fusion minus best single'); [add('  ' + n, g('B', k)['delta'], g('B', k)['ci'], BL) for k, n in (('gated', 'Gated (primary)'), ('concat', 'Concatenation'), ('cross', 'Attention'), ('late', 'Late'))]; add('  Gated, plus site and size', g('B_tier2')['delta'], g('B_tier2')['ci'], BL)
    hd('Study C: shared minus separate'); [add('  ' + n, C[c]['joint_minus_separate']['delta'], C[c]['joint_minus_separate']['ci'], OR) for c, n in (('A', 'SMART-OM'), ('B', 'NDB-UFES'))]
    f, a = plt.subplots(figsize=(4.2, 5.8)); a.axvline(0, color=INK, lw=1); forest(a, R, 'Difference in AUROC (95% CI)'); save(f, 'fig4_differences')
def fig5():
    j = J('metrics_A'); S = J('image_level_and_shortcuts'); t = lambda v, c: f'{v:.3f} ({c[0]:.3f}, {c[1]:.3f})'; r = lambda n, d, c: (n, d['auroc'], d['ci'], c, t(d['auroc'], d['ci'])); m = lambda n, k, c: (n, M(j, k)['auroc'], M(j, k)['auroc_ci'], c, t(M(j, k)['auroc'], M(j, k)['auroc_ci'])); h = lambda n: (n, None, None, None, None)
    G = '#8a8a8a'; R = [h('Patient level: shortcuts'), r('  Recruitment site', j['shortcut_camp'], G), r('  Camera model', j['shortcut_camera'], G), r('  Views available', S['patient_view_counts_only'], G), h('Patient level: models'), m('  Metadata only', 'meta_lr', OR), m('  Image only', 'image', BL), m('  Gated fusion', 'gated', AQ), h('Image level: all sites'), r('  Anatomical site only', S['opmd_site_only'], G), r('  Image, patient split', S['opmd_patient_split'], BL), r('  Image, random split', S['opmd_image_split'], BL), h('Image level: buccal only'), r('  Metadata', S['buccal_meta'], OR), r('  Image', S['buccal_image'], BL), r('  Image and metadata', S['buccal_fusion'], AQ)]
    f, a = plt.subplots(figsize=(4.2, 5.2)); a.axvline(.5, color=INK, lw=1); forest(a, R, 'AUROC (95% CI)'); a.set_xlim(.44, 1); save(f, 'fig5_shortcuts')
def figS1():
    d = J('metrics_C'); f, ax = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True); ks = [('full', 'Both'), ('no_metadata', 'Images only'), ('no_images', 'Metadata only')]
    for i, (c, n) in enumerate((('A', 'SMART-OM'), ('B', 'NDB-UFES'))):
        for q, (z, col, nm) in enumerate((('separate', BL, 'Standard training'), ('separate_dropout', AQ, 'Modality dropout'))):
            for x, (k, _) in enumerate(ks): v = d[c][f'{z}|{k}']; ax[i].plot([x + (q - .5) * .22] * 2, v['ci'], color=col, lw=2); ax[i].plot(x + (q - .5) * .22, v['auroc'], 'os'[q], color=col, ms=7, mec='white', label=nm if x == 0 else None)
        ax[i].set_xticks(range(3), [k[1] for k in ks]); ax[i].set_title(n, fontsize=9); ax[i].grid(axis='y', color=GRID, lw=.6); ax[i].axhline(.5, color='#c2c2c2', lw=1, ls='--'); ax[i].set_xlabel('Available at test time'); ax[i].set_xlim(-.5, 2.5); lab(ax[i], 'ab'[i], -.1, 1.12)
    ax[0].set_ylabel('AUROC (95% CI)'); ax[0].legend(fontsize=8, loc='lower left'); save(f, 'figS1_missing')
def figS2():
    e = J('extras')['attention']; k = sorted(e, key=lambda q: -e[q]['opmd']); f, a = plt.subplots(figsize=(5.2, 3.2)); y = np.arange(8)[::-1]
    a.barh(y + .19, [e[q]['opmd'] for q in k], .34, color=OR, label='OPMD'); a.barh(y - .19, [e[q]['other'] for q in k], .34, color=BL, label='No OPMD'); a.set_yticks(y, k); a.set_xlabel('Mean attention weight'); a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True); a.legend(fontsize=8, loc='lower right'); save(f, 'figS2_attention')
def figS3():
    d = J('metrics_B_3class')['models']; f, ax = plt.subplots(1, 3, figsize=(7.2, 2.9)); L = ['None', 'Dysplasia', 'OSCC']; from matplotlib.colors import LinearSegmentedColormap as LC; cm = LC.from_list('b', ['#ffffff', '#84b9f3', '#1b64be'])
    for i, (k, n) in enumerate((('image', 'Image only'), ('meta_lr', 'Metadata only'), ('gated', 'Gated fusion'))):
        C = np.array(d[k]['confusion']); P = C / C.sum(1, keepdims=True); ax[i].imshow(P, cmap=cm, vmin=0, vmax=1); [ax[i].text(x, y, f'{C[y, x]}', ha='center', va='center', color='white' if P[y, x] > .6 else INK) for x in range(3) for y in range(3)]; ax[i].set_xticks(range(3), L, fontsize=8); ax[i].set_yticks(range(3), L if i == 0 else [''] * 3, fontsize=8); ax[i].set_title(n, fontsize=9); ax[i].set_xlabel('Predicted'); lab(ax[i], 'abc'[i], -.08, 1.16)
    ax[0].set_ylabel('True'); save(f, 'figS3_risk')
for n, fn in dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, fig5=fig5, figS1=figS1, figS2=figS2, figS3=figS3).items():
    if not want or n in want: fn()
