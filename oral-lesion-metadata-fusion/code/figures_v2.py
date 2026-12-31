"""Figures added in version 2. Usage: figures_v2.py <dir> [names...]"""
import sys, os, pickle; from figures import *; from matplotlib.patches import Rectangle, FancyArrow, Circle, Polygon
want = sys.argv[2:]; HB, GR = '#1f4fbf', '#1a9850'; X2 = lambda: json.load(open(f'{root}/results/metrics_v2.json')); pk = lambda t: pickle.load(open([p for p in (f'{root}/results/cv/explain_{t}.pkl', f'{root}/results/cv/explain_{t}_test.pkl') if os.path.exists(p)][0], 'rb'))
def heat(rgb, m, a=.55): m = np.maximum(np.asarray(m, float), 0); m = m / max(m.max(), 1e-9); c = plt.get_cmap('inferno')(m)[..., :3]; return np.clip(rgb / 255 * (1 - a) + c * a, 0, 1)
def crop(p, r): im = Image.open(p).convert('RGB'); w, h = im.size; w2, h2 = (w, w / r) if w / h < r else (h * r, h); return im.crop((int((w - w2) / 2), int((h - h2) / 2), int((w + w2) / 2), int((h + h2) / 2)))
def method():
    W, H = 200, 138; f, a = plt.subplots(figsize=(7.4, 7.4 * H / W)); a.set(xlim=(0, W), ylim=(0, H)); a.axis('off'); f.subplots_adjust(0, 0, 1, 1); S, N = f'{root}/data/processed/smartom/img/', f'{root}/data/processed/ndb/img/'
    T = lambda x, y, s, z=6.6, c=INK, b=False, ha='center', va='center', **k: a.text(x, y, s, fontsize=z, color=c, fontweight='bold' if b else None, ha=ha, va=va, linespacing=1.2, **k)
    box = lambda x, y, w, h, c='#8f9bb3', fc='white', ls='-', lw=.9, r=1.2: a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=c, lw=lw, ls=ls)); img = lambda p, x, y, w, h: a.imshow(crop(p, w / h) if isinstance(p, str) else p, extent=(x, x + w, y, y + h), aspect='auto', zorder=3)
    blk = lambda x, y, dx, dy, L=6: a.add_patch(FancyArrow(x, y, dx, dy, width=2.1, head_width=4.6, head_length=2.6, length_includes_head=True, fc='#3d73e0', ec='none', zorder=5)); thin = lambda x0, y0, x1, y1: a.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=MUT, lw=.9, shrinkA=0, shrinkB=0, mutation_scale=7), zorder=4); tag = lambda x, y, w, h, t, c, z=6.3: (box(x, y, w, h, c, {BL: '#e3effd', OR: '#fdebe1', AQ: '#dcf6f0', MUT: '#f4f4f4'}[c]), T(x + w / 2, y + h / 2, t, z))
    # 1 datasets
    T(20, 133, 'Open cohorts', 8, HB, True, va='baseline'); T(20, 128, 'Study A: SMART-OM', 7, b=True); [img(S + i + '.jpg', 2 + 12.4 * k, 115, 11.4, 9.5) for k, i in enumerate(('S0720', 'S2184', 'S2374'))]; [T(7.7 + 12.4 * k, 111.8, t, 5.8, MUT, va='baseline') for k, t in enumerate(('Normal', 'Variation', 'OPMD'))]; T(20, 107.4, f"325 patients, {J('studyA_cohort_flow')['images_final']} photographs", 6.3)
    d = pd.read_csv(f'{root}/data/processed/ndb/images.csv'); g = [d[d.TaskIV == t].iloc[i].img for t, i in (('Leukoplakia without dysplasia', 4), ('Leukoplakia with dysplasia', 6), ('OSCC', 8))]; T(20, 100, 'Study B: NDB-UFES', 7, b=True); [img(f'{N}{i}.jpg', 2 + 12.4 * k, 87, 11.4, 9.5) for k, i in enumerate(g)]; [T(7.7 + 12.4 * k, 83.4, t, 5.8, MUT, va='baseline') for k, t in enumerate(('No dysplasia', 'Dysplasia', 'OSCC'))]; T(20, 79.2, '77 lesions, 237 histology fields', 6.3)
    tag(2, 57.5, 36.2, 16.5, 'Patient metadata\nage, sex, tobacco, alcohol,\nareca nut (A), comorbidity (A),\nsun exposure, skin colour (B)', OR, 6.1); blk(40, 96, 6, 0)
    # 2 preprocessing
    box(47.5, 56, 35, 75, '#5b78c7', ls=(0, (4, 2)), lw=1.1); T(65, 133, 'Preprocessing', 8, HB, True, va='baseline'); img(S + 'S2374.jpg', 50, 114.5, 14, 11.6); T(65.8, 120.3, 'Resize to\n512 pixels,\nview indicator', 6.1, ha='left')
    im = crop(f'{N}{g[2]}.jpg', 4 / 3); img(im, 50, 92, 18, 13.5); [a.plot([50 + 4.5 * k] * 2, [92, 105.5], color='white', lw=.9, zorder=4) for k in (1, 2, 3)]; [a.plot([50, 68], [92 + 4.5 * k] * 2, color='white', lw=.9, zorder=4) for k in (1, 2)]; T(69, 98.7, '12 tiles\nand the\nwhole field', 6.1, ha='left'); tag(50, 75.5, 30, 9.5, 'Metadata: median\nimputation, scaling', OR); tag(50, 60, 30, 9.5, 'Fitted on training\npatients only', MUT); blk(83.6, 96, 6, 0)
    # 3 encoders
    box(91, 56, 31, 75, '#5b78c7', ls=(0, (4, 2)), lw=1.1); T(106.5, 133, 'Image encoders', 8, HB, True, va='baseline'); [tag(93.5, 120.2 - 8 * k, 26, 6.6, t, BL) for k, t in enumerate(('ConvNeXt-Tiny', 'Swin V2-Tiny', 'EfficientNetV2-S', 'ResNet-50', 'DenseNet-121', 'BiomedCLIP'))]; T(106.5, 75.6, 'Frozen; one chosen by\ninner cross-validation', 6.1, MUT); tag(93.5, 60, 26, 9.5, '64 principal\ncomponents', MUT); blk(123, 96, 6, 0)
    # 4 fusion and classification
    box(130.5, 56, 67.5, 75, '#5b78c7', ls=(0, (4, 2)), lw=1.1); T(164, 133, 'Fusion and classification', 8, HB, True, va='baseline'); tag(133, 116, 17, 10, 'Attention\npooling', BL); tag(133, 98, 17, 10, 'Dense layer\n(metadata)', OR); tag(155.5, 107, 11.5, 10, 'Gate', AQ, 6.8); thin(150, 121, 155.5, 114.5); thin(150, 103, 155.5, 109.5)
    cx = (172, 179, 186); ly = [[116.5, 112, 107.5], [118.7, 114.2, 109.7, 105.2], [114.2, 109.7]]; thin(167, 112, 170.6, 112)
    for i in (0, 1): [a.plot([cx[i], cx[i + 1]], [p, q], color='#b9c3d8', lw=.6, zorder=2) for p in ly[i] for q in ly[i + 1]]
    [a.add_patch(Circle((x, y), 1.35, fc='#dcf6f0', ec=AQ, lw=.8, zorder=3)) for x, l in zip(cx, ly) for y in l]; T(178.5, 101.4, 'Classifier', 6.1, MUT)
    T(133, 92.7, 'Alternatives compared on the same folds', 6.3, b=True, ha='left'); [tag(133 + 21.2 * k, 83, 20, 6.8, t, AQ, 6) for k, t in enumerate(('Concatenation', 'Attention', 'Late'))]; [tag(133 + 15.9 * k, 74.6, 14.7, 6.8, t, MUT, 6) for k, t in enumerate(('MetaBlock', 'MetaNet', 'DAFT', 'Pathomic'))]
    tag(133, 59, 20, 12, 'Study A\nOPMD or\nno OPMD', BL, 6.1); tag(154.2, 59, 20, 12, 'Study B\nOSCC or\nleukoplakia', OR, 6.1); tag(175.4, 59, 20, 12, 'Study C\none shared\nmodel', AQ, 6.1); blk(164, 54.8, 0, -7)
    # 5 explainability
    box(66, 3, 132, 43.5, GR, '#f6fcf8', lw=1.6); T(132, 42.6, 'Explainability with Grad-CAM, LIME and Shapley values', 8, GR, True)
    for r, (t, x0) in enumerate((('A', 69), ('B', 134))):
        q = pk(t); D = q['maps']; k = rep(t); m = D[k]; h = m['rgb']; [img(z, x0 + 20.2 * i, 15, 19.2, 19.2) for i, z in enumerate((h, heat(h, m['cam']), heat(h, np.maximum(m['w'], 0)[m['seg']])))]; [T(x0 + 9.6 + 20.2 * i, 35.9, s, 6.3, va='baseline') for i, s in enumerate(('Input', 'Grad-CAM', 'LIME'))]; T(x0 + 29.8, 10.9, ('OPMD, clinical photograph', 'OSCC, histopathology')[r], 6.3, va='baseline')
    T(132, 5.8, 'Checks: deletion and insertion, randomised weights, lesion outlines', 6.3, MUT)
    # 6 evaluation
    box(2, 3, 57, 43.5, '#5b78c7', '#f7f9fe', lw=1.2); T(30.5, 42.6, 'Evaluation', 8, HB, True); [tag(5, 33.2 - 7.2 * k, 51, 6, t, MUT, 6.3) for k, t in enumerate(('Nested cross-validation by patient', 'Patient bootstrap, 2000 samples', 'Discrimination and calibration', 'Ablation and published methods', 'Shortcut and sensitivity checks'))]; blk(65.2, 24.7, -5.4, 0)
    save(f, 'v2_fig1_methodology')
VN = [('rerun', 'Unchanged, trained again'), ('mean pooling', 'Mean pooling'), ('max pooling', 'Maximum pooling'), ('PCA 16', '16 components'), ('PCA 32', '32 components'), ('PCA 128', '128 components'), ('no view indicator', 'No view indicator'), ('tiles only', 'Tiles only'), ('whole field only', 'Whole field only'), ('average of six encoders', 'Average of six encoders'), ('only demographics', 'Demographics only'), ('without demographics', 'Without demographics'), ('only habits', 'Habits only'), ('without habits', 'Without habits'), ('only comorbidity', 'Comorbidity only'), ('without comorbidity', 'Without comorbidity')]
def ablation():
    x = X2(); f, ax = plt.subplots(1, 2, figsize=(7.4, 7)); f.subplots_adjust(wspace=.95, left=.2, right=.985)
    for i, t in enumerate('AB'):
        R = []; a = ax[i]; gp = lambda k: [q for q in VN if f'{k}|{q[0]}' in x[t]]
        for k, h, c in (('image', 'Image model', BL), ('gated', 'Gated fusion', AQ)): R.append((h, None)); R += [('  ' + n, x[t][f'{k}|{q}'], c) for q, n in gp(k)]
        R.append(('Fusion method, against image only', None)); R += [('  ' + n, x[t][f'published|{q}']['vs_image'], OR) for q, n in (('metablock', 'MetaBlock'), ('metanet', 'MetaNet'), ('daft', 'DAFT'), ('pathomic', 'Pathomic Fusion'))]
        n = len(R); a.axvline(0, color=INK, lw=1)
        for j, r in enumerate(R):
            y = n - j; a.text(-.03, y, r[0], transform=a.get_yaxis_transform(), ha='right', va='center', fontsize=7.6, fontweight='bold' if r[1] is None else None)
            if r[1] is not None and r[1]['delta'] < -.12: d_ = r[1]; a.annotate('', (-.118, y), (-.1, y), arrowprops=dict(arrowstyle='-|>', color=r[2], lw=1.8, mutation_scale=9)); a.text(-.097, y, f"{d_['delta']:.3f} ({d_['ci'][0]:.3f} to {d_['ci'][1]:.3f})".replace('-', '\u2212'), fontsize=6.2, va='center', color=MUT, bbox=dict(fc='white', ec='none', pad=.8), zorder=5); continue
            if r[1] is not None: a.plot(r[1]['ci'], [y, y], color=r[2], lw=1.8, solid_capstyle='round'); a.plot(r[1]['delta'], y, 'o', color=r[2], ms=5.5, mec='white')
        a.set_xlim((-.08, .065) if t == 'A' else (-.12, .05)); a.set_yticks([]); a.set_ylim(.3, n + .7); a.spines['left'].set_visible(False); a.set_xlabel('Change in AUROC (95% CI)'); a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True); a.set_title('Study A: photographs' if t == 'A' else 'Study B: histopathology', fontsize=9); lab(a, 'ab'[i], -.86, 1.045)
    save(f, 'v2_fig_ablation')
def encoders():
    f, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True); N = dict(convnext='ConvNeXt', swinv2='Swin V2', effnetv2='EfficientNetV2', resnet50='ResNet-50', densenet121='DenseNet-121', biomedclip='BiomedCLIP'); x = X2()
    for i, t in enumerate('AB'):
        for k, c, m, o in (('image', BL, 'o', -.12), ('gated', AQ, '^', .12)):
            for j, e in enumerate(N): r = x[t][f'{k}|encoder {e}']; ax[i].plot([j + o] * 2, r['aci'], color=c, lw=1.8, solid_capstyle='round'); ax[i].plot(j + o, r['auroc'], m, color=c, ms=6.5, mec='white', label={'image': 'Image only', 'gated': 'Gated fusion'}[k] if j == 0 else None)
        ax[i].set_xticks(range(6), N.values(), rotation=30, ha='right', fontsize=8); ax[i].grid(axis='y', color=GRID, lw=.6); ax[i].set_axisbelow(True); ax[i].set_title(('Study A', 'Study B')[i], fontsize=9); lab(ax[i], 'ab'[i], -.1, 1.12)
    ax[0].set_ylabel('AUROC (95% CI)'); ax[0].legend(loc='lower left', fontsize=8); save(f, 'v2_figS_encoders')
def picks(t, mode):                                                     # rule in PROTOCOL.md: most extreme or median prediction within each outcome
    R = J(f'explain_{t}')['records'] if os.path.exists(f'{root}/results/explain_{t}.json') else J(f'explain_{t}_test')['records']; out = []
    for nm, a, b, sg in (('TP', 1, 1, -1), ('FN', 0, 1, 1), ('FP', 1, 0, -1), ('TN', 0, 0, 1)):
        g = sorted([q for q in R if q['y'] == b and (q['logit'] > 0) == bool(a)], key=lambda q: sg * q['logit']); out.append((nm, (g[0] if mode == 'extreme' else g[len(g) // 2]) if g else None))
    return out
OUT = dict(TP='True positive', FN='False negative', FP='False positive', TN='True negative')
def panel(mode, name):
    W, H = 7.4, 6.95; f = plt.figure(figsize=(W, H))
    P = [('A', p) for p in picks('A', mode)] + [('B', p) for p in picks('B', mode)]; mp = {t: pk(t)['maps'] for t in 'AB'}
    s = 1.12; cw = 3 * s + 2 * .05
    for i, (t, (nm, q)) in enumerate(P):
        c, r = 'AB'.index(t), i % 4; X0 = .12 + c * (cw + .28); Y0 = H - .82 - s - r * (s + .33)
        if q is None: f.text((X0) / W, (Y0 + s / 2) / H, f'{OUT[nm]}: no case', fontsize=8); continue
        m = mp[t][q['unit']]; h = m['rgb']; pr = 1 / (1 + np.exp(-q['logit']))
        for k, z in enumerate((h, heat(h, m['cam']), heat(h, np.maximum(m['w'], 0)[m['seg']]))):
            a = f.add_axes([(X0 + k * (s + .05)) / W, Y0 / H, s / W, s / H]); a.imshow(z); a.axis('off')
            if m.get('outline') is not None: a.contour(np.asarray(m['outline'] if not isinstance(m['outline'], tuple) else m['outline'][0], float), [.5], colors='#7CFC00', linewidths=1)
            if r == 0: a.set_title(('Input', 'Grad-CAM', 'LIME')[k], fontsize=8, pad=19)
        f.text(X0 / W, (Y0 + s + .06) / H, f"{OUT[nm]}, probability {'< 0.01' if pr < .01 else '> 0.99' if pr > .99 else format(pr, '.2f')}", fontsize=8, va='bottom')
    for c, t in enumerate(('Study A: photographs', 'Study B: histopathology')): f.text((.12 + c * (cw + .28)) / W, (H - .12) / H, 'ab'[c], fontsize=11, fontweight='bold', va='top'); f.text((.32 + c * (cw + .28)) / W, (H - .13) / H, t, fontsize=9, va='top')
    save(f, name)
def maps(): panel('extreme', 'v2_fig_maps')
def maps_median(): panel('median', 'v2_figS_maps_median')
def localised():                                                        # outlined OPMD photographs: best, median and worst share of the Grad-CAM map inside the outline
    E = J('explain_A'); L = sorted(E['localisation'], key=lambda q: -q['cam_share']); D = pk('A')['maps']; n = len(L); idx = [0, n // 4, n // 2, 3 * n // 4, n - 1]; f, ax = plt.subplots(3, 5, figsize=(7.4, 4.6)); f.subplots_adjust(wspace=.04, hspace=.05)
    for j, i in enumerate(idx):
        q = L[i]; m = D[('loc', q['unit'], q['view'])]; h = m['rgb']
        for k, z in enumerate((h, heat(h, m['cam']), heat(h, np.maximum(m['w'], 0)[m['seg']]))): a = ax[k, j]; a.imshow(z); a.contour(m['outline'].astype(float), [.5], colors='#7CFC00', linewidths=1.1); a.set(xticks=[], yticks=[]); [v.set_visible(False) for v in a.spines.values()]; (a.set_ylabel(('Input', 'Grad-CAM', 'LIME')[k], fontsize=8) if j == 0 else None)
        ax[0, j].set_title(('Highest', 'Upper quartile', 'Median', 'Lower quartile', 'Lowest')[j] + f"\n{100 * q['cam_share']:.0f}% inside", fontsize=8)
    save(f, 'v2_figS_localisation')
def checks():
    x = X2(); f = plt.figure(figsize=(7.4, 6.6)); g = f.add_gridspec(2, 2, hspace=.42, wspace=.55, left=.17, right=.98, top=.94, bottom=.08); LBL = json.load(open(f'{root}/manuscript/v2/feature_labels.json'))
    a = f.add_subplot(g[0, 0]); b = f.add_subplot(g[0, 1]); ro = [('ins_cam-random', 'Insertion: Grad-CAM', 1), ('ins_lime-random', 'Insertion: LIME', 1), ('del_cam-random', 'Deletion: Grad-CAM', -1), ('del_lime-random', 'Deletion: LIME', -1)]
    def dots(a, rows, xl, y0=None, leg=True):
        n = len(rows)
        for j, (k, nm, s) in enumerate(rows):
            for t, c, m, o in (('A', BL, 'o', .15), ('B', OR, 's', -.15)): r = x['explain_' + t][k]; v = [s * q for q in r['ci']]; a.plot(v, [n - j + o] * 2, color=c, lw=1.8, solid_capstyle='round'); a.plot(s * r['mean'], n - j + o, m, color=c, ms=6, mec='white', label={'A': 'Study A', 'B': 'Study B'}[t] if j == 0 else None)
        a.set_yticks(range(n, 0, -1), [r[1] for r in rows], fontsize=8); a.set_ylim(.4, n + .6); a.tick_params(axis='y', length=0, labelcolor=INK); a.spines['left'].set_visible(False); a.set_xlabel(xl, fontsize=8.5); a.locator_params(axis='x', nbins=4); a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True); (a.axvline(y0, color=INK, lw=1) if y0 is not None else None)
    dots(a, ro, 'Gain over a random map', 0); a.legend(fontsize=8, loc='upper center', bbox_to_anchor=(.4, 1.17), ncol=2, handletextpad=.2, columnspacing=1); dots(b, [('spearman', 'Grad-CAM and LIME', 1), ('cam_vs_random_encoder', 'Grad-CAM,\nrandom encoder', 1), ('cam_vs_random_head', 'Grad-CAM,\nrandom classifier', 1), ('lime_vs_random_encoder', 'LIME,\nrandom encoder', 1), ('lime_vs_random_head', 'LIME,\nrandom classifier', 1), ('lime_vs_repeat', 'LIME, repeated', 1)], 'Rank correlation', 0)
    for i, (t, c) in enumerate((('A', BL), ('B', OR))):
        e = x['explain_' + t]['shapley']; o = sorted(zip(e['mean_abs'], e['names']))[-9:]; q = f.add_subplot(g[1, i]); q.barh([LBL[n] for _, n in o], [v for v, _ in o], color=[c if n != 'Images' else '#8a8a8a' for _, n in o], height=.62); [q.text(v + .012 * o[-1][0], j, f'{v:.2f}', va='center', fontsize=7.5, color=MUT) for j, (v, _) in enumerate(o)]; q.set_xlim(0, o[-1][0] * 1.13); q.tick_params(axis='y', length=0, labelsize=8, labelcolor=INK); q.set_xlabel('Mean absolute Shapley value (log-odds)', fontsize=8.5); q.set_title(('Study A', 'Study B')[i], fontsize=9); lab(q, 'cd'[i], -.42, 1.1)
    lab(a, 'a', -.42, 1.14); lab(b, 'b', -.42, 1.14); save(f, 'v2_fig_checks')
def rep(t):                                                             # median-prediction true positive (rule in PROTOCOL.md)
    p = [q for q in (f'{root}/results/explain_{t}.json', f'{root}/results/explain_{t}_test.json') if os.path.exists(q)][0]; r = sorted([q for q in json.load(open(p))['records'] if q['y'] == 1 and (q['logit'] > 0 or 'test' in p)], key=lambda q: q['logit']); D = pk(t)['maps']; u = r[(len(r) - 1) // 2]['unit']; return u if u in D else next(k for k in D if k == u or (isinstance(k, tuple) and k[0] == u))
if __name__ == '__main__':
    for n in want: globals()[n]()
