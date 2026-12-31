"""Set aside the first MetaBlock runs (no normalisation, see PROTOCOL.md) so that ablate.py trains the corrected version. Usage: rerun_metablock.py <dir>"""
import sys, pickle
for t in 'AB':
    f = f'{sys.argv[1]}/results/cv/ablation_{t}.pkl'; r = pickle.load(open(f, 'rb'))
    if 'published|metablock' in r and 'superseded|metablock' not in r: r['superseded|metablock'] = r.pop('published|metablock'); pickle.dump(r, open(f, 'wb')); print(t, 'moved')
