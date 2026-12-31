"""Index SMART-OM: parse ids, join allowed metadata, cache resized clean images, hash for duplicates.
Usage: python prepare_smartom.py <objective1 dir>"""
import sys, os, re, io, zipfile, hashlib, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor
root = sys.argv[1]; Z = f'{root}/data/raw/smartom/SMART-OM.zip'; out = f'{root}/data/processed/smartom'
os.makedirs(out + '/img', exist_ok=True)
CLS = {'01. Normal': 0, '02. Variation from normal': 1, '03. OPMD': 2, '04. Oral Cancer': 3}
data = {}
with zipfile.ZipFile(Z) as z:
    for n in z.namelist():
        if '/01. Unannotated/' in n and n.lower().endswith(('jpg', 'jpeg', 'png')): data[n] = z.read(n)
    mx = z.read("SMART-OM/Metadata/Patient_s Metadata.xlsx")
def work(it):
    k, (n, b) = it; p = n.split('/'); stem = p[-1].rsplit('.', 1)[0]
    m = re.match(r'SMITA0*(\d+)(-1)?\s*[_-]+\s*([RW])', stem); q = re.match(r'(\d+)\s*-', stem)
    im = Image.open(io.BytesIO(b)); ex = im.getexif(); dev = str(ex.get(272, '')).strip('\x00 '); w, h = im.size
    im = ImageOps.exif_transpose(im).convert('RGB'); s = 512 / min(im.size)
    if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    fid = f'S{k:04d}'; im.save(f'{out}/img/{fid}.jpg', quality=95)
    g = np.asarray(im.convert('L').resize((17, 16), Image.LANCZOS), int); bits = (g[:, 1:] > g[:, :-1]).ravel()
    return dict(img=fid, source=n, y4=CLS[p[1]], region=p[3][4:], num=int(m[1] if m else q[1]) if (m or q) else -1,
        suffix=(m[2] or '') if m else '', camp=m[3] if m else '', prefixed=bool(m), device=dev, w=w, h=h, bytes=len(b),
        md5=hashlib.md5(b).hexdigest(), dhash=''.join('1' if x else '0' for x in bits))
with ThreadPoolExecutor(8) as ex: d = pd.DataFrame(ex.map(work, enumerate(sorted(data.items()))))
d.to_csv(f'{out}/index_raw.csv', index=False)
m = pd.read_excel(io.BytesIO(mx), sheet_name=0, header=None).iloc[2:].reset_index(drop=True)
c = pd.read_excel(io.BytesIO(mx), sheet_name=1, header=None).iloc[2:].reset_index(drop=True)
m.to_pickle(f'{out}/meta0.pkl'); c.to_pickle(f'{out}/meta1.pkl')
