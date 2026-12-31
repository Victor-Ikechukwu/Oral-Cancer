import zipfile,sys,io,re,collections,warnings; warnings.filterwarnings('ignore')
import pandas as pd
z=zipfile.ZipFile(sys.argv[1])
x=pd.read_excel(io.BytesIO(z.read("SMART-OM/Metadata/Patient_s Metadata.xlsx")),sheet_name=None,header=None)
for k,d in x.items():
    print('###',k,d.shape); print(d.head(4).to_string(max_colwidth=60))
    h=d.iloc[0] if d.iloc[0].notna().sum()>d.shape[1]/2 else d.iloc[1]
    for c in d.columns:
        v=d[c].iloc[1:]; print(f'[{c}] {h[c]!r} n={v.notna().sum()} uniq={v.nunique()}:',dict(v.astype(str).str.strip().str[:45].value_counts().head(9)))
odd=collections.Counter(); ok=0
for n in z.namelist():
    if '01. Unannotated' in n and n.lower().endswith(('jpg','jpeg','png')):
        b=n.split('/')[-1].rsplit('.',1)[0]
        if re.fullmatch(r'SMITA\d{5}_[RW]_[A-Z]{2}',b): ok+=1
        else: odd[n.split('/')[1]+' :: '+b]+=1
print('standard names',ok,'odd',len(odd)); print('\n'.join(list(odd)[:140]))
