import zipfile,sys,collections,re
z=zipfile.ZipFile(sys.argv[1]); c=collections.Counter(); n=0
for i in z.infolist():
    if i.is_dir(): continue
    p=i.filename.split('/'); c['/'.join(p[:3]) if len(p)>3 else i.filename]+=1
for k,v in sorted(c.items()): print(v,k)
ims=[i.filename for i in z.infolist() if i.filename.lower().endswith(('.jpg','.jpeg','.png'))]
print(len(ims)); print('\n'.join(ims[::150]))
