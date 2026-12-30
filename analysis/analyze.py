import sys,glob,os,re,hashlib,cv2,numpy as np,pandas as pd
root,out=sys.argv[1:3]; R=[];T={}
for p in sorted(glob.glob(root+'/*/*/*.mp4')):
    p=p.replace('\\','/');cls,split,f=p.split('/')[-3:]
    c=cv2.VideoCapture(p);fps=c.get(5);meta=int(c.get(7));F=[]
    while True:
        ok,x=c.read()
        if not ok:break
        F.append(x)
    if not F: R.append(dict(cls=cls,split=split,file=f,frames=0));continue
    g=[cv2.cvtColor(cv2.resize(x,(112,84)),cv2.COLOR_BGR2GRAY).astype(float) for x in F]
    d=[abs(a-b).mean() for a,b in zip(g,g[1:])]
    R.append(dict(cls=cls,split=split,file=f,group=int(re.search(r'_g(\d+)_',f)[1]),w=F[0].shape[1],h=F[0].shape[0],fps=round(fps,2),meta=meta,frames=len(F),sec=round(len(F)/fps,2),bright=round(np.mean(g),1),sharp=round(cv2.Laplacian(cv2.cvtColor(F[len(F)//2],cv2.COLOR_BGR2GRAY),cv2.CV_64F).var(),0),motion=round(np.mean(d),2),cuts=sum(v>40 for v in d),frozen=round(np.mean([v<.05 for v in d]),2),md5=hashlib.md5(open(p,'rb').read()).hexdigest()))
    s=np.mean([cv2.resize(x,(16,16)) for x in F[::5]],0).ravel();T[(cls,split,f)]=(s-s.mean())/s.std()
    row=[cv2.resize(F[int(i)],(160,120)) for i in np.linspace(0,len(F)-1,6)]
    im=np.hstack(row);cv2.putText(im,f'{split} g{R[-1]["group"]:02d}',(3,14),0,.45,(0,255,255),1)
    T.setdefault('img',{}).setdefault(cls,[]).append(im)
for k,v in T.pop('img').items(): cv2.imwrite(f'{out}/{k}.jpg',np.vstack(v))
df=pd.DataFrame(R);df.to_csv(out+'/clips.csv',index=False)
pd.set_option('display.width',250,'display.max_columns',30,'display.max_rows',99)
print(df.drop(columns='md5').to_string());print(df.groupby(['cls','split']).agg(n=('file','size'),sec_min=('sec','min'),sec_mean=('sec','mean'),sec_max=('sec','max'),motion=('motion','mean'),bright=('bright','mean')).round(2))
print('exact dup',df.md5.duplicated().sum())
print('same class+group in train&test:',[k for k,v in df.groupby(['cls','group']).split if v.nunique()>1])
K=list(T);P=sorted([(float((T[a]*T[b]).mean()),a,b) for i,a in enumerate(K) for b in K[i+1:]],reverse=True)
print('most similar average scenes');[print(round(s,3),a,b) for s,a,b in P[:10]]
