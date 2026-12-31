"""A page cut into its blocks of text, from the picture alone (no text, nothing taught).
1. A break: white of an even width that stays beside several lines (the wider, the fewer lines are needed); a gap between words does not stay.
2. Lines: letters joined sideways, never over a break.
3. A box: lines under one another between the same breaks, of one size of letter.
4. It goes on: where the width changes, the text runs on into the next box if its last line is full and the letters are the same size; a last line with white after it ends the text."""
import cv2,numpy as np
def runs(v):
    d=np.diff(np.concatenate(([0],v.astype(np.int8),[0]))); return list(zip(np.where(d==1)[0],np.where(d==-1)[0]))
class R: pass
def black(g):
    """Ink, with the paper evened out first (grey, stained or unevenly lit scans)."""
    if (g>235).mean()>.55 and np.percentile(g,3)<110: return (g<140).astype(np.uint8)       # a clean black and white scan
    s=cv2.resize(g,(g.shape[1]//4,g.shape[0]//4),interpolation=cv2.INTER_AREA); bg=cv2.medianBlur(cv2.dilate(s,np.ones((9,9),np.uint8)),41); bg=cv2.resize(bg,(g.shape[1],g.shape[0]))
    n=np.clip(g.astype(np.float32)*255/np.maximum(bg,40),0,255).astype(np.uint8); q=n[n<225]; t=cv2.threshold(q.reshape(-1,1),0,255,cv2.THRESH_OTSU)[0] if q.size>500 else 140
    m=(n<min(185,max(t,110))).astype(np.uint8); m[cv2.resize((bg<70).astype(np.uint8),(g.shape[1],g.shape[0]))>0]=0; return m
def analyse(g):
    r=R(); H,W=g.shape; r.ink=ink=black(g)
    n,lab,st,ce=cv2.connectedComponentsWithStats(ink,connectivity=8); h=st[:,3]; w=st[:,2]; k=(h>5)&(h<H*.03)&(w<W*.06)&(w>2); r.xh=xh=float(np.median(h[k][h[k]>7])) if (h[k]>7).any() else 12.
    keep=(h<6*xh)&(w<8*xh)&(st[:,4]>=max(4,.03*xh*xh)); keep[0]=False                     # (rules, frames, scan edges and specks are no letters)
    r.let=let=keep[lab].astype(np.uint8); r.rules=[tuple(st[i][:4]) for i in np.where((w>=8*xh)&(h<1.2*xh))[0] if i]
    r.comp=np.array([(x+w//2,y+h//2,h,a) for x,y,w,h,a in st[1:][keep[1:]] if .45*xh<h<2.6*xh and w>.3*h],float).reshape(-1,4); r.dt=cv2.distanceTransform(let,cv2.DIST_L2,3)
    r.loc=loc=local(st,keep,xh,H,W)                            # the size of the letters round each place (a quarter of the scale)
    near=cv2.dilate(let,np.ones((int(1.5*xh),1),np.uint8)); q=int(14*xh)       # white counts only beside lines: ink left and right of it on its row (page margins do not)
    c=np.cumsum(np.pad(near.astype(np.int32),((0,0),(q,q+1))),1,dtype=np.int32); left=c[:,q-1:q-1+W]-c[:,:W]; right=c[:,2*q:2*q+W]-c[:,q:q+W]; white=((let==0)&(left>0)&(right>0)).astype(np.uint8)
    r.br=np.zeros_like(let)
    for ww,rows in BREAKS:                                     # each width with the lines it must stay beside (a line: about two letters high)
        a=cv2.erode(white,np.ones((1,max(3,int(.8*ww*xh))),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0); a=cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((int(rows*1.5*xh),1),np.uint8))
        n,lab,st2,ce=cv2.connectedComponentsWithStats(a,connectivity=4)
        for k in range(1,n):
            x,y,w,h,ar=st2[k]; w0=ar/h+.8*ww*xh; z=loc[max(0,y//4):(y+h)//4+1,max(0,int(x-4*xh)//4):int(x+w+4*xh)//4+1]; lx=float(np.median(z)) if z.size else xh
            if w0<ww*lx: continue
            if h>=(rows if even(near,lab[y:y+h,x:x+w]==k,x,y,lx)>=EVEN else RAGGED[ww])*2*lx-.8*lx:
                m=cv2.dilate((lab[y:y+h,x:x+w]==k).astype(np.uint8),np.ones((1,3),np.uint8)); e=int(.8*ww*xh)//2; m=cv2.dilate(cv2.copyMakeBorder(m,0,0,e,e,cv2.BORDER_CONSTANT),np.ones((1,2*e+1),np.uint8)); X=x-e
                a0,a1=max(0,X),min(W,X+m.shape[1]); r.br[y:y+h,a0:a1]|=m[:,a0-X:a1-X]
    r.br&=(let==0).astype(np.uint8); return r
BREAKS=((.7,8),(1.0,5.5),(1.7,3.2)); RAGGED={.7:18,1.0:11,1.7:5}; EVEN=.75      # (even edges: few lines are enough; ragged edges, as word gaps have: many more)
def even(near,m,x,y,lx):
    """How even the white is: the share of its height where the letters beside it begin at one place, on the worse side."""
    W=near.shape[1]; q=int(3*lx); A=[];B=[]
    for d in range(0,m.shape[0],3):
        v=np.where(m[d])[0]
        if not len(v): continue
        c=x+int(v.mean()); row=near[y+d,max(0,c-q):min(W,c+q)]; o=c-max(0,c-q); l=np.where(row[:o])[0]; r=np.where(row[o:])[0]; A.append(c-o+l[-1] if len(l) else -1); B.append(c+r[0] if len(r) else -1)
    def share(v):
        v=np.array([z for z in v if z>=0])
        if len(v)<4: return 0.
        return max(float((abs(v-z)<=.33*lx).mean()) for z in np.percentile(v,(15,30,50,70,85)))
    return min(share(A),share(B))
def local(st,keep,xh,H,W):
    s=np.zeros((H//4+2,W//4+2),np.float32); n=s.copy()
    for x,y,w,h,a in st[1:][keep[1:]]:
        if .6*xh<h<2.6*xh and w>.35*h: s[(y+h//2)//4,(x+w//2)//4]+=h; n[(y+h//2)//4,(x+w//2)//4]+=1
    k=(int(7*xh/4)|1,)*2; s=cv2.boxFilter(s,-1,k,normalize=False); n=cv2.boxFilter(n,-1,k,normalize=False); return np.where(n>2,s/np.maximum(n,1),xh)
def lines(r):
    xh=r.xh; H,W=r.let.shape; sm=cv2.morphologyEx(cv2.copyMakeBorder(r.let,0,0,40,40,cv2.BORDER_CONSTANT),cv2.MORPH_CLOSE,np.ones((1,int(1.7*xh)),np.uint8))[:,40:-40].copy(); sm[r.br>0]=0
    n,lab,st,_=cv2.connectedComponentsWithStats(sm,connectivity=8); P=[]
    for i in range(1,n):
        x,y,w,h,a=st[i]
        if w<.5*xh and h<.5*xh: continue
        P.append([x,y,x+w,y+h,i])
    big=[p for p in P if p[2]-p[0]>5*(p[3]-p[1])]; lh=np.median([p[3]-p[1] for p in big]) if big else 1.3*xh; out=[]
    for x0,y0,x1,y1,i in P:                                    # touching lines parted at the thinnest rows
        if y1-y0<1.75*lh: out.append([x0,y0,x1,y1]); continue
        m=((lab[y0:y1,x0:x1]==i)&(r.let[y0:y1,x0:x1]>0)).sum(1).astype(float); s=np.convolve(m,np.ones(max(3,int(.35*xh))),'same'); t=.38*np.percentile(s,75); hi=[(a,b) for a,b in runs(s>t) if b-a>.25*xh]
        c=[0]+[int(b1+np.argmin(s[b1:a2+1])) for (_,b1),(a2,_) in zip(hi,hi[1:])]+[y1-y0]
        for a,b in zip(c,c[1:]):
            z=np.where((lab[y0+a:y0+b,x0:x1]==i).any(0))[0]
            if len(z) and b-a>.4*xh: out.append([x0+int(z[0]),y0+a,x0+int(z[-1])+1,y0+b])
    # pieces of one row with no break between them
    out.sort(key=lambda b:b[0]); par=list(range(len(out)))
    def f(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    B=np.array(out,float).reshape(-1,4)
    for i in range(len(out)):
        a=B[i]; o=np.minimum(a[3],B[:,3])-np.maximum(a[1],B[:,1]); hh=np.minimum(a[3]-a[1],B[:,3]-B[:,1]); gap=B[:,0]-a[2]
        for j in np.where((o>.55*hh)&(gap<4.5*xh)&(gap>-1.2*xh)&(B[:,0]>=a[0]))[0]:
            if i==j: continue
            y=int((max(a[1],B[j,1])+min(a[3],B[j,3]))/2); x0,x1=int(min(a[2],B[j,0])),int(max(a[2],B[j,0]))+1
            if not r.br[y,x0:x1].any(): par[f(i)]=f(j)
    G={}
    for i in range(len(out)): G.setdefault(f(i),[]).append(out[i])
    L=[]
    for v in G.values():
        b=[min(q[0] for q in v),min(q[1] for q in v),max(q[2] for q in v),max(q[3] for q in v)]
        if b[2]-b[0]<1.*xh or b[3]-b[1]<.55*xh: continue
        p=r.let[b[1]:b[3],b[0]:b[2]].sum(1); q=np.where(p>.45*p.max())[0]; L.append({'box':[int(z) for z in b],'x':float(q[-1]-q[0]+1)})
    return sorted(L,key=lambda l:(l['box'][1],-l['box'][2]))
def size(r,L):
    """Each line's letter height (h), stroke thickness (t) and the row's distance to the next (p)"""
    c=r.comp[r.comp[:,1].argsort()]; ys=c[:,1]
    for l in L:
        x0,y0,x1,y1=l['box']; q=c[np.searchsorted(ys,y0):np.searchsorted(ys,y1)]; q=q[(q[:,0]>=x0)&(q[:,0]<=x1)]
        v=np.sort(q[:,2]); l['h']=float(v[int(.3*len(v)):max(int(.8*len(v)),int(.3*len(v))+1)].mean()) if len(q)>3 else l['x']; l['k']=len(q); d=r.dt[y0:y1,x0:x1]; m=d[d>0]; l['t']=float(np.percentile(m,80)) if m.size else 1.
def slots(r,L):
    W=r.let.shape[1]
    for l in L:
        x0,y0,x1,y1=l['box']; y=(y0+y1)//2; b=runs(r.br[y]>0); l['s0']=max((e for s,e in b if e<=x0+4),default=0); l['s1']=min((s for s,e in b if s>=x1-4),default=W)
def boxes(r,L):
    xh=r.xh; op=[]; done=[]
    for i,l in enumerate(L):
        b=l['box']; best=None
        for c in op:
            q=L[c[-1]]; p=q['box']; gap=b[1]-p[3]; ref=np.median([L[k]['box'][0] for k in c[-6:]]),np.median([L[k]['box'][2] for k in c[-6:]])
            if gap>1.6*xh or gap<-1.2*xh: continue
            w=min(b[2],p[2])-max(b[0],p[0])
            if w<=0: continue
            same=abs(b[0]-ref[0])<1.6*xh and abs(b[2]-ref[1])<1.6*xh           # the same width
            short=b[0]>ref[0]-1.2*xh and b[2]<ref[1]+1.2*xh and b[2]-b[0]<ref[1]-ref[0] and (l['s0']<=ref[0]+1.2*xh and l['s1']>=ref[1]-1.2*xh)   # a short line inside it, white (not a break) beside it
            wide=len(c)>=1 and p[2]-p[0]<b[2]-b[0] and q['s0']<=b[0]+1.2*xh and q['s1']>=b[2]-1.2*xh and l['s0']>=q['s0']-1.6*xh and l['s1']<=q['s1']+1.6*xh   # after a short line, the full width again
            if not(same or short or wide): continue
            hc=np.median([L[k]['h'] for k in c[-6:] if L[k]['k']>8] or [l['h']])
            if l['k']>12 and not 1/JUMP<l['h']/hc<JUMP: continue
            if len(c)>3 and p[2]<ref[1]-2.2*xh and p[2]-p[0]<.45*(ref[1]-ref[0]) and q['k']>1: continue      # (a word standing alone under a column, the next page's first: the text ends)
            sc=abs(gap)+abs(b[0]-ref[0])*.2+abs(b[2]-ref[1])*.2
            if best is None or sc<best[0]: best=(sc,c)
        if best: best[1].append(i)
        else: op.append([i])
        k=[]
        for c in op: (k if b[1]-L[c[-1]]['box'][3]<2.5*xh else done).append(c)
        op=k
    return done+op
PIT=1.05
def pitch(L,b):
    """The rows' distance in a stretch of a box (0: too few rows to say): worn ink does not change it, as it does the letters' height"""
    y=[(L[i]['box'][1]+L[i]['box'][3])/2 for i in b if L[i]['k']>12]; d=[v-u for u,v in zip(y,y[1:]) if v-u>4]
    if len(d)<3: return 0
    m=float(np.median(d)); d=[v for v in d if .75*m<v<1.25*m]; return float(np.mean(d)) if len(d)>=3 else 0
def same_rows(L,a,b,bigger):
    """True: the rows stand alike in both, so another letter height there is only the ink.  bigger: b's letters are the taller"""
    p,q=pitch(L,a),pitch(L,b)
    return bool(p and q and (q/p if bigger else p/q)<PIT)
def part(L,b):
    """A box parted where the letters change size and stay so (one line's height is no sign: worn ink)"""
    h=np.array([L[i]['h'] for i in b]); k=np.array([min(L[i]['k'],60)+.1 for i in b]); n=len(b); best=None
    for c in range(1,n):
        a0,b1=max(0,c-8),min(n,c+8); A,B=h[a0:c],h[c:b1]; wa,wb=k[a0:c],k[c:b1]
        if wa.sum()<35 or wb.sum()<35: continue
        ma,mb=np.average(A,weights=wa),np.average(B,weights=wb); q=max(ma/mb,mb/ma); sd=np.sqrt((((A-ma)**2*wa).sum()+((B-mb)**2*wb).sum())/(wa.sum()+wb.sum()))
        need=STEP if min(len(A),len(B))>=3 else STEP+.07
        if q>need and abs(ma-mb)>1.6*sd and not same_rows(L,b[max(0,c-12):c],b[c:c+12],mb>ma) and (best is None or abs(ma-mb)/(sd+.3)>best[0]): best=(abs(ma-mb)/(sd+.3),c)
    return part(L,b[:best[1]])+part(L,b[best[1]:]) if best else [b]
GAP=1.5; SIZE=1.12; LSIZE=1.24; JUMP=1.42; STEP=1.13
def flow(r,L,B):
    """Part 4 of the rule: box after box of one text.  A box runs on into the one under it if its last line is full (no white after it) and the letters are the same size."""
    I=[]; ha=lambda z: float(np.average([L[i]['h'] for i in z],weights=[L[i]['k']+.1 for i in z]))
    for b in B:
        q=np.array([L[i]['box'] for i in b],float); xs=[L[i]['x'] for i in b if L[i]['box'][2]-L[i]['box'][0]>4*r.xh] or [L[i]['x'] for i in b]
        x0,x1=np.median(q[:,0]),np.median(q[:,2]); l=q[-1]; w=x1-x0
        I.append({'x0':q[:,0].min(),'x1':q[:,2].max(),'y0':q[0,1],'y1':q[-1,3],'top':q[0],'end':l,'n':len(b),'b':b,'h1':ha(b[:8]),'h2':ha(b[-8:]),'k':sum(L[i]['k'] for i in b),'over':len(b)>2 and l[2]<x1-2.2*r.xh and l[2]-l[0]<.45*w,'h':float(np.average([L[i]['h'] for i in b],weights=[L[i]['k']+.1 for i in b])),'t':float(np.average([L[i]['t'] for i in b],weights=[L[i]['k']+.1 for i in b])),'p':float(np.median(np.diff(q[:,3]))) if len(b)>3 else 0,'x':float(np.median(xs)),'full':l[0]<=min(x0,q[:,0].min()+1.2*r.xh)+1.*r.xh and l[2]>=x1-1.2*r.xh if len(b)>1 else True})
    n=len(B); best={}
    for a in range(n):
        A=I[a]; C=[]
        for b in range(n):
            if a==b: continue
            Q=I[b]; gap=Q['top'][1]-A['end'][3]
            if not -.9*A['x']<gap<GAP*A['x']: continue
            o=min(A['end'][2],Q['top'][2])-max(A['end'][0],Q['top'][0]); m=min(A['end'][2]-A['end'][0],Q['top'][2]-Q['top'][0])
            if o<.5*m or o<3*r.xh: continue
            m=min(A['k'],Q['k']); z=STEP if m>150 else (STEP+.05 if m>70 else (LSIZE if m>18 else 9))
            if not 1/z<Q['h1']/A['h2']<z and not same_rows(L,A['b'][-12:],Q['b'][:12],Q['h1']>A['h2']): continue
            if A['over']: continue
            same=abs(Q['x0']-A['x0'])<1.5*r.xh and abs(Q['x1']-A['x1'])<1.5*r.xh
            step=abs(Q['x0']-A['end'][0])<1.5*r.xh and abs(Q['x1']-A['end'][2])<1.5*r.xh       # (the last line has the next box's width already)
            if not(A['full'] or same or step): continue
            C.append((o/max(A['end'][2]-A['end'][0],Q['top'][2]-Q['top'][0]),b))
        if C: best[a]=max(C)
    into={}
    for a,(v,b) in best.items():
        if b not in into or v>into[b][0]: into[b]=(v,a)
    nxt={a:b for b,(v,a) in into.items()}; out=[]; st=[b for b in range(n) if b not in into]
    for s0 in st:
        c=list(B[s0]); k=s0
        while k in nxt: k=nxt[k]; c+=B[k]
        out.append(c)
    return out
def find(g):
    """-> (r, lines, blocks): each block is its pieces in reading order, each piece the numbers of its lines"""
    r=analyse(g); L=lines(r); size(r,L)
    if not L: return r,[],[]
    slots(r,L); B=[q for b in boxes(r,L) for q in part(L,b)]; at={q[0]:tuple(q) for q in B}; out=[]
    for c in flow(r,L,B):
        v=[]; i=0
        while i<len(c): v.append(list(at[c[i]])); i+=len(v[-1])
        out.append(v)
    return r,L,out
