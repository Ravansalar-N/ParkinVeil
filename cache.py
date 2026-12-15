"""Cache aligned crops + reference AUs/embeddings of every real clip (same decode path as evaluation)."""
from common import *
m,app=build(); sess=w600(); os.makedirs(S+'/cache',exist_ok=True)
from insightface_func.utils import face_align_ffhqandnewarc as fa
C=clips()
limit = next ( (int(arg) for arg in sys.argv[1:] if arg.isdigit()), None)
if limit is not None: C=C[:limit]
def crop_all(p):
    cap=cv2.VideoCapture(p); X=[];X1=[];K=[];miss=0
    while True:
        ok,f=cap.read()
        if not ok: break
        _,k=app.det_model.detect(f,max_num=0,metric='default')
        if k is None or len(k)==0:
            miss+=1
            if not X: continue
            X.append(X[-1]);X1.append(X1[-1]);K.append(K[-1]);continue
        M,_=fa.estimate_norm(k[0],224,mode='None'); M1=M.copy(); M1[:,2]+=1
        X.append(cv2.warpAffine(f,M,(224,224),borderValue=0.0)); X1.append(cv2.warpAffine(f,M1,(224,224),borderValue=0.0))
        K.append((M@np.c_[k[0],np.ones(5)].T).T.astype(np.float32))
    return np.stack(X),np.stack(X1),np.stack(K),miss
def feats(X):
    t=torch.stack([T(a) for a in X]); a=[];e=[]
    for s in range(0,len(t),32):
        b=t[s:s+32].cuda(); a.append(au(m,b).cpu().numpy()); e.append(arc(m,b).cpu().numpy())
    return np.concatenate(a),np.concatenate(e)
for n,(f,name,p) in enumerate(C):
    out=f'{S}/cache/{name}.npz'
    if done(out): continue
    X,X1,K,miss=crop_all(p); a,e=feats(X); a1,_=feats(X1); i=np.arange(0,len(X),4)
    np.savez(out+'.tmp.npz',X=X,K=K,au=a,au_shift=a1,arc=e,w6=emb600(sess,X[i],K[i]),miss=miss); os.replace(out+'.tmp.npz',out)
    # if n%20==0: 
    print('cache',n,len(C),flush=True)
# second visits: only embeddings are kept, no video is copied
out=S+'/second_visits.npz'
if '--second-visits' in sys.argv and not done(out):
    drop=list(csv.DictReader(open(W+'/name_map_dropped.csv'))); keep={r['camera_id']:r['name'] for r in csv.DictReader(open(W+'/name_map.csv'))}
    # PATH TO CONFIGURE: root of the second-visit videos; see README Evaluation setup.
    root='/mnt/TeamShare/H18-03548_CAMERA/Data/FaceAvatar/videos'; N=[];E=[];E6=[]
    for r in drop:
        if r['camera_id'] not in keep or r['readable']!='True': continue
        v=glob.glob(root+'/**/'+os.path.basename(r['camera_video']),recursive=True)
        if not v: continue
        cap=cv2.VideoCapture(v[0]); tot=int(cap.get(7)); X=[];K=[]
        for j in np.linspace(0,tot-2,40).astype(int):
            cap.set(1,j); ok,fr=cap.read()
            if not ok: continue
            _,k=app.det_model.detect(fr,max_num=0,metric='default')
            if k is None or len(k)==0: continue
            M,_=fa.estimate_norm(k[0],224,mode='None'); X.append(cv2.warpAffine(fr,M,(224,224))); K.append((M@np.c_[k[0],np.ones(5)].T).T.astype(np.float32))
        if len(X)<10: continue
        _,e=feats(np.stack(X)); N.append(keep[r['camera_id']]); E.append(e.mean(0)); E6.append(emb600(sess,X,K).mean(0))
    np.savez(out,name=np.array(N),arc=np.array(E),w6=np.array(E6)); print('second visits',len(N))
print('cache done',flush=True)
