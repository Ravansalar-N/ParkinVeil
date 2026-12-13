"""eval13.py VARIANT FOLD RANGE CKPT [anti keep]  -> pred/<VARIANT>/<clip>.npz (same target $TARGET (default ronaldo.jpg) for everything)"""
from common import *
var,fold,rng,ck=sys.argv[1:5]; beta=float(sys.argv[5]) if len(sys.argv)>5 else 0.; keep=int(sys.argv[6]) if len(sys.argv)>6 else 0
od=f'{N}/pred/{var}'; os.makedirs(od,exist_ok=True); os.makedirs(N+'/lm',exist_ok=True)
folds=range(1,6) if fold=='all' else [int(fold)]
todo=[(f,n) for f in folds for (_,n,_) in clips(f) if not done(f'{od}/{n}.npz')]
if not todo: print('nothing to do',var,fold); sys.exit()
m,app=build(); sess=w600(); lm=app.models['landmark_2d_106']
c,_=app.get(cv2.imread(R+'/id_imgs/'+TGT),224); t=arc(m,T(c[0])[None].cuda()); last=None
class D(dict): __getattr__=dict.get
def landmarks(U,K):
    k=K.mean(0); c=(k.min(0)+k.max(0))/2; s=(k.max(0)-k.min(0)).max()*1.35*.95
    return np.array([lm.get(u,D(bbox=np.array([c[0]-s,c[1]-s,c[0]+s,c[1]+s]))) for u in U])
def geo(L):
    le,re,lb,rb,mo=L[:,33:43],L[:,87:97],L[:,43:52],L[:,97:106],L[:,52:72]; iod=np.linalg.norm(le.mean(1)-re.mean(1),axis=1).mean()
    ext=lambda p,a:p[:,:,a].max(1)-p[:,:,a].min(1)
    return np.stack([ext(le,1),ext(re,1),ext(mo,1),ext(mo,0),(le.mean(1)-lb.mean(1))[:,1],(re.mean(1)-rb.mean(1))[:,1]],1)/iod
def redetect(u,k0):
    _,k=app.det_model.detect(cv2.copyMakeBorder(u,56,56,56,56,cv2.BORDER_REPLICATE),max_num=1,metric='default'); return k0 if k is None or len(k)==0 else k[0]-56
def mask(L):
    M=np.zeros((len(L),224,224),np.float32)
    for i,l in enumerate(L):
        for a,b in [(33,43),(87,97),(52,72)]: cv2.fillConvexPoly(M[i],cv2.convexHull(l[a:b].astype(np.float32)).astype(np.int32),1)
        M[i]=cv2.GaussianBlur(cv2.dilate(M[i],np.ones((7,7))),(9,9),0)
    return torch.from_numpy(M)[:,None].cuda()
for f,n in todo:
    p=ck.format(f=f)
    if p!=last: m.netG.load_state_dict(torch.load(p,map_location='cuda')); m.netG.eval(); last=p
    z=np.load(f'{S}/cache/{n}.npz'); X=z['X'];K=z['K']; lp=f'{N}/lm/{n}.npy'
    if not done(lp): np.save(lp,np.load(f'{N13}/lm/{n}.npy') if done(f'{N13}/lm/{n}.npy') else landmarks(X,K))
    L=np.load(lp); x=torch.stack([T(a) for a in X]).cuda(); src=F.normalize(torch.from_numpy(z['arc'].mean(0))[None].cuda(),dim=1); lat=F.normalize(t-beta*src,dim=1)
    with torch.no_grad():
        fk=torch.cat([m.netG(b if rng=='01' else b*2-1,lat.expand(len(b),-1)) for b in x.split(32)]).clamp(0,1)
        if keep: k=mask(L); fk=k*x+(1-k)*fk
        a=torch.cat([au(m,b) for b in fk.split(32)]).cpu().numpy(); e=torch.cat([arc(m,b) for b in fk.split(32)]).cpu().numpy()
    U=(fk*255).round().byte().permute(0,2,3,1).cpu().numpy()[...,::-1].copy(); i=np.arange(0,len(U),4)
    e6=emb600(sess,U[i],np.array([redetect(U[j],K[j]) for j in i]))
    np.savez(f'{od}/{n}.tmp.npz',au=a,geo=geo(landmarks(U,K)),geo_real=geo(L),arc=e[:50].mean(0),w6=e6[:12].mean(0)); os.replace(f'{od}/{n}.tmp.npz',f'{od}/{n}.npz')
print('eval done',var,fold,len(todo),flush=True)
