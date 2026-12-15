import os,sys,glob,json,csv,cv2,numpy as np,torch,torch.nn.functional as F
# PATH TO CONFIGURE: repository root; see README Evaluation setup.
R=os.environ.get('PROJECT_ROOT', '/home/fatemeh/PD-face/PD_Face_Avatar/PD_preserved_deidentification');
# PATH TO CONFIGURE: evaluation workspace; use the same W in analysis15.py and clf15.py.
W=os.environ.get('EVAL_WORKSPACE', '/home/fatemeh/PD-face/PD_Face_Avatar/PD_preserved_deidentification/YT_ws');
S=W+'/step12'; N=W+'/step15_paper'; TGT=os.environ.get('TARGET','ronaldo.jpg'); N13=W+'/step13_5x5'
# Legacy path; unused by cache.py and eval13.py.
A='/media/ExtHDD/atefeh-data/pd_deid_assets/ckpts'
os.chdir(R); sys.path.insert(0,R)
def build():
    argv=sys.argv; sys.argv=['x','--phase','test','--load_pretrain',R+'/checkpoints/people','--which_epoch','latest','--checkpoints_dir','/var/tmp/atefehir_step12','--run_name','x']
    from options.train_options import TrainOptions
    from models.models import create_model
    from insightface_func.face_detect_crop_single import Face_detect_crop
    import onnxruntime as ort; ort.set_default_logger_severity(4)
    opt=TrainOptions().parse(save=False); m=create_model(opt); m.eval()
    app=Face_detect_crop(name='buffalo_l',root='./insightface_func/models'); app.prepare(ctx_id=0,det_thresh=.6,det_size=(256,256),mode='None')
    sys.argv=argv
    for p in m.parameters(): p.requires_grad_(False)
    return m,app
T=lambda a: torch.from_numpy(a[...,::-1].copy()).permute(2,0,1).float().div(255)   # BGR uint8 -> RGB [0,1]
ARC=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]],np.float32)
def w600():
    import onnxruntime as ort
    return ort.InferenceSession('./insightface_func/models/buffalo_l/w600k_r50.onnx',providers=['CUDAExecutionProvider','CPUExecutionProvider'])
def emb600(sess,bgr,k5):
    """bgr: list of uint8 224 crops, k5: 5 landmarks in crop coordinates. Standard ArcFace 112 alignment."""
    from skimage import transform as tr
    o=[]
    for c,k in zip(bgr,k5):
        t=tr.SimilarityTransform(); t.estimate(k,ARC); w=cv2.warpAffine(c,t.params[:2],(112,112))
        o.append((w[...,::-1].astype(np.float32).transpose(2,0,1)-127.5)/127.5)
    e=sess.run(None,{sess.get_inputs()[0].name:np.stack(o)})[0]
    return e/np.linalg.norm(e,axis=1,keepdims=True)
@torch.no_grad()
def arc(m,x):
    x=m.spNorm(F.interpolate(x,size=(112,112))); return F.normalize(m.netArc(x),dim=1)
@torch.no_grad()
def au(m,x): return m.netAU(m.spNorm(x))[:,:25]
def clips(fold=None):
    o=[]
    for f in ([fold] if fold else range(1,6)):
        for p in sorted(glob.glob(f'{W}/video_samples/fold{f}/*.mp4')): o.append((f,os.path.basename(p)[:-4],p))
    return o
def done(p): return os.path.exists(p)
