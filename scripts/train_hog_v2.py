"""Train/validation-only V2 search. This script never accesses the test archive."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, sys, time, warnings, zipfile, platform
import cv2, joblib, numpy as np, pandas as pd, sklearn, skimage
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hog_v2 import CLASSES, features, digest

HERE=Path(__file__).resolve().parents[1]
DATA=HERE/'data/aslhg_padded_close_v2'
OUT=HERE/'results/hog_v2'; CACHE=HERE/'.hog_cache/v2'
REPO=HERE
TRAIN_ZIP=None; ORIGINAL_ZIP=None
REFERENCE=HERE/'results/hog_svm_tuned/model.joblib'
def configure(args):
    global DATA, OUT, CACHE, TRAIN_ZIP, ORIGINAL_ZIP, REFERENCE
    DATA=args.data.resolve();OUT=args.output.resolve();CACHE=OUT/'cache'
    TRAIN_ZIP=args.train_zip.resolve();ORIGINAL_ZIP=args.original_zip.resolve()
    REFERENCE=args.reference.resolve()

TRAIN_PEOPLE={'P1','P3','P5','P6','P7','P10'};VAL_PEOPLE={'P8','P9'}
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def metric(y,p):
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=CLASSES,average='macro',zero_division=0)),n=len(y))
def read_frame(split):
    f=pd.read_csv(DATA/'splits'/f'{split}.csv',keep_default_na=False)
    n=3120 if split=='train' else 1040;people=TRAIN_PEOPLE if split=='train' else VAL_PEOPLE
    assert len(f)==n and set(f.participant)==people and set(f.split)=={split}
    assert f.label.value_counts().to_dict()=={c:n//26 for c in CLASSES}
    assert f.path.is_unique and f.source_sha256.is_unique and f.image_sha256.is_unique
    assert set(f.crop_policy)=={'padded_close_5pct_v1'}
    assert all(f.class_id==f.label.map({c:i for i,c in enumerate(CLASSES)}))
    paths=[]
    for r in f.itertuples():
        p=(DATA/r.path).resolve();assert p.is_relative_to((DATA/'images'/split).resolve())
        assert p.parent.name==r.label and r.participant in p.name
        paths.append(p)
    def audit(p):
        image=cv2.imread(str(p));assert image is not None and image.shape==(300,300,3)
        return digest(p)
    with ThreadPoolExecutor(max_workers=4) as pool:hashes=list(pool.map(audit,paths))
    assert hashes==f.image_sha256.tolist()
    f['abs_path']=[str(p) for p in paths]
    return f
def augment(im,i):
    # Exactly one deterministic extra view per source; never mirror or change labels.
    angle=[-7,7,0,0,0,0][i%6];scale=[1,1,.92,1.08,1,1][i%6]
    m=cv2.getRotationMatrix2D((150,150),angle,scale)
    if i%6==4:m[:,2]+=[9,0]
    if i%6==5:m[:,2]+=[0,-9]
    return cv2.warpAffine(im,m,(300,300),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
def extract(frame,spec,augmentation=False):
    key=__import__('hashlib').sha256(json.dumps(dict(hashes=frame.image_sha256.tolist(),spec=spec,augmentation=augmentation),sort_keys=True).encode()).hexdigest()
    path=CACHE/f'{key}.npy'
    if path.is_file():return np.load(path,allow_pickle=False)
    def one(pair):
        i,p=pair;im=cv2.imread(p)
        return features(augment(im,i) if augmentation else im,spec)
    with ThreadPoolExecutor(max_workers=4) as pool:x=np.stack(list(pool.map(one,enumerate(frame.abs_path))))
    CACHE.mkdir(exist_ok=True);np.save(path,x,allow_pickle=False);return x

def main():
    assert not (OUT/'FROZEN.json').exists(),'Model already frozen: do not tune after test release'
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True)
    frames={s:read_frame(s) for s in ['train','val']}
    assert set(frames['train'].source_sha256).isdisjoint(frames['val'].source_sha256)
    assert set(frames['train'].image_sha256).isdisjoint(frames['val'].image_sha256)
    assert not ((frames['train'].participant.isin(['P5','P6']))&frames['train'].label.isin(['I','V'])).any()
    save(OUT/'data_audit.json',dict(counts={s:len(f) for s,f in frames.items()},people={s:sorted(set(f.participant)) for s,f in frames.items()},
          image_hashes_verified=True,source_and_image_hashes_unique_and_disjoint=True,all_images_300_square=True,
          omitted_P5_P6_I_V_verified=True,test_archive_opened=False))
    specs=[dict(name='hog64_b3',size=64,cell=8,block=3),dict(name='hog64_b2',size=64,cell=8,block=2),
           dict(name='hog96_c12',size=96,cell=12,block=3),dict(name='hog96_c8',size=96,cell=8,block=2)]
    protocol=dict(seed=467,selection='validation macro-F1; accuracy tie-break; then first declared candidate',
        train_people=sorted(TRAIN_PEOPLE),validation_people=sorted(VAL_PEOPLE),reserved_test_people=['P2','P4'],
        stages=['HOG geometry at RBF C10 gamma scale','C=[.1,1,10,100], gamma multipliers [.25,1,4] at selected geometry',
                'sqrt and CLAHE preprocessing at selected settings','training-only standard scaling',
                'one additional deterministic affine augmentation per external training source',
                'mix 52 original-training examples per letter, external sample weights 1 or 3'],
        geometry_candidates=specs,fit='training only; validation never refitted into final artifact',
        no_test_access=True,crop_policy='padded_close_5pct_v1',
        train_zip_sha256=digest(TRAIN_ZIP),
        csv_sha256={s:digest(DATA/'splits'/f'{s}.csv') for s in frames},
        env=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,skimage=skimage.__version__,cv2=cv2.__version__))
    save(OUT/'protocol.json',protocol)
    y=frames['train'].label.to_numpy();yv=frames['val'].label.to_numpy()
    trials=[]; best=None;best_model=None;best_config=None; matrices={};seen={}
    def arrays(spec):
        k=json.dumps(spec,sort_keys=True)
        if k not in matrices:matrices[k]=(extract(frames['train'],spec),extract(frames['val'],spec))
        return matrices[k]
    def run(spec,C=10,gmult=1.,scaled=False,aug=False,original=None,weight=1.,stage='geometry',frozen=None):
        nonlocal best,best_model,best_config
        config=dict(spec=spec,C=C,gamma_multiplier=gmult,scaled=scaled,augmentation=aug,original_mix=original is not None,external_weight=weight,reference=frozen)
        k=json.dumps(config,sort_keys=True)
        if k in seen:return seen[k]
        started=time.perf_counter();a,b=arrays(spec)
        if frozen:
            artifact=joblib.load(frozen);model=artifact['model'] if isinstance(artifact,dict) else artifact
        else:
            labels=y.copy();weights=np.full(len(a),weight,dtype=float)
            if aug:
                a=np.concatenate([a,extract(frames['train'],spec,True)]);labels=np.concatenate([labels,y]);weights=np.concatenate([weights,weights])
            if original is not None:
                oldx,oldy=original;a=np.concatenate([a,oldx]);labels=np.concatenate([labels,oldy]);weights=np.concatenate([weights,np.ones(len(oldy))])
            transform=StandardScaler() if scaled else None
            with threadpool_limits(limits=2):
                af=transform.fit_transform(a) if transform else a
                gamma=gmult/(af.shape[1]*af.var())
                svm=SVC(C=C,kernel='rbf',gamma=float(gamma),break_ties=True,decision_function_shape='ovr',cache_size=768,random_state=467)
                svm.fit(af,labels,sample_weight=weights)
            steps=([('scale',transform)] if transform else [])+[('svm',svm)]
            model=Pipeline(steps)
        with threadpool_limits(limits=2):pred=model.predict(b)
        m=metric(yv,pred);row=dict(trial=len(trials),stage=stage,config=config,**m,seconds=time.perf_counter()-started,
            by_participant={p:metric(yv[(frames['val'].participant==p).to_numpy()],pred[(frames['val'].participant==p).to_numpy()]) for p in ['P8','P9']})
        trials.append(row);seen[k]=row
        pd.DataFrame(dict(path=frames['val'].path,true=yv,pred=pred,participant=frames['val'].participant)).to_csv(OUT/f'validation_trial_{row["trial"]:02}.csv',index=False)
        save(OUT/'validation_search.json',trials)
        if best is None or (m['macro_f1'],m['accuracy'])>(best['macro_f1'],best['accuracy']):
            best=row;best_model=model;best_config=config
            joblib.dump(dict(model=model,image_spec=spec,classes=CLASSES,config=config),OUT/'best_checkpoint.joblib',compress=3)
            save(OUT/'best_so_far.json',best)
        print(f"TRIAL {row['trial']:02} {stage} {spec['name']} C={C} g={gmult} scale={scaled} aug={aug} mix={original is not None} accuracy={m['accuracy']:.4%} F1={m['macro_f1']:.4f} seconds={row['seconds']:.1f}",flush=True)
        return row
    # Include the frozen current model as a baseline and eligible fallback.
    run(specs[0],C=1,stage='reference',frozen=str(REFERENCE))
    for spec in specs:run(spec)
    geometry=best_config['spec'].copy()
    for C in [.1,1,10,100]:
        for gamma in [.25,1.,4.]:run(geometry,C,gamma,stage='svm_grid')
    chosen=best_config.copy()
    for key in ['sqrt','clahe']:
        spec={**chosen['spec'],key:True,'name':chosen['spec']['name']+'_'+key}
        run(spec,chosen['C'],chosen['gamma_multiplier'],stage='preprocessing')
    chosen=best_config.copy()
    run(chosen['spec'],chosen['C'],chosen['gamma_multiplier'],scaled=True,stage='scaling')
    chosen=best_config.copy()
    run(chosen['spec'],chosen['C'],chosen['gamma_multiplier'],scaled=chosen['scaled'],aug=True,stage='augmentation')
    # Original image selection uses only the original training CSV, never its validation/test rows.
    original=pd.read_csv(REPO/'data/splits/train.csv')
    old_protocol=json.loads((REPO/'results/hog_svm_tuned/protocol.json').read_text())
    assert digest(REPO/'data/splits/train.csv')==old_protocol['split_sha256']['train']
    original=original.loc[~original.path.isin(old_protocol['audit']['removed_train_paths'])]
    original=original.groupby('label',group_keys=False).sample(n=52,random_state=467).reset_index(drop=True)
    original.to_csv(OUT/'original_training_subset.csv',index=False)
    chosen=best_config.copy();spec=chosen['spec']
    zpath=ORIGINAL_ZIP
    with zipfile.ZipFile(zpath) as z:
        lookup={n.split('/')[-2]+'/'+n.split('/')[-1]:n for n in z.namelist() if n.lower().endswith(('.jpg','.png','.jpeg'))}
        oldimages=[]
        for r in original.itertuples():
            name=r.label+'/'+Path(r.path).name
            im=cv2.imdecode(np.frombuffer(z.read(lookup[name]),np.uint8),cv2.IMREAD_COLOR);assert im is not None
            oldimages.append(im)
    oldx=np.stack([features(im,spec) for im in oldimages]);oldy=original.label.to_numpy()
    for w in [1.,3.]:run(spec,chosen['C'],chosen['gamma_multiplier'],scaled=chosen['scaled'],aug=chosen['augmentation'],original=(oldx,oldy),weight=w,stage='original_mix')
    # Choice and fitted artifact are frozen BEFORE release of the test archive.
    artifact=dict(model=best_model,image_spec=best_config['spec'],classes=CLASSES,config=best_config,
        protocol=protocol,selected_validation=best,required_input='padded_close_5pct_v1')
    joblib.dump(artifact,OUT/'model.joblib',compress=3)
    save(OUT/'selected.json',best)
    receipt=dict(model_sha256=digest(OUT/'model.joblib'),selection=best,train_csv_sha256=protocol['csv_sha256']['train'],
        val_csv_sha256=protocol['csv_sha256']['val'],test_archive_opened=False,utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())
    save(OUT/'FROZEN.json',receipt)
    print('FROZEN',json.dumps(receipt),flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=DATA)
    ap.add_argument('--output',type=Path,default=OUT)
    ap.add_argument('--train-zip',type=Path,required=True)
    ap.add_argument('--original-zip',type=Path,required=True)
    ap.add_argument('--reference',type=Path,default=REFERENCE)
    args=ap.parse_args();configure(args);main()

