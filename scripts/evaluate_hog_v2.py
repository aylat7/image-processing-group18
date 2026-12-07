"""Release the reserved archive only after FROZEN.json; no fitting occurs here."""
from pathlib import Path
import argparse,json,time,zipfile
from concurrent.futures import ThreadPoolExecutor
import cv2,joblib,numpy as np,pandas as pd
from sklearn.metrics import classification_report,confusion_matrix
from threadpoolctl import threadpool_limits
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hog_v2 import CLASSES,features,digest,predict
from train_hog_v2 import metric,save

HERE=Path(__file__).resolve().parents[1];OUT=HERE/'results/hog_v2';REPO=HERE
def metrics(frame,pred):
    result=metric(frame.label,pred)
    static=~frame.label.isin(['J','Z']).to_numpy()
    # Use only 24 labels when reporting the static-only macro average.
    def manual(y,p,letters):
        f1=[]
        for c in letters:
            tp=int(((y==c)&(p==c)).sum());den=int((y==c).sum()+(p==c).sum())
            f1.append(2*tp/den if den else 0.)
        return dict(accuracy=float((y==p).mean()),macro_f1=float(np.mean(f1)),n=len(y))
    y=frame.label.to_numpy()
    checked=manual(y,pred,CLASSES)
    assert abs(checked['accuracy']-result['accuracy'])<1e-12 and abs(checked['macro_f1']-result['macro_f1'])<1e-12
    result['static24']=manual(y[static],pred[static],[c for c in CLASSES if c not in ['J','Z']])
    result['held_JZ']=manual(y[~static],pred[~static],['J','Z'])
    result['by_participant']={p:manual(y[(frame.participant==p).to_numpy()],pred[(frame.participant==p).to_numpy()],CLASSES) for p in sorted(frame.participant.unique())}
    result['correct']=int((y==pred).sum())
    return result
def save_eval(frame,model,spec,out):
    out.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:x=np.stack(list(pool.map(lambda p:features(cv2.imread(str(p)),spec),frame.abs_path)))
    with threadpool_limits(limits=2):
        p=model.predict(x);m=model.decision_function(x)
    rank=np.argsort(-m,axis=1);cols=np.asarray(model.classes_)
    assert list(cols)==CLASSES and p.tolist()==cols[rank[:,0]].tolist()
    result=frame[['path','label','participant','source_sha256']].rename(columns={'label':'true'}).copy()
    result['pred']=p;result['top3']=[' '.join(cols[r[:3]]) for r in rank]
    result.to_csv(out/'predictions.csv',index=False)
    report=classification_report(frame.label,p,labels=CLASSES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(out/'per_letter.csv')
    cm=confusion_matrix(frame.label,p,labels=CLASSES)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/'confusion_matrix.csv')
    summary=metrics(frame,p);save(out/'metrics.json',summary)
    # Match every batch prediction against an independent single-row decision call.
    with threadpool_limits(limits=2):
        assert all(str(model.predict(x[i:i+1])[0])==p[i] for i in range(len(x)))
    return summary,p,m,cm
def main():
    global OUT
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--test-zip',required=True,type=Path)
    ap.add_argument('--data',type=Path,default=HERE/'data/aslhg_padded_close_v2')
    ap.add_argument('--output',type=Path,default=OUT)
    ap.add_argument('--reference',type=Path,default=HERE/'results/hog_svm_tuned/model.joblib')
    ap.add_argument('--pilot-model',type=Path,required=True)
    ap.add_argument('--original-zip',type=Path,required=True)
    args=ap.parse_args();OUT=args.output.resolve()
    freeze=json.loads((OUT/'FROZEN.json').read_text())
    assert digest(OUT/'model.joblib')==freeze['model_sha256'],'Frozen model changed'
    assert not (OUT/'TEST_RELEASED.json').exists(),'Test already released: do not repeat selection'
    data=args.data.resolve()
    frames={s:pd.read_csv(data/'splits'/f'{s}.csv',keep_default_na=False) for s in ['train','val']}
    for s in frames:assert digest(data/'splits'/f'{s}.csv')==freeze[f'{s}_csv_sha256']
    release=dict(utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
                 test_zip_sha256=digest(args.test_zip),frozen_model_sha256=freeze['model_sha256'])
    save(OUT/'TEST_RELEASED.json',release)
    target=OUT/'reserved_input';target.mkdir(exist_ok=True)
    with zipfile.ZipFile(args.test_zip) as z:
        assert all((target/n).resolve().is_relative_to(target.resolve()) for n in z.namelist())
        z.extractall(target)
    csvs=list(target.rglob('splits/test.csv'));assert len(csvs)==1
    root=csvs[0].parent.parent;frame=pd.read_csv(csvs[0],keep_default_na=False)
    assert len(frame)==1040 and set(frame.participant)=={'P2','P4'} and set(frame.split)=={'test'}
    assert frame.label.value_counts().to_dict()=={c:40 for c in CLASSES}
    assert frame.source_sha256.is_unique and frame.image_sha256.is_unique and frame.path.is_unique
    assert all(frame.class_id==frame.label.map({c:i for i,c in enumerate(CLASSES)}))
    assert all(frame.evaluation_group==np.where(frame.label.isin(['J','Z']),'held_pose_J_Z','static_24'))
    assert set(frame.crop_policy)=={'padded_close_5pct_v1'}
    for s,f in frames.items():
        assert set(frame.source_sha256).isdisjoint(f.source_sha256) and set(frame.image_sha256).isdisjoint(f.image_sha256)
        assert set(frame.participant).isdisjoint(f.participant)
    old=pd.read_csv(REPO/'results/external_dataset/labels.csv',keep_default_na=False)
    assert set(frame.source_sha256).isdisjoint(old.sha256),'Test source appeared in earlier external evaluation'
    paths=[]
    for row in frame.itertuples():
        path=(root/row.path).resolve();assert path.is_relative_to((root/'images/test').resolve())
        im=cv2.imread(str(path));assert im is not None and im.shape==(300,300,3)
        assert digest(path)==row.image_sha256 and path.parent.name==row.label
        paths.append(str(path))
    frame['abs_path']=paths
    save(OUT/'test_audit.json',dict(n=1040,people=['P2','P4'],image_hashes_and_dimensions_verified=True,
        person_and_source_and_output_hash_disjoint=True,no_source_overlap_with_earlier_1300_candidates=True,all_26_letters_40_each=True))
    artifacts={'original_linear':REPO/'models/hog_svm.joblib','original_tuned_rbf':args.reference,
               'pilot_adapted_rbf':args.pilot_model,'v2_selected':OUT/'model.joblib'}
    comparisons={};new_details=None
    for name,path in artifacts.items():
        a=joblib.load(path);model=a['model'] if isinstance(a,dict) else a
        if name=='v2_selected':spec=a['image_spec']
        else:
            params=a.get('hog_params') if isinstance(a,dict) else None
            params=params or dict(pixels_per_cell=(8,8),cells_per_block=(2,2))
            spec=dict(size=64,cell=params['pixels_per_cell'][0],block=params['cells_per_block'][0])
        m,p,margin,cm=save_eval(frame,model,spec,OUT/'reserved_test'/name)
        comparisons[name]=m
        print('TEST',name,json.dumps(m),flush=True)
        if name=='v2_selected':new_details=(p,margin,cm)
    save(OUT/'test_comparison.json',comparisons)
    # Original public validation is a regression check, never a selection signal.
    public=pd.read_csv(REPO/'data/splits/val.csv')
    selected=joblib.load(OUT/'model.joblib');spec=selected['image_spec']
    with zipfile.ZipFile(args.original_zip) as z:
        lookup={n.split('/')[-2]+'/'+n.split('/')[-1]:n for n in z.namelist() if n.lower().endswith(('.jpg','.png','.jpeg'))}
        images=[cv2.imdecode(np.frombuffer(z.read(lookup[r.label+'/'+Path(r.path).name]),np.uint8),cv2.IMREAD_COLOR) for r in public.itertuples()]
    with ThreadPoolExecutor(max_workers=4) as pool:x=np.stack(list(pool.map(lambda im:features(im,spec),images)))
    with threadpool_limits(limits=2):p=selected['model'].predict(x)
    save(OUT/'original_validation_regression.json',metric(public.label,p))
    pd.DataFrame(dict(path=public.path,true=public.label,pred=p)).to_csv(OUT/'original_validation_predictions.csv',index=False)
    # The portable image-level interface must agree on actual reserved images.
    for i in np.linspace(0,1039,26,dtype=int):assert predict(frame.abs_path.iloc[i],OUT/'model.joblib')['letter']==new_details[0][i]
    sys=__import__('sys');sys.path.insert(0,str(REPO));from scripts.hog_svm import plot_results
    gap=np.sort(new_details[1],axis=1)[:,-1]-np.sort(new_details[1],axis=1)[:,-2]
    plot_results(frame,new_details[0],gap,new_details[2],OUT/'reserved_test/v2_selected')
    timings={}
    samples=np.random.default_rng(467).choice(len(frame),100,replace=False)
    sample_images=[cv2.imread(frame.abs_path.iloc[i]) for i in samples]
    for name in ['original_tuned_rbf','v2_selected']:
        a=joblib.load(artifacts[name]);spec=a['image_spec'] if name=='v2_selected' else dict(size=64,cell=8,block=3)
        with threadpool_limits(limits=1):
            for _ in range(3):a['model'].predict(features(sample_images[0],spec)[None])
            ms=[]
            for im in sample_images:
                start=time.perf_counter();a['model'].predict(features(im,spec)[None]);ms.append((time.perf_counter()-start)*1000)
        timings[name]=dict(n=100,threads=1,disk_decode_included=False,preprocessing_included=True,mean_ms=float(np.mean(ms)),median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)))
    save(OUT/'timing.json',timings)
    assert digest(OUT/'model.joblib')==freeze['model_sha256']
    save(OUT/'verification.json',dict(passed=True,test_opened_after_model_freeze=True,all_1040_images_scored_for_each_of_four_models=True,
        manual_metrics_match=True,all_batch_predictions_match_single_row_predict=True,portable_image_api_verified=True,
        artifact_unchanged_after_test=True,source_hash_and_person_overlap_checks_passed=True,training_or_tuning_after_test=False))
    print('ALL CHECKS PASSED',flush=True)
if __name__=='__main__':main()
