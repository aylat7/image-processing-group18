"""Portable feature extraction and prediction for Ryan's V2 HOG models."""
from pathlib import Path
import argparse, hashlib, json
import cv2, joblib, numpy as np
from skimage.feature import hog

CLASSES=[chr(i) for i in range(65,91)]
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def features(image,spec):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    gray=cv2.resize(gray,(spec['size'],spec['size']),interpolation=cv2.INTER_AREA)
    if spec.get('clahe'):gray=cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(gray)
    x=gray.astype(np.float32)/255.
    return hog(x,orientations=9,pixels_per_cell=(spec['cell'],)*2,cells_per_block=(spec['block'],)*2,
               block_norm='L2-Hys',transform_sqrt=spec.get('sqrt',False),feature_vector=True).astype(np.float32)
def predict(image_path,model_path):
    a=joblib.load(model_path);im=cv2.imread(str(image_path))
    if im is None:raise ValueError(f'Unreadable image: {image_path}')
    x=features(im,a['image_spec'])[None]
    scores=a['model'].decision_function(x)[0];order=np.argsort(-scores)
    letter=str(a['model'].predict(x)[0]);cols=a['model'].classes_
    assert letter==str(cols[order[0]])
    return dict(letter=letter,top3=[dict(letter=str(cols[i]),margin=float(scores[i])) for i in order[:3]],
                scores_are_probabilities=False,required_input='padded_close_5pct_v1')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--model',default=str(Path(__file__).parent/'model.joblib'))
    args=p.parse_args();print(json.dumps(predict(args.image,args.model),indent=2))
