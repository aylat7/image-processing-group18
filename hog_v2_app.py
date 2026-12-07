"""Adapter for the existing group webcam app's Predictor interface.

Place hog_v2.py and this file in the repository root. Instantiate HogV2 with
the V2 artifact instead of passing it through the old default HOG prepare().
The input must already follow the padded_close crop policy.
"""
import joblib
from app.predictors import HogSvm
from hog_v2 import features

class HogV2(HogSvm):
    def __init__(self,path):
        super().__init__(path)
        self.image_spec=joblib.load(path)['image_spec']
        self.name='HOG + SVM V2'
    def prepare(self,crop_bgr):
        return features(crop_bgr,self.image_spec)[None]
