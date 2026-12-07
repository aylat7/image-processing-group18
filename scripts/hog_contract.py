"""Ryan's HOG parameter adapter for the unchanged shared image and app APIs."""
from pathlib import Path
import joblib
import numpy as np
import common
from app.predictors import HogSvm as SharedHogSvm


def hog_features(image, *, params=None):
    if params is None or params == common.HOG_PARAMS:
        return common.hog_features(image)
    # Reuse the shared preprocessing; only the HOG geometry belongs to this variant.
    from skimage.feature import hog
    return hog(common.preprocess_hog(image), feature_vector=True, **params).astype(np.float32)


class HogSvm(SharedHogSvm):
    def __init__(self, path):
        super().__init__(path)
        if not hasattr(self, "hog_params"):
            # Upstream's loader discards this metadata. Keep the adaptation in Ryan's code.
            artifact = joblib.load(Path(path))
            self.hog_params = artifact.get("hog_params") if isinstance(artifact, dict) else None

    def prepare(self, crop_bgr):
        return hog_features(crop_bgr, params=self.hog_params)[None]
