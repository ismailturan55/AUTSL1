import os
import numpy as np

CACHE_DIR = "cache"

if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)


def load_or_cache(video_path, extractor):

    name = os.path.basename(video_path).replace(".mp4", ".npy")
    cache_path = os.path.join(CACHE_DIR, name)

    if os.path.exists(cache_path):
        return np.load(cache_path)

    features = extractor(video_path)

    np.save(cache_path, features)

    return features