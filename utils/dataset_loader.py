import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
import os
from tqdm import tqdm

from utils.landmark_extractor import extract_landmarks
from utils.feature_engineering import normalize_landmarks, velocity_features, bone_features
from utils.cache import load_or_cache


class AUTSLDataset(Dataset):

    def __init__(self, csv_path, video_dir):

        self.data = pd.read_csv(csv_path, header=None)

        # sadece ilk 10 sınıf
        self.data = self.data[self.data[1] < 10]

        self.video_dir = video_dir

        print("\nPreparing dataset and extracting landmarks...\n")

        # Feature extraction progress
        for name, label in tqdm(self.data.values, desc="Extracting features"):

            video_path = os.path.join(video_dir, f"{name}_color.mp4")

            load_or_cache(video_path, extract_landmarks)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        name, label = self.data.iloc[idx]

        video_path = os.path.join(self.video_dir, f"{name}_color.mp4")

        lm = load_or_cache(video_path, extract_landmarks)

        lm = normalize_landmarks(lm)

        vel = velocity_features(lm)

        bone = bone_features(lm)

        features = np.concatenate([lm, vel, bone], axis=1)

        return torch.tensor(features, dtype=torch.float32), int(label)