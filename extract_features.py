import os
import pandas as pd
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

from utils.landmark_extractor import extract_landmarks
from utils.cache import load_or_cache


def process_video(args):

    video_dir, name = args

    video_path = os.path.join(video_dir, f"{name}_color.mp4")

    load_or_cache(video_path, extract_landmarks)

    return name


def run_extraction(csv_path, video_dir):

    data = pd.read_csv(csv_path, header=None)

    # 🔴 SADECE İLK 10 SINIF
    data = data[data[1] < 10]

    rows = data.values

    tasks = [(video_dir, name) for name, label in rows]

    workers = max(cpu_count() - 1, 1)

    print(f"\nUsing {workers} CPU cores for extraction")
    print(f"Total videos to process: {len(tasks)}\n")

    with Pool(workers) as p:
        list(tqdm(p.imap(process_video, tasks), total=len(tasks)))


if __name__ == "__main__":

    print("\nExtracting TRAIN features")
    run_extraction("dataset/train/train.csv", "dataset/train")

    print("\nExtracting VAL features")
    run_extraction("dataset/val/val.csv", "dataset/val")

    print("\nExtracting TEST features")
    run_extraction("dataset/test/test.csv", "dataset/test")