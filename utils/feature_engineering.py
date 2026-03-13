import numpy as np


def normalize_landmarks(landmarks):

    frames = landmarks.shape[0]

    landmarks = landmarks.reshape(frames, 115, 3)

    pose_start = 40

    LEFT_SHOULDER = pose_start + 11
    RIGHT_SHOULDER = pose_start + 12

    left_shoulder = landmarks[:, LEFT_SHOULDER]
    right_shoulder = landmarks[:, RIGHT_SHOULDER]

    shoulder_center = (left_shoulder + right_shoulder) / 2

    shoulder_center = shoulder_center[:, None, :]

    landmarks = landmarks - shoulder_center

    landmarks = landmarks.reshape(frames, 345)

    return landmarks


def velocity_features(x):

    v = np.diff(x, axis=0)

    v = np.vstack([np.zeros_like(v[0]), v])

    return v


def bone_features(x):

    frames = x.shape[0]

    x = x.reshape(frames, 115, 3)

    bones = x[:, 1:] - x[:, :-1]

    bones = bones.reshape(frames, -1)

    return bones