import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic

FACE_INDEXES = list(range(40))


def extract_landmarks(video_path, max_frames=50):

    cap = cv2.VideoCapture(video_path)

    frames = []

    with mp_holistic.Holistic() as holistic:

        while len(frames) < max_frames:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.resize(frame, (512, 512))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            result = holistic.process(rgb)

            face = np.zeros((40, 3))
            pose = np.zeros((33, 3))
            left = np.zeros((21, 3))
            right = np.zeros((21, 3))

            if result.face_landmarks:
                pts = result.face_landmarks.landmark
                face = np.array([[pts[i].x, pts[i].y, pts[i].z] for i in FACE_INDEXES])

            if result.pose_landmarks:
                pose = np.array([[l.x, l.y, l.z] for l in result.pose_landmarks.landmark])

            if result.left_hand_landmarks:
                left = np.array([[l.x, l.y, l.z] for l in result.left_hand_landmarks.landmark])

            if result.right_hand_landmarks:
                right = np.array([[l.x, l.y, l.z] for l in result.right_hand_landmarks.landmark])

            landmarks = np.concatenate([face, pose, left, right], axis=0)

            frames.append(landmarks.flatten())

    cap.release()

    if len(frames) == 0:
        frames.append(np.zeros(345))

    while len(frames) < max_frames:
        frames.append(frames[-1])

    return np.array(frames)