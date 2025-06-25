import cv2
import numpy as np
import os


def extract_color_signature(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    player_crop = frame[y1:y2, x1:x2]
    if player_crop.size == 0:
        return np.zeros(3)
    avg_color = cv2.mean(player_crop)[:3]
    return np.array(avg_color)

def process_video(video_path, detections_folder):
    cap = cv2.VideoCapture(video_path)
    frame_id = 0
    feature_dict = {}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        det_file = os.path.join(detections_folder, f"frame_{frame_id}.txt")
        if os.path.exists(det_file):
            with open(det_file, 'r') as f:
                for i, line in enumerate(f.readlines()):
                    bbox = list(map(float, line.strip().split(',')))
                    feature = extract_color_signature(frame, bbox)
                    feature_dict[f"{frame_id}_{i}"] = feature
        frame_id += 1
    cap.release()
    return feature_dict
