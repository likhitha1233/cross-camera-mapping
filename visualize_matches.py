import cv2
import os
import csv
import random
import numpy as np
from pydrive.auth import GoogleAuth
from pydrive.drive import GoogleDrive

# === MATCH LOADING ===
match_dict = {}
with open("player_matches.csv", "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        match_dict[row["Tacticam_ID"]] = row["Broadcast_ID"]

# === COLOR UTILS ===
def generate_color(seed_val):
    random.seed(seed_val)
    return tuple(random.randint(50, 255) for _ in range(3))

color_map = {}
team_colors = {}

def assign_team_color(avg_color):
    if avg_color[0] > avg_color[1]:  # More blue
        return (255, 100, 100)  # Team Blue
    else:
        return (100, 255, 100)  # Team Green

# === MAIN VISUALIZATION ===
def draw_detections(video_path, detections_folder, match_dict, output_name, max_frames=None):
    cap = cv2.VideoCapture(video_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = int(cap.get(cv2.CAP_PROP_FPS))
    out = cv2.VideoWriter(output_name, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frame_id = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or (max_frames and frame_id >= max_frames):
            break

        det_file = os.path.join(detections_folder, f"frame_{frame_id}.txt")
        if os.path.exists(det_file):
            with open(det_file, 'r') as f:
                for i, line in enumerate(f.readlines()):
                    coords = list(map(float, line.strip().split(",")))
                    x1, y1, x2, y2 = map(int, coords)
                    box_area = (x2 - x1) * (y2 - y1)

                    if box_area < 100: continue  # Skip small noise
                    player_id = f"{frame_id}_{i}"
                    label = match_dict.get(player_id, "??")
                    roi = frame[y1:y2, x1:x2]
                    avg_color = cv2.mean(roi)[:3]
                    
                    if label not in color_map:
                        color_map[label] = generate_color(int(''.join(filter(str.isdigit, label)) or 42))
                        team_colors[label] = assign_team_color(avg_color)

                    color = team_colors[label]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"Player {label}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    # Ball tracking if detected (class 1) — optional
                    if len(coords) == 5 and int(coords[4]) == 1:
                        cv2.circle(frame, (x1 + 5, y1 + 5), 10, (0, 255, 255), -1)
                        cv2.putText(frame, "Ball", (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        out.write(frame)
        frame_id += 1

    cap.release()
    out.release()
    print(f"✅ Exported: {output_name}")

# === GOOGLE DRIVE UPLOAD ===
def upload_to_drive(file_path):
    print(f"☁️ Uploading {file_path} to Google Drive...")
    gauth = GoogleAuth()
    gauth.LocalWebserverAuth()
    drive = GoogleDrive(gauth)
    file = drive.CreateFile({'title': os.path.basename(file_path)})
    file.SetContentFile(file_path)
    file.Upload()
    print(f"✅ Uploaded to Drive: {file['alternateLink']}")

# === CONFIG ===
draw_detections("broadcast.mp4", "broadcast_detections", match_dict, "output_broadcast.mp4", max_frames=None)
draw_detections("tacticam.mp4", "tacticam_detections", match_dict, "output_tacticam.mp4", max_frames=None)

upload_to_drive("output_broadcast.mp4")
upload_to_drive("output_tacticam.mp4")
