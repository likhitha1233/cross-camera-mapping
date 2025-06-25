from ultralytics import YOLO
import cv2
import os

model = YOLO('player_ball.pt')  # Load custom trained model

def detect_players(video_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_id = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls == 0:  # 0 = player class
                    x1, y1, x2, y2 = box.xyxy[0]
                    detections.append([x1.item(), y1.item(), x2.item(), y2.item()])
        # Save detections
        with open(f"{output_folder}/frame_{frame_id}.txt", "w") as f:
            for det in detections:
                f.write(",".join(map(str, det)) + "\n")
        frame_id += 1
    cap.release()

detect_players('broadcast.mp4', 'broadcast_detections')
detect_players('tacticam.mp4', 'tacticam_detections')
