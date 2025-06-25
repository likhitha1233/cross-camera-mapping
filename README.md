# Cross-Camera Player Re-Identification in Sports

This project aims to perform **cross-camera player mapping** using computer vision. Given two video feeds from different camera angles (`broadcast.mp4` and `tacticam.mp4`), the objective is to identify and consistently track players across both views using the same `player_id`.

---

## 📂 Folder Structure
cross_camera_mapping/
│
├── broadcast.mp4 # Broadcast view input video
├── tacticam.mp4 # Tacticam view input video
├── player_ball.pt # YOLOv8 model trained for players and ball
│
├── detect_players.py # Runs detection on both videos using YOLO
├── extract_features.py # Extracts visual features for detected players
├── match_players.py # Matches players across both views
├── visualize_matches.py # Creates annotated output videos with matched IDs
│
├── broadcast_detections/ # YOLO outputs for broadcast video
├── tacticam_detections/ # YOLO outputs for tacticam video
│
├── player_matches.csv # Final mapping of player IDs between videos
├── output_broadcast.mp4 # Visualized output from broadcast view
├── output_tacticam.mp4 # Visualized output from tacticam view
│
├── requirements.txt # Python dependencies
└── README.md # This file

---

## ✅ Setup Instructions

### 1. Create & Activate Environment (optional but recommended)
```bash
python -m venv venv
venv\Scripts\activate    # On Windows
2. Install Required Packages
pip install -r requirements.txt
Make sure you are using Python 3.10+.
3. Add the Model File
Download the YOLOv8 model from the given link and place it in the root folder as:
player_ball.pt
Due to file size limits, this is not included in the GitHub repo.

▶️ Run Instructions
Step 1: Detect Players
bash
Copy
Edit
python detect_players.py
Step 2: Extract Features from Detections
bash
Copy
Edit
python extract_features.py
Step 3: Match Players Across Views
bash
Copy
Edit
python match_players.py
Step 4: Visualize Final Output
bash
Copy
Edit
python visualize_matches.py
🧠 Approach Overview
Detection: Uses YOLOv8 to detect players and the ball.

Feature Extraction: Extracts color histograms for each bounding box.

Matching: Applies cosine similarity between player features across both videos.

ID Mapping: Assigns consistent player_id values.

Visualization: Renders final matched outputs with bounding boxes and IDs.

📝 Report Summary
Approach: Color histogram-based feature matching using cosine similarity.

Challenges:

Differing lighting and player orientation across views

Temporary occlusions or players going out of frame

Future Improvements:

Add re-identification embeddings (e.g., DeepSort or CLIP-based)

Use tracking to improve ID persistence over time

Integrate motion-based features

🛠 Dependencies
All dependencies are listed in requirements.txt. Key libraries:

ultralytics

opencv-python

scikit-learn

numpy

matplotlib (for optional visualization)

⚠️ Notes
Do not commit the .pt model file — it exceeds GitHub's 100MB limit.

Upload player_ball.pt to Google Drive or Dropbox and link it in your documentation.

📎 Submission Checklist
 Source code

 README.md (this file)

 Brief report (report.md or report.pdf)

 Final visualization outputs

 Instructions for reproducing results

yaml
Copy
Edit

---

### ✅ How to Add This to Your Repo

1. Create or replace the existing `README.md` in your folder.
2. In terminal:

```bash
git add README.md
git commit -m "Add complete project README"
git push
