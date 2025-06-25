# Cross-Camera Player Re-Identification in Sports

This project aims to perform cross-camera player mapping using computer vision. Given two video feeds from different camera angles (`broadcast.mp4` and `tacticam.mp4`), the objective is to identify and consistently track players across both views using the same `player_id`.

## Folder Structure

```
cross_camera_mapping/
│
├── broadcast.mp4                 # Broadcast view input video
├── tacticam.mp4                  # Tacticam view input video
├── player_ball.pt                # YOLOv8 model trained for players and ball
│
├── detect_players.py             # Runs detection on both videos using YOLO
├── extract_features.py           # Extracts visual features for detected players
├── match_players.py              # Matches players across both views
├── visualize_matches.py          # Creates annotated output videos with matched IDs
│
├── broadcast_detections/         # YOLO outputs for broadcast video
├── tacticam_detections/          # YOLO outputs for tacticam video
│
├── player_matches.csv            # Final mapping of player IDs between videos
├── output_broadcast.mp4          # Visualized output from broadcast view
├── output_tacticam.mp4           # Visualized output from tacticam view
│
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Setup Instructions

1. Create and activate a virtual environment (optional but recommended):

```bash
python -m venv venv
venv\Scripts\activate  # On Windows
```

2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Add the model file:

Download the YOLOv8 model file and place it in the root directory as:

```
player_ball.pt
```

> Note: Do not push this file to GitHub. It's over 100MB and should be shared via Google Drive or Dropbox.

## Run Instructions

1. Run YOLOv8 detection:

```bash
python detect_players.py
```

2. Extract player features from both videos:

```bash
python extract_features.py
```

3. Match players across both camera views:

```bash
python match_players.py
```

4. Visualize final output:

```bash
python visualize_matches.py
```

## Approach Summary

- **Detection**: YOLOv8 model detects players and the ball in both videos.
- **Feature Extraction**: Color histograms are used to represent each player's appearance.
- **Matching**: Cosine similarity is used to match players across views.
- **Re-identification**: Matching players are assigned consistent IDs.
- **Visualization**: Bounding boxes and IDs are drawn on the final video outputs.

## Challenges

- Viewpoint changes caused occlusions and partial visibility.
- Lighting and appearance variation between camera angles.
- Maintaining consistent IDs across frames without tracking.

## Possible Improvements

- Use tracking algorithms like DeepSort to maintain temporal consistency.
- Use deep embeddings (e.g., ReID or CLIP) instead of simple color histograms.
- Consider spatiotemporal alignment between both views.

## Dependencies

- Python 3.10+
- ultralytics
- opencv-python
- numpy
- scikit-learn
- matplotlib (optional for debugging)

Install all using:

```bash
pip install -r requirements.txt
```

## Submission Checklist

- [x] All source code
- [x] README.md with setup and usage instructions
- [x] Brief report (`report.md` or `report.pdf`)
- [x] Final visualized outputs
- [x] Dependencies listed in `requirements.txt`
- [x] `player_ball.pt` shared externally (not pushed)
