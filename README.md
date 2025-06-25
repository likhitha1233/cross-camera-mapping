# Cross-Camera Player Re-Identification in Sports

This project identifies and tracks players across multiple camera angles, ensuring that the same player has a consistent ID even when the camera view changes.

## Folder Structure

- `broadcast.mp4`, `tacticam.mp4`: Input videos
- `detect_players.py`: Detects players using YOLOv8
- `extract_features.py`: Extracts color features for each detected player
- `match_players.py`: Matches players across views using cosine similarity
- `visualize_matches.py`: Draws results and exports final videos
- `player_matches.csv`: Mapping of matched players across cameras
- `output_*.mp4`: Final visualization videos
- `requirements.txt`: Dependencies

##  Setup & Run Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
