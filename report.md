# Cross-Camera Player Mapping — Report

## Objective

To identify and consistently track players across two camera views (broadcast and tacticam) of a sports match, such that each player retains the same `player_id` across both videos.

---

## Approach & Methodology

### 1. **Player Detection**
- Used a fine-tuned YOLOv8 model (`player_ball.pt`) to detect players and the ball.
- Ran inference separately on both `broadcast.mp4` and `tacticam.mp4`.

### 2. **Feature Extraction**
- For every detected player, extracted color histograms (in HSV color space) from bounding boxes.
- These histograms served as visual signatures of the players.

### 3. **Player Matching**
- Compared histogram features between views using cosine similarity.
- Created a one-to-one mapping based on similarity scores to assign consistent `player_id`s.

### 4. **Visualization**
- Drew bounding boxes with consistent IDs in both views.
- Exported annotated videos as `output_broadcast.mp4` and `output_tacticam.mp4`.

---

## Techniques Tried

- Color histograms (HSV) for visual matching
- Cosine similarity metric for feature comparison
- Frame-by-frame matching without temporal smoothing (for simplicity)

---

## Challenges Faced

- **Appearance Variation**: Lighting and color differences between cameras affect histogram accuracy.
- **Occlusion and Missing Detections**: Some players were missed in one view due to obstructions or camera cuts.
- **Scale and Perspective**: Camera angles introduced variations in bounding box size and shape.

---

## Future Improvements

- Integrate **ReID embeddings** (e.g., CLIP, DeepSort) for robust feature matching.
- Use **temporal tracking** (like ByteTrack or SORT) to maintain IDs across frames.
- Add **pose estimation** or motion features to boost reliability.
- Improve **UI/visual output** with per-frame player tracking statistics.

---

## What’s Missing / Next Steps

- Integration of tracking modules to make player IDs persistent over time.
- Robust handling of missed detections and re-entries.
- Model file (`player_ball.pt`) is not uploaded to GitHub due to size limits. Link is shared separately via Drive.

---

## Conclusion

This project demonstrates a working prototype for cross-camera player re-identification using classic computer vision techniques. With more time, adding deep ReID models and multi-object tracking would greatly enhance performance and stability.
