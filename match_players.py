from extract_features import process_video
import csv
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Extract features from both videos
features_broadcast = process_video("broadcast.mp4", "broadcast_detections")
features_tacticam = process_video("tacticam.mp4", "tacticam_detections")

# Step 2: Match players using cosine similarity
matches = {}
for tac_id, tac_feat in features_tacticam.items():
    best_match = None
    best_score = -1
    for broad_id, broad_feat in features_broadcast.items():
        score = cosine_similarity([tac_feat], [broad_feat])[0][0]
        if score > best_score:
            best_score = score
            best_match = broad_id
    matches[tac_id] = best_match

# Step 3: Print the results
for t, b in matches.items():
    print(f"Tacticam player {t} matched with Broadcast player {b}")


# Save to CSV file
with open("player_matches.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Tacticam_ID", "Broadcast_ID"])
    for t, b in matches.items():
        writer.writerow([t, b])

print("✅ Matches saved to player_matches.csv")