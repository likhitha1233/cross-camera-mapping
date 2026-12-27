# Data notice

The two input clips (`broadcast.mp4`, `tacticam.mp4`) show third-party
broadcast footage. They were provided to me with permission for this project.
They are NOT covered by this repository's MIT licence; do not redistribute
them.

Everything produced from the clips (detection caches, feature caches, rendered
videos, contact sheets) lives in `outputs/`, which is not committed. The small
images under `docs/assets/` are derived frames kept as documentation.

The `player_ball.pt` weights mentioned by the original version of this project
are not public and are not in this repository. The pipeline uses pretrained
COCO YOLOv8 person weights instead and downloads them on first use.
