#!/bin/zsh
source "$HOME/.venv/bin/activate"
cd "$HOME/Documents/robotics-experiments"

echo "Running the 5000-step ACT checkpoint for 25 seconds."
echo "Set the Vaseline and the book the way they were in the demos."
echo "The robot will not move until you type /start and press Enter."
echo "/stop shuts it down. Ctrl-C also stops it."
echo

exec lerobot-rollout \
  --strategy.type=base \
  --interactive=true \
  --duration=25 \
  --fps=30 \
  --policy.path=outputs/train/act_vaseline/checkpoints/005000/pretrained_model \
  --robot.type=so101_follower \
  --robot.port="$(python -m so101_ports follower)" \
  --robot.id=my_follower_arm \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1280, height: 720, fps: 30, rotation: 180}}" \
  --task="Pick up the Vaseline and place it on the book"
