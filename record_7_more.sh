#!/bin/zsh
source "$HOME/.venv/bin/activate"
cd "$HOME/Documents/robotics-experiments"

echo "Resuming local/so101-pick-place-corrected-v2 (3 episodes already saved)."
echo "Recording 7 more. Camera rotation is 180 degrees."
echo "Task: Pick up the Vaseline and place it on the book"
echo "Each episode is 20s, then 10s to reset."
echo "Right arrow or n: end this episode early. Left arrow or r: redo it. Escape or q: stop."
echo
echo "Set the Vaseline and the book, and hold the leader arm."
echo "Press Enter to start. Recording begins a few seconds later, once the arms connect."
read -r _

LOG="$HOME/Documents/robotics-experiments/record_7_more.log"
exec > >(tee -a "$LOG") 2>&1

lerobot-record \
  --robot.type=so101_follower \
  --robot.port="$(python -m so101_ports follower)" \
  --robot.id=my_follower_arm \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1280, height: 720, fps: 30, rotation: 180}}" \
  --teleop.type=so101_leader \
  --teleop.port="$(python -m so101_ports leader)" \
  --teleop.id=my_awesome_leader_arm \
  --dataset.repo_id=local/so101-pick-place-corrected-v2 \
  --dataset.root=$HOME/.cache/huggingface/lerobot/local/so101-pick-place-corrected-v2 \
  --dataset.single_task="Pick up the Vaseline and place it on the book" \
  --dataset.num_episodes=7 \
  --dataset.episode_time_s=20 \
  --dataset.reset_time_s=10 \
  --dataset.push_to_hub=false \
  --resume=true
