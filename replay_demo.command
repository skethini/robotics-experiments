#!/bin/bash
cd $HOME/Documents/robotics-experiments
source ~/.venv/bin/activate
echo "Demo replay, no model. Power the follower and stay next to the arm. Ctrl-C stops it."
echo
echo "Run 1 of 2: raw demo actions. Press Enter to start."
read
python replay_demo.py --episode 30 --camera-warp outputs/camera_warp.json
echo
echo "Run 2 of 2: demo actions with pi0_joint_offsets.json. Reset the Vaseline, then press Enter."
read
python replay_demo.py --episode 30 --camera-warp outputs/camera_warp.json --joint-offsets pi0_joint_offsets.json
echo
echo "Done. Videos are in outputs/replays. Press Enter to close this window."
read
