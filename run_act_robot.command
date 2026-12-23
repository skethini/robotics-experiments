#!/bin/bash
cd $HOME/Documents/robotics-experiments
source ~/.venv/bin/activate
echo "Run a trained ACT model on the follower arm. Only the follower is used; the leader can stay unplugged."
echo "Power the follower, stay next to it, and check the cropped front view first (camera_view.command)."
echo "Ctrl-C freezes the arm at any time."
echo
echo "Which model? Type teleop or sim, then Enter:"
read MODEL
PYTHONPATH=. python run_act_robot.py --model "$MODEL" "$@"
echo
echo "Press Enter to close this window."
read
