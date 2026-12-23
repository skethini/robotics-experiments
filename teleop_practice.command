#!/bin/bash
cd $HOME/Documents/robotics-experiments
source ~/.venv/bin/activate
echo "Teleoperation practice. Power the follower, plug in the leader, and stay next to the arm."
echo "Press Enter to connect. The follower holds still, then glides to the leader after a second Enter."
read
PYTHONPATH=. python teleop_practice.py "$@"
echo
echo "Press Enter to close this window."
read
