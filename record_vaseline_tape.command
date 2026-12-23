#!/bin/bash
cd $HOME/Documents/robotics-experiments
source ~/.venv/bin/activate
echo "Record Vaseline-on-tape demos. Power the follower, plug in the leader, and stay next to the arm."
echo "Before starting: check the tape and every start position are inside the cropped front view (camera_view.command)."
echo "Put the Vaseline at its first start position and the leader near the follower's pose."
echo "Press Enter to connect. Extra options go after the script name, e.g. --episodes 15."
read
PYTHONPATH=. python record_vaseline_tape.py "$@"
echo
echo "Press Enter to close this window."
read
