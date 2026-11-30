#!/bin/bash
cd $HOME/Documents/robotics-experiments
source ~/.venv/bin/activate
echo "Power the follower 12V supply and stay next to the arm."
echo "This calls the base Pi0 on the cloud GPU. Ctrl-C stops the arm."
echo "Press Enter when the arm is powered and the scene is set."
read
python pi0_base_client.py --url https://6b0cb3b06c5d61fff19026de--8000.hf.jobs --duration 20
echo
echo "Script finished. Press Enter to close this window."
read