#!/bin/bash
# Astra puts the Vaseline on the tape. Options are passed on, e.g. ./astra_so101.command --sim
cd $HOME/Documents/robotics-experiments
source ~/.venv/bin/activate
python astra_so101_client.py "$@"
echo
echo "Finished. Press Enter to close this window."
read -r
