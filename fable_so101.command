#!/bin/bash
cd $HOME/Documents/robotics-experiments
source ~/.venv/bin/activate
if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo "Set your Anthropic key first, then run this file again:"
  echo "  export ANTHROPIC_API_KEY=sk-ant-..."
  echo
  echo "Press Enter to close."
  read
  exit 1
fi
echo "Power the follower 12V supply and stay next to the arm."
echo "Claude Fable 5.2 will look at the camera and play a short series of joint moves."
echo "Optional second camera: export PHONE_INDEX=1 for an iPhone, or PHONE_URL=http://... for a webcam app."
extra=()
if [ -n "$PHONE_INDEX" ]; then
  extra+=(--phone-index "$PHONE_INDEX")
fi
if [ -n "$PHONE_URL" ]; then
  extra+=(--phone-url "$PHONE_URL")
fi
echo "Press Enter when the arm is powered and the scene is set."
read
python fable_so101_client.py --steps 10 --chunk 3 --effort low "${extra[@]}"
echo
echo "Script finished. Press Enter to close this window."
read
