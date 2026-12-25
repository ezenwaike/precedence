#!/bin/sh
# Delete this RunPod pod (GraphQL podTerminate) so billing stops; the network volume stays.
# For gpu_session.sh on RunPod, where runpodctl can't authenticate:
#   STOP_CMD=$PWD/scripts/stop_pod.sh scripts/gpu_session.sh run 6 -- <command>
# Check it once with a made-up pod ID; a "pod not found" error means the key works:
#   RUNPOD_POD_ID=not-a-real-pod scripts/stop_pod.sh
#
# Reads an API key with pod write access from $RUNPOD_KEY_FILE (default /root/.rpkey), a file
# on the pod's own disk, deleted with the pod. The key never goes in the repo or a command line.
set -eu
KEY_FILE="${RUNPOD_KEY_FILE:-/root/.rpkey}"
: "${RUNPOD_POD_ID:?is not set (RunPod sets it on every pod)}"
[ -s "$KEY_FILE" ] || { echo "stop_pod: no API key in $KEY_FILE" >&2; exit 1; }
KEY=$(cat "$KEY_FILE")
QUERY="{\"query\":\"mutation { podTerminate(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}"
# The URL (with the key) reaches curl on stdin, so the key never shows in the process list.
printf 'url = "https://api.runpod.io/graphql?api_key=%s"\n' "$KEY" \
  | curl -sS --config - -H "Content-Type: application/json" -d "$QUERY"
echo
