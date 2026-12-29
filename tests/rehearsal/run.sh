#!/usr/bin/env bash
# Rehearse real/cabinet_bridge.py over real ROS 2 against simulated hardware, cut off from every network:
#   tests/rehearsal/run.sh OUT_DIR TASK [bridge options]          env: SEED STAGE FAULT SLIDER (fake_robot.py), INT (Ctrl-C after s)
# Needs the images real_steve:humble (real_steve_ws/scripts/build.sh) and steve_rehearsal:humble:
#   docker build -t steve_rehearsal:humble tests/rehearsal
set -eu
IL=$(cd "$(dirname "$0")/../.." && pwd); WS=${WS:-$IL/../RealSteve/real_steve_ws}; OUT=$(mkdir -p "$1" && cd "$1" && pwd); shift; export TASK=$1
exec docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e TASK -e SEED -e STAGE -e FAULT -e SLIDER -e INT ${CPUS:+--cpuset-cpus $CPUS} \
  -v "$IL":/il:ro -v "$WS":/ws:ro -v "$OUT":/out steve_rehearsal:humble bash -c '
  source /opt/ros/humble/setup.bash; source /ws/install/setup.bash
  mkdir /tmp/policy; cd /tmp/policy   # the files as they are copied to the robot
  cp /il/real/{cabinet_bridge,cabinet_drive,clearance,kinematics,wire,zed_exposure,zed_sender}.py /il/real/clearance.npz /il/source/steve_il/policy/{smooth_chunk,base_cap}.py /il/tests/rehearsal/zed_view.py .
  ros2 launch /il/tests/rehearsal/robot.launch.py > /out/robot.log 2>&1 &
  for i in $(seq 80); do grep -q "fake robot\] ready" /out/robot.log && grep -q "Configured and activated.*scaled_joint" /out/robot.log && break; sleep 0.5; done
  sleep 1; ros2 topic list > /out/topics.txt
  if [ -n "${INT:-}" ]; then timeout -s INT "$INT" python3 -u cabinet_bridge.py "$@" --log /out/run > /out/bridge.log 2>&1; else python3 -u cabinet_bridge.py "$@" --log /out/run > /out/bridge.log 2>&1; fi
  echo "exit $?" >> /out/bridge.log; sleep 2.5; grep "fake robot\] [0-9]" /out/robot.log | tail -1 >> /out/bridge.log; exit 0' rehearsal "$@"
