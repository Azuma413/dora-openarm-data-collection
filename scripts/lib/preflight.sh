# Checks before a dataflow that moves the robot starts. Sourced by scripts/teleop,
# scripts/voice and scripts/policy, from the repository root.
#
#   preflight_robot      CAN up (brought up with sudo if not), no dataflow already
#                        running, the cameras present. Skipped for ROBOT=mujoco/dummy.
#   start_dataflow       dataflow.yaml with $LEADER/$ROBOT, under the ZED SDK's group
#                        if this shell is not in it yet; sets $dora (process group).
#   wait_for_dataflow    until dora has stopped (Ctrl+C reaches it through stop_dataflow).
#   forward_enter_to_policy PORT   the same, turning each Enter into the policy UI's
#                        "湿布を受け取った".
#
# Sourcing it also exports .env at the repository root (see load_dotenv).

# KEY=VALUE lines of a file (default .env) exported where the variable is unset or
# empty, so a variable given on the command line wins. As the policy node reads it:
# comments (#), blank lines, `export KEY=...` and quoted values are understood;
# nothing is expanded or run. A missing file is not an error.
load_dotenv() {
  local file="${1:-.env}" line key value
  [ -f "$file" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    case "$line" in '' | '#'*) continue ;; esac
    line="${line#export }"
    case "$line" in *=*) ;; *) continue ;; esac
    key="${line%%=*}"
    key="${key%"${key##*[![:space:]]}"}"
    value="${line#*=}"
    value="${value#"${value%%[![:space:]]*}"}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    if [ ${#value} -ge 2 ] && { [[ "$value" == \"*\" ]] || [[ "$value" == \'*\' ]]; }; then
      value="${value:1:${#value}-2}"
    elif [[ "$value" == *" #"* ]]; then
      value="${value%% #*}"
      value="${value%"${value##*[![:space:]]}"}"
    fi
    if [ -z "${!key:-}" ]; then
      export "$key=$value"
    fi
  done <"$file"
}
load_dotenv .env

PREFLIGHT_CAN="${CAN_INTERFACES:-can0 can1}"

preflight_say() { printf '[preflight] %s\n' "$*"; }
preflight_fail() { printf '[preflight] ERROR: %s\n' "$*" >&2; exit 1; }

can_ready() {
  # Up, carrier, and the bitrates the arms use (1 Mbit/s, CAN FD 5 Mbit/s).
  local info
  info=$(ip -details link show "$1" 2>/dev/null) || return 1
  grep -q "state UP" <<<"$info" && grep -q "bitrate 1000000" <<<"$info" && grep -q "dbitrate 5000000" <<<"$info"
}

preflight_can() {
  local i missing=() down=()
  for i in $PREFLIGHT_CAN; do
    if ! ip link show "$i" >/dev/null 2>&1; then
      missing+=("$i")
    elif ! can_ready "$i"; then
      down+=("$i")
    fi
  done
  if [ ${#missing[@]} -gt 0 ]; then
    preflight_fail "no ${missing[*]}: is the PCAN-USB plugged in? (lsusb | grep -i peak)"
  fi
  if [ ${#down[@]} -gt 0 ]; then
    preflight_say "bringing up ${down[*]} (1 Mbit/s, FD 5 Mbit/s); sudo may ask for your password"
    for i in "${down[@]}"; do
      sudo ip link set "$i" down
      sudo ip link set "$i" type can bitrate 1000000 dbitrate 5000000 fd on
      sudo ip link set "$i" txqueuelen 1000
      sudo ip link set "$i" up
    done
    # The carrier comes up a moment after "up".
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      local all=1
      for i in "${down[@]}"; do can_ready "$i" || all=0; done
      [ "$all" = 1 ] && break
      sleep 0.3
    done
    for i in "${down[@]}"; do
      can_ready "$i" || preflight_fail "$i did not come up: $(ip -br link show "$i")"
    done
  fi
  preflight_say "CAN ok: $(for i in $PREFLIGHT_CAN; do printf '%s ' "$(ip -br link show "$i" | awk '{print $1"="$2}')"; done)"
}

# The voice assistant's speech: a local VOICEVOX engine (docker, CPU), started if needed.
VOICEVOX_IMAGE="${VOICEVOX_IMAGE:-voicevox/voicevox_engine:cpu-latest}"
preflight_voicevox() {
  local url="${VOICEVOX_URL:-http://127.0.0.1:50021}" i
  if ! curl -s -m 2 "$url/version" >/dev/null; then
    command -v docker >/dev/null || preflight_fail "no VOICEVOX engine at $url and no docker to start one"
    docker start voicevox_engine >/dev/null 2>&1 \
      || docker run -d --name voicevox_engine -p 127.0.0.1:50021:50021 "$VOICEVOX_IMAGE" >/dev/null \
      || preflight_fail "could not start the VOICEVOX engine ($VOICEVOX_IMAGE)"
    for i in $(seq 1 60); do curl -s -m 1 "$url/version" >/dev/null && break; sleep 0.5; done
  fi
  curl -s -m 2 "$url/version" >/dev/null || preflight_fail "the VOICEVOX engine at $url does not answer"
  preflight_say "VOICEVOX $(curl -s -m 2 "$url/version" | tr -d '"') at $url"
}

preflight_no_dataflow() {
  if ps -eo args | grep -q "[.]venv/bin/dora run"; then
    preflight_fail "a dataflow is already running (it holds the CAN bus and the cameras). Stop it with Ctrl+C in its terminal, or Quit in http://localhost:8000/"
  fi
}

preflight_cameras() {
  local missing=()
  ls /dev/v4l/by-id/*ZED* >/dev/null 2>&1 || missing+=("ZED Mini (head)")
  local wrist_right="${WRIST_RIGHT_CAPTURE_PATH:-/dev/v4l/by-path/pci-0000:00:14.0-usbv3-0:1.2:1.0-video-index0}"
  [ -e "$wrist_right" ] || missing+=("right wrist camera ($wrist_right; set WRIST_RIGHT_CAPTURE_PATH)")
  local wrist_left="${WRIST_LEFT_CAPTURE_PATH:-/dev/v4l/by-path/pci-0000:00:14.0-usbv3-0:1.1:1.0-video-index0}"
  [ -e "$wrist_left" ] || missing+=("left wrist camera ($wrist_left; set WRIST_LEFT_CAPTURE_PATH)")
  if [ ${#missing[@]} -gt 0 ]; then
    preflight_fail "not found: ${missing[*]}. Check the USB hub (its power cable and power button) and the cables."
  fi
  if [ "$wrist_right" -ef "$wrist_left" ]; then
    preflight_fail "both wrist camera paths resolve to the same device"
  fi
  preflight_say "cameras ok: ZED, both wrists"
}

# The left wrist's J6 motor presses its connector past -10 deg and drops off the bus
# when torque comes on; a limp wrist can fall there (scripts/lib/check_wrist.py).
preflight_wrist() {
  local out status
  out=$(.venv/bin/python scripts/lib/check_wrist.py can1 2>/dev/null)
  status=$?
  out="${out##*$'\n'}"
  if [ "$status" -ne 0 ]; then
    preflight_fail "${out:-cannot read the left J6}"
  fi
  preflight_say "$out"
}

preflight_robot() {
  preflight_no_dataflow
  case "${ROBOT:-}" in
    mujoco | dummy) preflight_say "ROBOT=$ROBOT: no hardware checks"; return ;;
  esac
  preflight_can
  preflight_cameras
  case "${ROBOT:-}" in
    pedestal*) preflight_wrist ;;
  esac
}

start_dataflow() {
  local run='. .venv/bin/activate && exec scripts/dora-envsubst run dataflow.yaml --uv'
  # Its own process group, so that Ctrl+C reaches dora through sg as well.
  if id -nG | grep -qw zed || [ ! -d /usr/local/zed ]; then
    setsid sh -c "$run" &
  else
    setsid sg zed -c "$run" &
  fi
  dora=$!
  trap stop_dataflow INT TERM
}

stop_dataflow() {
  kill -INT -- "-$dora" 2>/dev/null || true
}

wait_for_dataflow() {
  # wait returns when a signal arrives; keep waiting until dora has stopped.
  while kill -0 "$dora" 2>/dev/null; do
    wait "$dora" || true
  done
}

# Enter in this terminal = "湿布を受け取った" in the policy UI (the left gripper
# closes on the patch and turns back), as Enter does in scripts/teleop.
forward_enter_to_policy() {
  local port="$1"
  while kill -0 "$dora" 2>/dev/null; do
    if read -r -t 1 _; then
      if curl -s -m 2 -o /dev/null -H "Content-Type: application/json" -d '{"action": "proceed"}' \
        "http://localhost:$port/action"; then
        echo "[Enter: sent 'patch received' to the policy]"
      else
        echo "[Enter: the policy UI is not up yet]"
      fi
    fi
  done
}
