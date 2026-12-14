# dora-openarm-policy

Runs a learned policy on OpenArm, between the IK and the safety gate, with a
browser UI to draw the target bbox on head_left: the small flow-matching policy
(`training/small_flow`, default), pi0.5 (`training/pi05`, `POLICY=pi05`) or
MolmoAct2 (`POLICY=molmoact2`). Used by `LEADER=policy`
(`modules/leader-policy.yaml`).

```
clutch --target--> ik --position--> policy --position--> gate --cmd--> robot
  ^                                   |  ^                 |
  +---------- clutch_control ---------+  +----- cmd -------+
```

## Setup and start

```bash
scripts/policy-setup     # once: .venv-policy with CUDA torch and LeRobot 0.7.0 (the main .venv has no torch)
scripts/policy           # LEADER=policy ROBOT=pedestal-zed; the arms start moving
```

Then open http://localhost:8010/ (the data collection UI stays on :8000).

## Flow

1. **Intro.** Until Start is pressed, the node passes the IK's output through, so
   the clutch does exactly what it does in data collection: the left arm turns
   the finger on the right down and opens; press **湿布を受け取った** after
   putting the patch in; it closes and turns the finger on the left down. The
   right arm holds its start pose, gripper 60% open.
2. **bbox.** Drag on head_left. It is sent as a fraction of the image and used
   in head_left 1280x720 pixels, as in training. It can be redrawn at any
   time; the next inference uses it.
3. **Test inference** (optional) runs the policy once without moving and reports
   how far the first target is from the arms and how far the chunk goes.
4. **Start.** The policy drives both arms: a 30-step chunk (1 s at 30 fps), re-planned
   every `EXECUTE_STEPS` (10 = 0.33 s). Each new chunk is cross-faded in over
   0.15 s and the first over 0.3 s, so the gate never sees a jump.
5. **Stop** (button, Space or Esc) holds the gate's current command. **Start** again
   resumes from there.
6. **初期姿勢に戻して初期動作をやり直す** eases both arms in joint space back to
   where the clutch holds them (0.3 rad/s), hands them back to the clutch, and
   sends it `cancel`: both arms go to the start pose and the intro runs again.
   The data collection UI's success/fail/cancel do the same while the policy has
   the arms.

The policy stops by itself (holds) when a motor is not driving its arm, when
either gate side stops following (`holding`), when a camera image is older than
0.5 s or the arm state older than 0.25 s, when inference fails, or when no chunk
arrives within 3 s.

A motor is not driving its arm when it stops answering (`SILENT`), reports a
fault (`OVERCURRENT`, ...), or is `DISABLED` while the others are `ENABLED`. The
last one is a motor that lost power for a moment and restarted. Its reading is
still fresh, but it holds no torque until the arm is stopped and started again.
The gate holds the arm in all three cases (`stale_state`), and the UI names the
motor.

## Voice dialogue

Press **🎤 音声オン** in the UI (the browser asks for the microphone; the click also
lets it play the replies). Speak or type:

1. **Where.** "左肩に貼って". The VLM sees head_left (the snapshot after the intro)
   with the presets drawn as numbered boxes. It asks follow-up questions aloud
   until the place is unique ("肩の上の方ですか、下の方ですか"), then picks the closest
   preset. The bbox is set and the policy starts as soon as the reply has been
   played (or once the intro is done, if it is not yet).
2. **Corrections.** While the policy runs, **any voice stops the robot at once**.
   The browser detects speech locally, from the level against the room's noise,
   and sends `voice_stop` before anything is transcribed. The utterance is then
   transcribed, and the VLM picks one of:
   - **adjust** ("もっと上", "少し右"): move the bbox by whole steps (`step_px`), its
     center kept within the presets' extent plus `margin_px`, reply, restart.
   - **resume** ("続けて"): restart as is.
   - **relocate**: another preset, restart.
   - **stop** or **ask**: stay stopped and reply.
   An unintelligible utterance after a voice stop keeps the robot stopped
   ("止まりました。指示をどうぞ。").

Detection pauses while a reply plays, so the robot does not stop itself. A
sound counts as speech when it is louder than the noise floor (the 20th
percentile of the last 3 s, so it follows the motors) by **感度** dB *and*
louder than **最小音量** (default -58 dBFS, the white line on the meter). Raise
either if the motors stop the robot; lower them if a voice is missed. The
sliders are remembered per browser. An utterance whose peak is below -46 dBFS
is taken for noise: never transcribed, and if it was what stopped the robot,
the policy resumes by itself. Left and right are the patient's own; the VLM turns them into image
directions from the person's orientation in the picture.

| Variable | Default | |
|---|---|---|
| `VLM_MODEL` | `gpt-6.2-sol` | on your ChatGPT plan (Sign in with ChatGPT), Responses API, image input |
| `STT_MODEL` | `openai/whisper-large-v3-turbo` | speech recognition on this PC's GPU (1.6 GB) |
| `VOICEVOX_URL` / `VOICEVOX_SPEAKER` | `http://127.0.0.1:50021` / 14 (冥鳴ひまり) | speech, a local VOICEVOX engine |

**Where each part runs.** The decisions (where to put the patch, how to move it)
run on the signed-in user's ChatGPT plan through Sign in with ChatGPT
(`chatgpt.py`, no API key): sign in once with `scripts/chatgpt-login`, which opens
the browser on this PC. That route allows only the Responses API: OpenAI's
documentation lists audio input, transcription and speech as unsupported on it.
So speech recognition runs here, Whisper large-v3-turbo on the GPU (~35 ms per
utterance), and the replies are spoken by a VOICEVOX engine in docker on the CPU
(~0.2-0.5 s per sentence); `scripts/voice` starts the engine if it is not running.
On 24 commands synthesized in three voices Whisper got 21 word for word; the rest
were 「もう少し下」 heard as 「もう少しした」, which the instructions tell the model
about. VOICEVOX 0.26 misreads 少し上 and 肩甲骨; the replies are respelled for it.
If the plan route refuses JSON-schema output, the backend asks for JSON in the
text instead (once found out, for the rest of the session).

**Only speech is transcribed.** Whisper writes text for sounds that are not speech:
a 1.7 s thump below 200 Hz before the microphone was muted came out as
「ご視聴ありがとうございました」, as confident as real speech, with Whisper's own
no-speech probability at 0.000. Each utterance therefore goes through Silero VAD
first (a trained speech detector, CPU, ~10 ms): without speech it is dropped (and
if it stopped the robot, the robot carries on); otherwise only the speech spans,
0.5 s around each, go to Whisper. On the 2026-12-15 recording: the thump alone
dropped, 11/11 utterances exact when speech ran straight into the mute, and with
cafeteria noise mixed in 33/33 at 10 dB, 27/33 at 5 dB, 12/33 at 0 dB (the same
as without the gate). Every utterance and what was heard is kept in
`out/voice-log/` (`VOICE_LOG_DIR`).
| `PATCH_PRESETS` | `configs/patch_presets.yaml` | |

### Presets

`configs/patch_presets.yaml` lists the target bboxes the VLM may choose from
(1280x720 px), with `step_px` and `margin_px` for corrections, and `view`: which
side of the patient head_left sees (`back`: their left is the image's left, as
on the robot; `front`: mirrored). The VLM is told it rather than guessing.

The current file is an evenly spaced 3x3 grid over the curated dataset's 103
annotated targets (`meta/target_bbox_segments.csv`): centers from the 10th to
the 90th percentile of the targets' centers, 75 px apart. Every bbox is the
targets' median size (118x155 px), so the policy gets a trained size. Boxes
that size overlap at 75 px spacing, so the UI and the VLM see the presets as
non-overlapping 75x75 px cells (`cell_px`) numbered in the middle. `margin_px`
70 lets voice corrections reach the targets' whole spread.

```bash
.venv/bin/python scripts/make-patch-presets datasets/webxr-pedestal-zed-lerobot-curated \
    configs/patch_presets.yaml --regular 3x3 --margin-px 70 --preview presets.jpg
```

`--regular COLSxROWS` is that grid. `--grid COLSxROWS` instead splits the
targets at quantiles of their centers, and `-k N` clusters them with k-means
(the targets are spread over the upper back rather than clustered, so both
give overlapping boxes). The
dataset can also be a training view with a `target_bbox` column. Rename the
presets to body parts after looking at the preview.

## Lifting the left arm off the patch (VLS)

The policy often stalls where the patch is to be released. In the
demonstrations that moment looks the same every time (69 of 69 episodes): the
left gripper holds the patch on the back, the right hand presses it, stopping
~12 cm below the left wrist and ~5 cm to the side, and with both hands still
for ~1.3 s the left wrist rises 2-3 cm and pulls away.

`lift.py` detects that moment while the small flow policy runs: both wrists
still for 0.5 s, the right one 7-18 cm below the left and within 15 cm of it
horizontally (positions from the MJCF's forward kinematics of the measured
joints). It then steers the policy for 1 s the way VLS (docs/vls.pdf, Eq. 5)
steers a frozen flow policy: at every denoising step the gradient of a reward
over the action chunk is added to the flow's velocity, 4 times per step. The
reward is minus the squared distance of the left wrist, through a
differentiable (torch) forward kinematics of the chunk's joints, from a target
rising 10 cm straight up from where it was over that second. Nothing is
retrained, and the right arm is not in the reward.

Offline on 8 recorded press moments the unguided policy lifts the left wrist
1.0 cm in that second; guided (strength 0.1, 4 refinements) 8.7 cm of the
9.7 cm the window's last step asks for, 1.1 cm sideways, the right arm's joints
changed by 0.014 rad. Inference takes ~0.16 s instead of ~0.03 s while guided.
At strength 0.3 the right arm starts to change and the wrist drifts sideways
(5.6 cm). The node logs the measured rise after each lift.

It lifts once per Start. The UI has a toggle for the automatic trigger and a
button to lift now. MolmoAct2 cannot be steered this way here: its sampler is
inside the release code.

| Variable | Default | |
|---|---|---|
| `LIFT_AUTO` | on | lift when the right hand holds the patch |
| `LIFT_HEIGHT` / `LIFT_DURATION` | 0.10 m / 1.0 s | |
| `LIFT_GUIDANCE` | 0.1 | guidance strength |

## Pressing the patch on, intervention and recovery

`press.py` adds classical control of the left arm on top of the policy.

**Press.** Steering alone did not press the patch on: in run 20261214-224028 the
policy, steered at 2.5 cm past the back, commanded the fingertips 0.4 cm past it
and they stopped 0.1 cm short of it (about 2 N at the left arm's ~340 N/m along
the back's normal). Once the measured fingertips are within 5 cm of the target
along the back and 4 cm of its plane, every running target of the left arm is
shifted along the normal into the back (a translation of the hand, by inverse
kinematics), and the depth is regulated until the gate's command is
`PRESS_GAP_M` past the measured fingertips: the joint impedance then pushes with
about stiffness x gap. The fingertips count as on the back when that gap is open
(0.8 cm or more) and they are still. In free air the gap stays at 0.1-0.4 cm, so a
hand hovering in front of the back is not taken as touching. The press is released
when the left-arm lift starts.

**Intervention.** Until the right hand has held the patch, a new bbox (dragged in
the UI, or from the voice dialogue) makes the left fingertips retreat until they
are `RETREAT_M` off the back, along its normal with the hand's orientation kept.
If the right arm has moved more than 2 cm from where the episode started, it goes
back there. The policy then runs again, aiming at the new bbox. A bbox changed
while stopped is taken the same way on Start. Once the right hand has held the
patch, a new bbox is refused and the voice says so.

**Recovery.** Until then, a placement that fails makes the same retreat and retry:
the fingertips stopped on the back more than 5 cm from the target (where the
patch went on right they were 3.1-3.8 cm from it), or the wrist stalled away
from the target (moved under 1.5 cm in 4 s). After `RECOVER_MAX` retries the arms
go back and the episode ends as `fail`. Over the recorded runs this flags the four
failed ones (stopped 5.6-13.6 cm off the target, or stalled 11.8 cm off it) at
8-14 s, and none of the three where the patch went on.

The target for a retry is made from the head depth as it was at the episode's
Start, before the arms were in front of the back.

| Variable | Default | |
|---|---|---|
| `PLACE_PRESS` | on | press the left fingertips into the back |
| `PRESS_GAP_M` | 0.015 | command past the blocked fingertips, m (~5 N) |
| `RECOVER` | on | retreat and retry failed placements |
| `RECOVER_MAX` | 2 | retries per episode |
| `RETREAT_M` | 0.08 | how far off the back the left fingertips retreat, m |

## pi0.5

`POLICY=pi05` runs the pi0.5 policy trained in `training/pi05` (LeRobot pi0.5 with
a bbox token and AIRoA-0's proprio memory; see `training/pi05/README.md`):

```bash
POLICY=pi05 scripts/policy
# another checkpoint, or fp32 weights (~20 GB of VRAM instead of ~9 GB)
POLICY=pi05 PI05_CHECKPOINT=training/pi05/runs/<run>/stepN PI05_PRECISION=fp32 scripts/policy
```

- The checkpoint is one folder, `training/pi05/runs/<run>/stepN/`:
  `model.safetensors` (bf16 EMA weights, 8.3 GB), `config.json`,
  `policy_config.json` (normalization, instruction) and `tokenizer/`. Copy it from
  the training server to the same path; nothing is downloaded at start.
- The model and all preprocessing come from `training/pi05` itself
  (`policy.py`, imported by path like `small_flow.py`): head_left resized to
  224x126 with the bbox drawn (green, 2 px), wrist_right to 224x140, both
  letterboxed to 224x224; the prompt with the discretized state; the bbox token.
- **Proprio memory.** Every measured state (right 8 then left 8, whenever either
  arm's state arrives) goes into a 5 s buffer. Each inference takes its 10 past
  states at `PI05_HISTORY_HZ` (10 Hz: the last 1 s), each the latest state
  measured at or before its slot's time, with its true age, as in training. The
  memory is emptied when Start is pressed after the intro (a new episode, like
  frame 0 of a recorded one); Stop and Start again within the episode keep it.
- The left-arm lift (VLS) works with pi0.5 as with the small flow policy: the
  gradient guidance runs inside the same Euler schedule as LeRobot's sampler
  (with zero guidance the chunk is bit-identical to it).
- Defaults as for the small flow policy: re-plan every 10 steps, cross-fade
  0.15 s, speed 1, the same starting noise for every chunk (`POLICY_SEED`).
  Keep the speed at 1: the memory measures real time, and slower playback shows
  it motion slower than it was trained on.
- About 0.18 s per chunk on an H200 (bf16, 10 flow steps); expect more on an
  RTX 4090. The node logs the warm-up time when it loads.
- `.venv-policy` holds LeRobot 0.7.0 for pi0.5 by default. MolmoAct2's release code
  pins an older vendored LeRobot, so the two cannot share the environment:
  `WITH_MOLMOACT2=1 scripts/policy-setup` installs MolmoAct2's instead.

## MolmoAct2

`POLICY=molmoact2` (in the environment or `.env`) runs the fine-tuned MolmoAct2
instead of the small flow policy. It needs `WITH_MOLMOACT2=1 scripts/policy-setup`
(see pi0.5 above):

```bash
POLICY=molmoact2 scripts/policy
# another checkpoint
POLICY=molmoact2 MOLMOACT2_CHECKPOINT=training/molmoact2/checkpoints/<run>/stepN-merged scripts/policy
```

- The merged checkpoint (`stepN-merged/`: `config.yaml` and one fp32 `model*.pt`)
  is loaded by the release code's LeRobot policy (`lib/molmoact2/experiments`,
  a git submodule that `scripts/policy-setup` fetches).
- The weights are materialized in bf16 directly on the GPU, and the fp32 file is
  memory-mapped, not read into RAM: 11 GB of VRAM, about 10 s to load. Inference
  runs under bf16 autocast, as training (`amp_bf16`) did.
- Inputs, as in training: head_left with the bbox drawn on the full 1280x720
  image (green, 4 px, `molmoact2_patches.draw_bbox`) before the model resizes it,
  then wrist_right, the 16 measured joints, and the instruction exactly as
  trained, not normalized: "Apply the compress patch at the location marked by
  the green box.". Normalization tag `openarm_bimanual_bbox`.
- Style `robot_action` (the action expert straight from the VLM, no depth tokens
  generated). Training used it at weight 1.0 next to `robot_depth_action`.
  About 0.42 s per chunk on an RTX 4090 (0.55 s inside the dataflow).
- The grippers stay where the clutch had them at Start, for both policies. The
  demonstrations held them fixed, so their normalization range is zero, and
  MolmoAct2 returns about 0 for the right gripper instead of its -0.47.

MolmoAct2's consecutive chunks disagree more than the small flow policy's, so
with `POLICY=molmoact2` a new chunk is cross-faded in over 0.4 s (`BLEND_S`)
instead of 0.15 s. Measured offline on recorded frames, at the deployed timing
(chunk 16 steps old on arrival, re-planned every 10), the target changes by
0.16 rad (median, p90 0.35) when a chunk takes over, against 0.11 rad for the
small flow policy. Fresh noise for every chunk made that 0.24 rad, so the flow's
starting noise is the same for every inference (`POLICY_SEED`, default 0;
`random` for fresh noise). Do not re-plan less often (`EXECUTE_STEPS=20`): with
~0.55 s per inference the next chunk would arrive after the current one has run
out. If the gate still holds with `jump`, try `BLEND_S=0.6`.

The chunks can also be played slower than the 30 fps they were trained at: the
**実行速度** slider (and `POLICY_SPEED`) stretches each chunk in time, so the arm
follows the same path at a fraction of the speed. Re-planning still happens
every `EXECUTE_STEPS` / 30 s of wall time, and a changed speed takes effect
without moving the target. MolmoAct2 starts at 50%.

## Inputs to the network

Taken from `training/small_flow/small_flow.py` itself (imported by path), so the
model, the bbox drawing and the normalization are the trained ones:

- head_left: the ZED's JPEG decoded and converted BGR -> RGB (raw `bgra8` is
  also converted), resized to 256x144, bbox drawn on the resized image.
- wrist_right: RGB, 256x160.
- state: measured joints, right 8 then left 8.
- bbox: x1, y1, x2, y2 in head_left 1280x720 px.

The UI shows what the network sees (head with the bbox, wrist) at training
resolution.

## Settings (environment)

| Variable | Default | |
|---|---|---|
| `POLICY_CHECKPOINT` | `training/small_flow/runs/flow40k_v3/step20000.pt` | |
| `SMALL_FLOW_PY` | `training/small_flow/small_flow.py` | model code |
| `EXECUTE_STEPS` | 10 | chunk steps run before re-planning (1..29) |
| `FLOW_STEPS` | 10 | Euler steps per sample |
| `RETURN_SPEED` | 0.3 | rad/s when easing back to the clutch |
| `POLICY_UI_PORT` | 8010 | UI port (bound to 127.0.0.1) |
| `POLICY` | `small_flow` | or `pi05`, `molmoact2` |
| `PI05_CHECKPOINT` | `training/pi05/runs/pi05_bbox_mem/step20000` | a `stepN/` folder |
| `PI05_DIR` | `training/pi05` | model and preprocessing code |
| `PI05_PRECISION` | `bf16` | or `fp32` (~20 GB of VRAM) |
| `PI05_HISTORY_HZ` | 10 | interval of the proprio memory's 10 states, 5..15 Hz |
| `MOLMOACT2_CHECKPOINT` | `training/molmoact2/checkpoints/molmoact2-think-openarm-bbox-lora-h200/step2000-merged` | |
| `BLEND_S` | 0.15 (MolmoAct2 0.4) | seconds over which a new chunk is cross-faded in |
| `POLICY_SPEED` | 1 (MolmoAct2 0.5) | playback speed of the chunks; the UI's **実行速度** slider changes it live |
| `POLICY_SEED` | 0 | the flow's starting noise, the same for every chunk; `random` for fresh noise |

The node reads `.env` at the repository root when it starts. A variable already
set in the environment wins over `.env`, except `POLICY`,
`MOLMOACT2_CHECKPOINT` and the `PI05_*` settings, which the module passes empty
when they are unset so that `.env` can choose them.

## Tests

```bash
.venv-policy/bin/python -m pytest nodes/dora-openarm-policy/tests
```
