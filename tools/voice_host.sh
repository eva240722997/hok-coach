#!/bin/bash
# Puts the coach's voice model on another Mac of the house, to do the work there:
#
#     tools/voice_host.sh user@name.local            # install, or bring up to date
#     tools/voice_host.sh user@name.local remove     # stop it and take it away (the model too)
#
# The other Mac needs Apple Silicon, Remote Login on, and this Mac's SSH key allowed
# for that user: no password is asked for or used, and nothing needs sudo. Everything
# goes into ~/hok-voice there, plus one LaunchAgent, which keeps the program running
# while that user is logged in; it waits without the model in memory until the coach
# asks (the page's button, or `uv run hok voice start`).
#
# The model is copied from this Mac's Hugging Face cache, so this Mac must have run the
# voice once (`uv run hok voice`). The other Mac fetches only Python and the program's
# packages (PyPI, about 1 GB), once. No clip is copied but a stand-in named with
# VOICE_CLIP=<name in data/voice>: the voices stay here and go with each sentence.
#
# Then start the coach with HOK_VOICE_URL=http://name.local:8793 .
set -euo pipefail

HOST="${1:?usage: tools/voice_host.sh user@name.local [remove]}"
WHAT="${2:-install}"
PORT="${VOICE_PORT:-8793}"
REPO="${VOICE_MODEL:-mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16}"
LABEL=com.hok-coach.voice
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=8)
there() { "${SSH[@]}" "$HOST" "$@"; }

there true || { echo "cannot log in to $HOST with this Mac's key (Remote Login on? key allowed: ssh-copy-id $HOST)"; exit 1; }

if [ "$WHAT" = remove ]; then
  there "launchctl bootout gui/\$(id -u)/$LABEL 2>/dev/null; rm -f ~/Library/LaunchAgents/$LABEL.plist; rm -rf ~/hok-voice"
  echo "removed from $HOST: the LaunchAgent and ~/hok-voice. Python and the packages stay in the cache of uv there (~/.cache/uv, ~/.local/share/uv)"
  exit 0
fi

[ "$(there uname -sm)" = "Darwin arm64" ] || { echo "$HOST is not a Mac with Apple Silicon: the model runs through MLX"; exit 1; }

# the model: a plain folder there, read from this Mac's cache through its links
SNAP="$(/bin/ls -d "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--${REPO//\//--}"/snapshots/*/ 2>/dev/null | head -1)"
[ -n "$SNAP" ] && [ -f "$SNAP/model.safetensors" ] || { echo "the model is not in this Mac's cache yet: run the voice here once (uv run hok voice)"; exit 1; }
MODEL="hok-voice/${REPO##*/}"

there "mkdir -p ~/hok-voice/bin ~/hok-voice/voices ~/$MODEL ~/Library/LaunchAgents"
echo "the model ($(du -shL "$SNAP" | cut -f1)) ..."
rsync -aL --partial -e "${SSH[*]}" "$SNAP" "$HOST:$MODEL/"
rsync -a -e "${SSH[*]}" "$HERE/tools/qwen_voice.py" "$HOST:hok-voice/qwen_voice.py"
there '[ -x ~/hok-voice/bin/uv ]' || rsync -aL -e "${SSH[*]}" "$(command -v uv)" "$HOST:hok-voice/bin/uv"
if [ -n "${VOICE_CLIP:-}" ]; then
  for f in "$HERE/data/voice/$VOICE_CLIP".*; do
    case "$f" in *.wav | *.mp3 | *.m4a | *.flac | *.txt) rsync -a -e "${SSH[*]}" "$f" "$HOST:hok-voice/voices/" ;; esac
  done
fi

echo "Python and the packages (fetched there once) ..."
there 'cd ~/hok-voice && bin/uv run --quiet --script qwen_voice.py --help > /dev/null'

AT="$(there 'printf %s "$HOME"')/hok-voice"  # launchd wants whole paths
there "cat > ~/Library/LaunchAgents/$LABEL.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$AT/bin/uv</string><string>run</string><string>--offline</string><string>--script</string><string>$AT/qwen_voice.py</string>
    <string>--lan</string><string>--standby</string>
    <string>--port</string><string>$PORT</string>
    <string>--voices</string><string>$AT/voices</string>
    <string>--model</string><string>$AT/${REPO##*/}</string>
  </array>
  <key>WorkingDirectory</key><string>$AT</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>HF_HUB_OFFLINE</key><string>1</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>$AT/service.log</string>
  <key>StandardErrorPath</key><string>$AT/service.log</string>
</dict>
</plist>
PLIST
there "plutil -lint ~/Library/LaunchAgents/$LABEL.plist > /dev/null || exit 1; launchctl bootout gui/\$(id -u)/$LABEL 2>/dev/null; for i in 1 2 3 4 5 6 7 8; do launchctl print gui/\$(id -u)/$LABEL > /dev/null 2>&1 || break; sleep 1; done; launchctl bootstrap gui/\$(id -u) ~/Library/LaunchAgents/$LABEL.plist" || {
  echo "the LaunchAgent did not load: is that user logged in at the Mac itself? (it runs in their session)"
  exit 1
}

NAME="${HOST#*@}"
for _ in $(seq 20); do
  SAID="$(curl -fsS -m 3 "http://$NAME:$PORT/voices" 2>/dev/null)" && break
  sleep 1
done
[ -n "${SAID:-}" ] || { echo "it is installed, but http://$NAME:$PORT/voices does not answer from here; its log: ssh $HOST tail hok-voice/service.log"; exit 1; }
echo "$SAID"
echo "running on $NAME, waiting without the model in memory. Start the coach with HOK_VOICE_URL=http://$NAME:$PORT"
