#!/usr/bin/env bash
# ============================================================================
# switch-media.sh — MEDIA MODE: GLM cluster out, media stack in.  (v2)
# Spark1 (head, 10.200.0.1): text  = Qwen3.8-Flash-Next (vLLM TP1, :8888)
# Spark2 (10.200.0.2):       image = Qwen-Image-2.1-Turbo (:8030)
#                             tts   = Chatterbox          (:8020)
#                             music = YuE2-3B (CLI) / ACE-Step (:8001, MUSIC_ENGINE)
#   MEDIA_VIDEO=1 ./switch-media.sh switch   # VIDEO TAKEOVER: MiniMax H3 (:8040)
#                                            #   replaces image+tts; music stays
#
#   ./switch-media.sh status      # lanes, ports, weights, GLM state
#   ./switch-media.sh download    # GATED heavy I/O — GLM must be DOWN (or FORCE_DOWNLOAD=1)
#   ./switch-media.sh switch      # stop GLM -> download -> launch DEFAULT set -> health
#   ./switch-media.sh video       # swap-in: stop image+tts, MiniMax H3 owns spark2
#   ./switch-media.sh unvideo     # swap back: H3 down, image+tts return
#   ./switch-media.sh stop        # stop media lanes (GLM stays down)
#   ./switch-media.sh rollback    # stop media lanes, GLM cluster back up
#
# Defaults (locked 2026-10-12, per James):
#   TEXT   qwen3.8-flash-next  Mia-AiLab/Qwen3.8-Flash-Next-NVFP4   :8888  spark1
#   IMAGE  qwen-image-2.1-turbo Qwen/Qwen-Image-2.1-Turbo           :8030  spark2
#   TTS    chatterbox          ResembleAI/chatterbox (MIT)          :8020  spark2
#   MUSIC  yue2-3b             m-a-p/YuE2-3B (staged CLI)  | alt: ace-step :8001 head
#   VIDEO  minimax-h3          MiniMaxAI/MiniMax-H3 (Community Lic; US/EU/UK/KR need
#                              free form at platform.minimax.io/h3-license — Canada exempt)
#                              768p open weights, <=15s, native stereo audio
# Video rule: MiniMax H3 (33B) needs most of spark2 -> it REPLACES image+tts
#   when swapped in. Not designed to coexist with them.
# ============================================================================
set -euo pipefail

HEAD_IP="10.200.0.1"; WORKER="10.200.0.2"
GLM_DIR="/home/jaita/src/GLM-5.3-Flash-EXL3-2x-DGX-Sparks"
QWEN_DIR="/home/jaita/src/qwen38-flash-next-mia-262k"
ACE_DIR="/home/jaita/ace-step"
YUE2_DIR="/home/jaita/yue2"
MEDIA_ROOT="/home/jaita/media"
IMG_DIR="$MEDIA_ROOT/qwen-image-2.1-turbo"
TTS_DIR="$MEDIA_ROOT/chatterbox"
VID_DIR="$MEDIA_ROOT/minimax-h3"
LOGD="$MEDIA_ROOT/logs"
mkdir -p "$LOGD"
export HF_HOME=/home/jaita/models/hf

glm_up()  { curl -s -m 3 "http://127.0.0.1:8000/v1/models" >/dev/null 2>&1; }
up()      { curl -s -m 2 "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1 || curl -s -m 2 "http://127.0.0.1:$1/health" >/dev/null 2>&1; }
port_up() { nc -z -w1 127.0.0.1 "$1" >/dev/null 2>&1; }

glm_stop() {
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^dsv41-serve$'; then
    echo ">> stopping dsv41 TP2 lane (media mode takes both boxes)"
    ( cd /home/jaita/dsv41_recipe && HEAD=10.200.0.1 WORKER=10.200.0.2 ./scripts/launch/dsv41_tp2.sh down )
    for i in $(seq 1 20); do glm_up || break; sleep 5; done
    if glm_up; then echo "!! dsv41 still answering on :8000 — ABORT"; exit 1; fi
    echo ">> dsv41 down"
  elif glm_up; then
    echo ">> stopping GLM cluster (media mode takes both boxes)"
    ( cd "$GLM_DIR" && ./stop.sh ); sleep 5
  else echo ">> :8000 already free"; fi
}
glm_start() {
  if glm_up; then echo ">> GLM already up"; else
    ( cd "$GLM_DIR" && nohup ./start.sh > "/tmp/glm-restore-media-$(date +%m%d-%H%M).log" 2>&1 ) \
      && echo ">> GLM start.sh launched (tail /tmp/glm-restore-media-*.log)"
  fi
}

# ---------------- lane launchers (GLM down, weights staged) ----------------
start_text() {
  echo ">> [text] Qwen3.8-Flash-Next on head :8888"
  ( cd "$QWEN_DIR" && nohup ./start.sh > "$LOGD/qwen-flash.log" 2>&1 & )
}
start_tts() {
  echo ">> [tts] Chatterbox on spark2 :8020"
  ssh -o BatchMode=yes "$WORKER" "
    cd $YUE2_DIR && . .venv/bin/activate
    nohup python $MEDIA_ROOT/chatterbox_server.py --host 0.0.0.0 --port 8020 \
      > $LOGD/chatterbox.log 2>&1 & "
}
start_image() {
  echo ">> [image] Qwen-Image-2.1-Turbo on spark2 :8030"
  ssh -o BatchMode=yes "$WORKER" "
    cd $YUE2_DIR && . .venv/bin/activate
    nohup python $MEDIA_ROOT/qwen_image_server.py --host 0.0.0.0 --port 8030 --model-dir $IMG_DIR \
      > $LOGD/qwen-image.log 2>&1 & "
}
start_video() {
  echo ">> [video] MiniMax H3 on spark2 :8040 — VIDEO TAKEOVER (image+tts stopped)"
  stop_tts; stop_image
  ssh -o BatchMode=yes "$WORKER" "
    cd $YUE2_DIR && . .venv/bin/activate
    nohup python $MEDIA_ROOT/minimax_h3_server.py --host 0.0.0.0 --port 8040 --model-dir $VID_DIR \
      > $LOGD/minimax-h3.log 2>&1 & "
}
start_music() {
  if [ "${MUSIC_ENGINE:-yue2}" = "ace-step" ]; then
    echo ">> [music] ACE-Step v1.5 on head :8001 (conda env)"
    ( cd "$ACE_DIR" && nohup ./run_api_server.sh > "$LOGD/acestep.log" 2>&1 & )
  else
    echo ">> [music] YuE2-3B on spark2 — CLI app (no daemon):"
    echo "    ssh $WORKER 'cd $YUE2_DIR && . .venv/bin/activate && yue2 generate --model /home/jaita/models/yue2/YuE2-3B --vae /home/jaita/models/yue2/YuE2-Vae --device cuda --style ... --lyrics ... --output outputs/<name>'"
  fi
}
stop_tts()    { ssh -o BatchMode=yes "$WORKER" "pkill -f 'chatterbox_server' 2>/dev/null || true"; echo ">> [tts] stopped"; }
stop_image()  { ssh -o BatchMode=yes "$WORKER" "pkill -f 'qwen_image_server' 2>/dev/null || true"; echo ">> [image] stopped"; }
stop_video()  { ssh -o BatchMode=yes "$WORKER" "pkill -f 'minimax_h3_server' 2>/dev/null || true"; echo ">> [video] stopped"; }

# ---------------- gated downloads (GLM must be down) -----------------------
download_all() {
  if glm_up && [ "${FORCE_DOWNLOAD:-0}" != "1" ]; then
    echo "REFUSED: GLM is serving. Heavy I/O beside a GPU job = GB10 silent-death trap."
    echo "Run: ./switch-media.sh switch   (downloads happen there, GLM stopped)"
    exit 1
  fi
  echo "== downloads =="
  if [ ! -d "$TTS_DIR/weights" ] && [ ! -f "$TTS_DIR/.done" ]; then
    echo ">> chatterbox (~3 GB)"
    ssh -o BatchMode=yes "$WORKER" "/home/jaita/yue2/.venv/bin/hf download ResembleAI/chatterbox --local-dir '$TTS_DIR/weights' --max-workers 8 2>&1 | tail -1 && touch '$TTS_DIR/.done'"
  else echo ">> tts weights present"; fi
  if [ ! -d "$IMG_DIR/transformer" ]; then
    echo ">> Qwen-Image-2.1-Turbo (~40-60 GB)"
    ssh -o BatchMode=yes "$WORKER" "/home/jaita/yue2/.venv/bin/hf download Qwen/Qwen-Image-2.1-Turbo --local-dir '$IMG_DIR' --max-workers 8 2>&1 | tail -1"
  else echo ">> image weights present"; fi
  if [ "${MEDIA_VIDEO:-0}" = "1" ] && [ ! -d "$VID_DIR/FL2VA" ] && [ ! -d "$VID_DIR/Ref2VA" ]; then
    echo ">> MiniMax H3 — full checkpoint incl. diffusers format (~100+ GB)"
    hf download MiniMaxAI/MiniMax-H3 --local-dir "$VID_DIR" 2>&1 | tail -1
  fi
  echo ">> spark2 pip deps (chatterbox, imageio, diffusers)"
  ssh -o BatchMode=yes "$WORKER" "cd $YUE2_DIR && . .venv/bin/activate && \
    pip install -q chatterbox-tts soundfile imageio imageio-ffmpeg fastapi uvicorn 2>&1 | tail -1 && \
    (python -c 'import diffusers' 2>/dev/null || pip install -q 'diffusers>=0.41' 2>&1 | tail -1)"
}

cmd="${1:-status}"
case "$cmd" in

status)
  echo "== MEDIA MODE status $(date +%H:%M) =="
  echo "-- live lanes --"
  glm_up && echo "  GLM   :8000 (cluster) UP — media lanes must wait" || echo "  GLM   :8000 down"
  port_up 8888 && echo "  text  qwen3.8-flash :8888 UP" || echo "  text  :8888 down"
  port_up 8020 && echo "  tts   chatterbox    :8020 UP" || echo "  tts   :8020 down"
  port_up 8030 && echo "  image qwen-image    :8030 UP" || echo "  image :8030 down"
  port_up 8040 && echo "  video minimax-h3    :8040 UP (TAKEOVER MODE)" || echo "  video :8040 down"
  port_up 8001 && echo "  music ace-step      :8001 UP" || echo "  music yue2 CLI (no daemon) / ace-step :8001 down"
  echo "-- staged weights (spark2 $MEDIA_ROOT) --"
  ssh -o BatchMode=yes -o ConnectTimeout=4 "$WORKER" "
    du -sh $TTS_DIR 2>/dev/null | sed 's/^/  tts:   /' || echo '  tts:   not downloaded';
    du -sh $IMG_DIR 2>/dev/null | sed 's/^/  image: /' || echo '  image: not downloaded';
    du -sh $VID_DIR 2>/dev/null | sed 's/^/  video: /' || echo '  video: not downloaded (MEDIA_VIDEO=1 switch)';
    du -sh /home/jaita/models/yue2/YuE2-3B 2>/dev/null | sed 's/^/  music: yue2 /'" 2>/dev/null || echo "  (spark2 unreachable)"
  du -sh "$ACE_DIR/checkpoints" 2>/dev/null | sed 's/^/  music: ace-step (head) /'
  echo "-- helpers on spark2 --"
  ssh -o BatchMode=yes -o ConnectTimeout=4 "$WORKER" "ls $MEDIA_ROOT/*.py 2>/dev/null" 2>/dev/null | sed 's/^/  /' || echo "  (wrappers not staged)"
  echo "-- disk head/spark2 --"
  df -h / | tail -1 | awk '{print "  head:   avail "$4}'
  ssh -o BatchMode=yes -o ConnectTimeout=4 "$WORKER" "df -h / | tail -1" 2>/dev/null | awk '{print "  spark2: avail "$4}'
  echo "-- hermes wiring when live --"
  echo "  text provider: base_url http://$HEAD_IP:8888/v1  model qwen3.8-flash-next"
  echo "  media APIs:    http://$WORKER:{8020 tts, 8030 image, 8040 video}"
  ;;

download)
  download_all
  ;;

switch)
  echo "THIS STOPS THE GLM CLUSTER and brings up media DEFAULT set: text + image + tts + music."
  [ "${MEDIA_VIDEO:-0}" = "1" ] && echo "MEDIA_VIDEO=1: MiniMax H3 video will REPLACE image+tts on spark2."
  read -r -p "Type MEDIA to confirm: " c; [ "$c" = "MEDIA" ] || { echo "aborted"; exit 1; }
  glm_stop
  download_all
  echo "== launching lanes =="
  start_text
  if [ "${MEDIA_VIDEO:-0}" = "1" ]; then start_video; else start_tts; start_image; fi
  start_music
  echo "== waiting 20s for lanes to bind =="
  sleep 20
  "$0" status
  echo "== MEDIA MODE UP (rollback: $0 rollback) =="
  ;;

video)
  # swap-in: video takeover of spark2. Requires weights staged (download first).
  glm_up && { echo "GLM is up — run 'switch' first (or ensure weights staged and GLM down)"; exit 1; }
  [ -d "$VID_DIR" ] || { echo "H3 weights not staged — run: MEDIA_VIDEO=1 $0 switch"; exit 1; }
  start_video
  sleep 5; "$0" status | grep -E "video|image|tts"
  ;;

unvideo)
  # swap back: H3 down, image+tts return
  stop_video
  start_tts; start_image
  sleep 5; "$0" status | grep -E "video|image|tts"
  ;;

stop)
  echo ">> stopping media lanes"
  ( cd "$QWEN_DIR" && [ -f stop.sh ] && ./stop.sh ) 2>/dev/null || pkill -f "vllm serve.*qwen" 2>/dev/null || true
  stop_tts; stop_image; stop_video
  ( cd "$ACE_DIR" && ./close_api_server.sh --force ) 2>/dev/null || true
  echo ">> media lanes stopped (GLM still down — use rollback)"
  ;;

rollback)
  echo ">> media down, GLM up"
  "$0" stop || true
  sleep 2
  glm_start
  echo ">> note: media weights stay on disk (reclaim: move $MEDIA_ROOT to trash manually)"
  ;;

*)
  echo "usage: $0 {status|download|switch|video|unvideo|stop|rollback}"; exit 2
  ;;
esac
