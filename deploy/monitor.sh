#!/usr/bin/env bash
# Live GPU / CPU / RAM / vLLM monitor for RHEL-family hosts (RHEL, Rocky, Alma, Fedora).
# Prints a snapshot every INTERVAL seconds until you press Ctrl+C.
#
#   ./monitor.sh                       # default: 5 s, vLLM on localhost:8082
#   ./monitor.sh -p 8083 -i 2          # other port, 2 s refresh
#   ./monitor.sh -u http://10.0.0.5:8082
#   INTERVAL=2 VLLM_URL=http://localhost:8082 ./monitor.sh   # env vars still work
#
# Flags: -p PORT   vLLM port on localhost      -u URL   full vLLM base URL (wins over -p)
#        -i SECS   refresh interval            -h       this help
#
# Needs: nvidia-smi (NVIDIA driver). Optional: curl (vLLM metrics), podman or docker (container stats).

INTERVAL="${INTERVAL:-5}"
VLLM_URL="${VLLM_URL:-http://localhost:8082}"

while getopts "p:u:i:h" opt; do
  case "$opt" in
    p) VLLM_URL="http://localhost:$OPTARG" ;;
    u) VLLM_URL="${OPTARG%/}" ;;
    i) INTERVAL="$OPTARG" ;;
    h) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "usage: $0 [-p port] [-u url] [-i seconds] [-h]" >&2; exit 2 ;;
  esac
done
CTR_CLI="$(command -v podman || command -v docker || true)"

TMP=$(mktemp)
SCREEN=0; [ -t 1 ] && SCREEN=1
cleanup() {
  rm -f "$TMP"
  [ "$SCREEN" = 1 ] && printf '\033[?25h\033[?1049l'   # show cursor, leave the alternate screen
  printf '\033[0m[monitor] stopped.\n'
  exit 0
}
trap cleanup INT TERM
[ "$SCREEN" = 1 ] && printf '\033[?1049h\033[?25l'      # alternate screen + hide cursor

B=$'\033[1m'; D=$'\033[2m'; G=$'\033[32m'; Y=$'\033[33m'; R=$'\033[31m'; C=$'\033[36m'; N=$'\033[0m'

# colour a percentage: green <60, yellow <85, red otherwise
pc() { awk -v v="${1:-0}" -v g="$G" -v y="$Y" -v r="$R" -v n="$N" \
  'BEGIN{c=(v<60)?g:(v<85)?y:r; printf "%s%5.1f%%%s", c, v, n}'; }

# coloured bar, same thresholds as pc(): filled part coloured, empty part dim
bar() { awk -v v="${1:-0}" -v w=24 -v g="$G" -v y="$Y" -v r="$R" -v d="$D" -v n="$N" \
  'BEGIN{f=int(v*w/100+0.5); if(f>w)f=w; c=(v<60)?g:(v<85)?y:r; s=c; for(i=0;i<f;i++) s=s "█"; s=s n d; for(i=f;i<w;i++) s=s "░"; printf "%s%s", s, n}'; }

# section header: "── TITLE ─────────" padded to 78 columns
sec() { awk -v t="$1" -v c="$C" -v b="$B" -v n="$N" 'BEGIN{l=78-length(t)-4; s=""; for(i=0;i<l;i++) s=s "─"; printf "\n%s%s── %s%s%s %s%s%s\n", c, "", b, t, n, c, s, n}'; }

# CPU % over the interval from /proc/stat deltas
read -r _ u n s i io irq sirq st _ < /proc/stat
prev_total=$((u+n+s+i+io+irq+sirq+st)); prev_idle=$((i+io))

# vLLM counters for tokens/s
prev_prompt=""; prev_gen=""; prev_t=$(date +%s.%N)

metric() { # metric <regex> -> first matching sample value
  printf '%s\n' "$VLLM_METRICS" | awk -v re="$1" '$0 !~ /^#/ && $1 ~ re {print $NF; exit}'
}
msum() { # sum all label variants of a counter
  printf '%s\n' "$VLLM_METRICS" | awk -v re="$1" '$0 !~ /^#/ && $1 ~ re {s+=$NF} END{if(NR>=0) printf "%.0f", s}'
}

HAVE_SMI=1; command -v nvidia-smi >/dev/null 2>&1 || HAVE_SMI=0
[ "$HAVE_SMI" = 0 ] && echo "${Y}warning:${N} nvidia-smi not found, GPU section disabled (install the NVIDIA driver)."

while true; do
  sleep "$INTERVAL" &
  SLEEP_PID=$!
  now=$(date +%s.%N)

  {  # render this tick into $TMP, then redraw the screen in place
  # ---- CPU ----
  read -r _ u n s i io irq sirq st _ < /proc/stat
  total=$((u+n+s+i+io+irq+sirq+st)); idle=$((i+io))
  dt=$((total-prev_total)); di=$((idle-prev_idle))
  cpu=$(awk -v dt="$dt" -v di="$di" 'BEGIN{printf "%.1f", (dt>0)?100*(dt-di)/dt:0}')
  prev_total=$total; prev_idle=$idle
  read -r l1 l5 l15 _ < /proc/loadavg
  ncpu=$(nproc)

  # ---- RAM / swap ----
  read -r mt mu ma st_ su < <(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}/SwapTotal/{st=$2}/SwapFree/{sf=$2}
      END{printf "%.1f %.1f %.1f %.1f %.1f", t/1048576, (t-a)/1048576, a/1048576, st/1048576, (st-sf)/1048576}' /proc/meminfo)
  mp=$(awk -v u="$mu" -v t="$mt" 'BEGIN{printf "%.1f", (t>0)?100*u/t:0}')

  printf '%s%s  SYSTEM MONITOR%s  %s%s   refresh %ss   Ctrl+C to quit%s\n' "$B" "$(hostname -s)" "$N" "$D" "$(date '+%F %T')" "$INTERVAL" "$N"

  sec "System"
  printf ' %sCPU %s  %s %s   load %s %s %s  (%s cores)\n' "$B" "$N" "$(bar "$cpu")" "$(pc "$cpu")" "$l1" "$l5" "$l15" "$ncpu"
  printf ' %sRAM %s  %s %s   %s / %s GiB   %savail %s GiB, swap %s / %s GiB%s\n' "$B" "$N" "$(bar "$mp")" "$(pc "$mp")" "$mu" "$mt" "$D" "$ma" "$su" "$st_" "$N"

  # ---- GPU ----
  if [ "$HAVE_SMI" = 1 ]; then
    nvidia-smi --query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm,fan.speed,pstate \
      --format=csv,noheader,nounits 2>/dev/null | while IFS=, read -r idx name ug um mu_ mtot temp pw pl clk clkmax fan ps; do
        idx=${idx// /}; name=${name# }
        mp_=$(awk -v u="$mu_" -v t="$mtot" 'BEGIN{printf "%.1f", (t>0)?100*u/t:0}')
        sec "GPU $idx  ${name}"
        printf ' %sUtil%s  %s %s   %smem-bw %s%%   pstate %s%s\n' "$B" "$N" "$(bar "$ug")" "$(pc "$ug")" "$D" "${um// /}" "${ps// /}" "$N"
        printf ' %sVRAM%s  %s %s   %s / %s MiB\n' "$B" "$N" "$(bar "$mp_")" "$(pc "$mp_")" "${mu_// /}" "${mtot// /}"
        tc=$G; [ "${temp// /}" -ge 70 ] 2>/dev/null && tc=$Y; [ "${temp// /}" -ge 83 ] 2>/dev/null && tc=$R
        printf ' %sTemp%s  %s%s°C%s   %sPower%s %s / %s W   %sSM%s %s / %s MHz   %sFan%s %s%%\n' "$B" "$N" "$tc" "${temp// /}" "$N" "$B" "$N" "${pw// /}" "${pl// /}" "$B" "$N" "${clk// /}" "${clkmax// /}" "$B" "$N" "${fan// /}"
      done
    # throttling reasons (only shown when something is active)
    thr=$(nvidia-smi --query-gpu=clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
    thr_n=$(printf '%d' "$thr" 2>/dev/null || echo 0)
    [ $((thr_n & ~1)) -eq 0 ] && thr=""   # bit 0x1 = GPU idle, not a problem
    case "$thr" in ""|"[N/A]") ;; *) printf ' %s⚠ throttling: %s%s %s(nvidia-smi -q -d PERFORMANCE)%s\n' "$Y" "$thr" "$N" "$D" "$N";; esac
    # per-process VRAM
    procs=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null)
    if [ -n "$procs" ]; then
      printf ' %s%-8s %-44s %10s%s\n' "$D" "PID" "PROCESS" "VRAM" "$N"
      printf '%s\n' "$procs" | awk -F', *' '{n=$2; if(length(n)>44) n="…" substr(n,length(n)-42); printf " %-8s %-44s %6s MiB\n", $1, n, $3}'
    fi
  fi

  # ---- vLLM ----
  VLLM_METRICS=""
  if command -v curl >/dev/null 2>&1; then
    VLLM_METRICS=$(curl -fsS -m 2 "$VLLM_URL/metrics" 2>/dev/null)
  fi
  if [ -n "$VLLM_METRICS" ]; then
    run=$(metric '^vllm:num_requests_running');  wait=$(metric '^vllm:num_requests_waiting')
    kv=$(metric '^vllm:(kv|gpu)_cache_usage_perc')
    kvp=$(awk -v k="${kv:-0}" 'BEGIN{printf "%.1f", (k<=1)?k*100:k}')
    pt=$(msum '^vllm:prompt_tokens_total');       gt=$(msum '^vllm:generation_tokens_total')
    ph=$(msum '^vllm:prefix_cache_hits_total');   pq=$(msum '^vllm:prefix_cache_queries_total')
    dts=$(awk -v a="$now" -v b="$prev_t" 'BEGIN{printf "%.3f", a-b}')
    if [ -n "$prev_gen" ]; then
      pps=$(awk -v a="$pt" -v b="$prev_prompt" -v d="$dts" 'BEGIN{printf "%.1f", (d>0)?(a-b)/d:0}')
      gps=$(awk -v a="$gt" -v b="$prev_gen" -v d="$dts" 'BEGIN{printf "%.1f", (d>0)?(a-b)/d:0}')
    else pps="–"; gps="–"; fi
    prev_prompt=$pt; prev_gen=$gt; prev_t=$now
    hit=$(awk -v h="${ph:-0}" -v q="${pq:-0}" 'BEGIN{if(q>0) printf "%.1f%%", 100*h/q; else printf "–"}')
    sec "vLLM  $VLLM_URL"
    wc=$D; [ "${wait:-0}" != 0 ] && wc=$Y
    printf ' %sKV  %s  %s %s   %sprefix-cache hit%s %s\n' "$B" "$N" "$(bar "$kvp")" "$(pc "$kvp")" "$D" "$N" "$hit"
    printf ' %sReqs%s  %s running   %s%s waiting%s\n' "$B" "$N" "${run:-0}" "$wc" "${wait:-0}" "$N"
    printf ' %sTok/s%s prompt %s%s%s   generation %s%s%s   %s(totals %s in / %s out)%s\n' "$B" "$N" "$G" "$pps" "$N" "$G" "$gps" "$N" "$D" "${pt:-0}" "${gt:-0}" "$N"
  else
    sec "vLLM"
    printf ' %s●%s %sno metrics at %s/metrics (server down or starting)%s\n' "$R" "$N" "$D" "$VLLM_URL" "$N"
    prev_gen=""
  fi

  # ---- containers ----
  if [ -n "$CTR_CLI" ]; then
    ctr=$("$CTR_CLI" stats --no-stream --format '{{.Name}}  cpu {{.CPUPerc}}  mem {{.MemUsage}} ({{.MemPerc}})' 2>/dev/null)
    [ -n "$ctr" ] && { sec "Containers"; printf '%s\n' "$ctr" | sed 's/^/ /'; }
  fi

  } > "$TMP"

  if [ "$SCREEN" = 1 ]; then
    # cursor home, rewrite every line (clearing its old tail), then clear anything below
    printf '\033[H'; sed 's/$/\x1b[K/' "$TMP"; printf '\033[J'
  else
    cat "$TMP"; echo   # piped to a file: just append
  fi

  wait "$SLEEP_PID" 2>/dev/null   # keep the 5 s cadence; Ctrl+C interrupts here and the trap exits
done
