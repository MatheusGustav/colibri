#!/bin/bash
# Derruba o servidor e o motor pelo PID (sem pkill -f, que pega o próprio shell).
for p in $(ps -eo pid=,args= | awk '$2=="python3" && $3=="./c/coli" && $4=="serve"{print $1} $2 ~ /c\/qwen36$/{print $1}'); do kill $p; done
for i in $(seq 1 15); do ps -eo comm= | grep -qx qwen36 || { echo "derrubado"; exit 0; }; sleep 1; done
echo "ainda vivo"; exit 1
