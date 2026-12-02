#!/bin/bash
# Uso: mede.sh <rótulo> <cap> [VAR=valor ...] — espera a CPU esfriar, roda 64 tokens e resume.
cd ~/Documentos/pessoal/colibri
rot=$1; cap=$2; shift 2
for i in $(seq 1 90); do t=$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1); [ $((t/1000)) -lt 60 ] && break; sleep 2; done
env SNAP=$HOME/Models/qwen36_i4_gs64 TOK=$HOME/Models/qwen36_i4_gs64/tokenizer.json N_NEW=64 COLI_TIMERS=1 \
    Q36_HOT_DIR=$PWD/teste-cache/hot DUMP_LAYERS=teste-cache/d_$rot.bin "$@" \
    /usr/bin/time -f "PICO_KB %M" timeout 900 ./c/qwen36 $cap 4 teste-cache/prompt_medio.txt > teste-cache/o_$rot.txt 2>&1
ttft=$(grep -oP 'TTFT: \K[0-9.]+' teste-cache/o_$rot.txt)
tot=$(grep -oP 'Speed: [0-9.]+ tok/s \(\K[0-9.]+' teste-cache/o_$rot.txt)
echo "$rot: 1ª palavra ${ttft}s | resposta $(python3 -c "print(f'{63/($tot-$ttft):.2f}')") tokens/s | $(grep -oE 'moe_total +[0-9.]+ ms +[0-9.]+ ms/token' teste-cache/o_$rot.txt | awk '{print "moe", $4, "ms/token"}') | $(grep -oE 'hit rate: [0-9.]+%' teste-cache/o_$rot.txt) | pico $(( $(grep -oP "PICO_KB \K[0-9]+" teste-cache/o_$rot.txt)/1024 )) MB | texto $(sed -n '/^Text :/,/^TTFT/p' teste-cache/o_$rot.txt | grep -vE '^TTFT|int4 packed' | sed -E 's/^Text : //; s/\[timers\] window:.*$//' | md5sum | cut -c1-8)"
