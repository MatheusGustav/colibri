#!/bin/bash
# Sobe o servidor (variáveis extras vêm do ambiente) e espera ficar pronto.
cd ~/Documentos/pessoal/colibri
COLI_MODEL=~/Models/qwen36_i4_gs64 Q36_PCACHE_DIR=$PWD/teste-cache/prefixos PILOT=1 nohup ./c/coli serve --port 8000 --ctx 8192 --cap 40 --no-think --model-id qwen36 >> teste-cache/servidor.log 2>&1 &
pid=$!
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null && { echo "pronto em ${i}s (pid $pid)"; exit 0; }
  kill -0 $pid 2>/dev/null || { echo "CAIU"; tail -5 teste-cache/servidor.log; exit 1; }
  sleep 1
done
echo "demorou demais"; exit 1
