#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=h3_cpp/build/fl2va_dit_q6k_q8.gguf
[[ ! -e "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 2; }
available=$(df -B1 --output=avail . | tail -n 1)
(( available >= 40000000000 )) || { echo "Need at least 40 GB free" >&2; exit 3; }
time work/upstream/sdrelease/bin/sd-cli.exe -M convert -m models/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json -t 4 --type q8_0 --tensor-type-rules 'token_refiner=bf16,time_embedder=f32,patch_proj=bf16,text_proj=bf16,blocks[.][0-9]+[.](attn|mlp)[.].*weight$=q6_K' -o "$out"
