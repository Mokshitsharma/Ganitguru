#!/usr/bin/env bash
# Merged HF model -> GGUF (f16) -> Q4_K_M, for CPU serving with llama.cpp. Run on the GPU PC (any PC works, it is CPU-bound).
#   bash scripts/export_gguf.sh checkpoints/merged_qwen_math_1p5b checkpoints/gguf qwen-math-1p5b-ft
# Needs a llama.cpp checkout and build: git clone https://github.com/ggml-org/llama.cpp && cmake -B build && cmake --build build -j
set -euo pipefail
MERGED=${1:?merged model dir}; OUT=${2:-checkpoints/gguf}; NAME=${3:-model}; LLAMA=${LLAMA_CPP:-../llama.cpp}
mkdir -p "$OUT"
python "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype f16 --outfile "$OUT/$NAME-f16.gguf"
"$LLAMA/build/bin/llama-quantize" "$OUT/$NAME-f16.gguf" "$OUT/$NAME-Q4_K_M.gguf" Q4_K_M
"$LLAMA/build/bin/llama-quantize" "$OUT/$NAME-f16.gguf" "$OUT/$NAME-Q8_0.gguf" Q8_0
ls -lh "$OUT"
echo "Serve:  $LLAMA/build/bin/llama-server -m $OUT/$NAME-Q4_K_M.gguf --port 8080 -c 2048 -np 4"
echo "Bench:  python scripts/bench_serving.py --base-url http://127.0.0.1:8080/v1 --model $NAME-Q4_K_M --concurrency 1 4"
echo "Eval:   python -m ganitguru.eval.model_eval --solver openai --base-url http://127.0.0.1:8080/v1 --model $NAME-Q4_K_M --name ${NAME}_q4"
