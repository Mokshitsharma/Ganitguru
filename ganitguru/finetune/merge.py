"""Merge a LoRA adapter into its base model (full-precision weights), ready for GGUF conversion.

    python -m ganitguru.finetune.merge --base Qwen/Qwen2.5-Math-1.5B-Instruct \
        --adapter checkpoints/lora_qwen_math_1p5b/final --out checkpoints/merged_qwen_math_1p5b
Then see scripts/export_gguf.sh.
"""
from __future__ import annotations

import argparse


def main():  # pragma: no cover - GPU PC
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16, device_map="cpu")
    m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload()
    m.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.adapter).save_pretrained(a.out)
    print("merged ->", a.out)


if __name__ == "__main__":
    main()
