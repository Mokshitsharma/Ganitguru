"""GRPO on the SFT model with verifier rewards (GPU PC only; not run on the dev PC).

    python -m ganitguru.rl.data --n 8000 --weights results/model_eval/qwen_ft.json
    python -m ganitguru.rl.train_grpo --config configs/grpo.yaml            # --smoke for 10 steps
Afterwards evaluate exactly like Phase 3 (ganitguru.eval.model_eval --solver hf --adapter <out>/final)
and report before/after per set and for the weak chapters.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from .reward import grpo_reward


def main():  # pragma: no cover - needs a GPU and the training stack
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo.yaml")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    t0 = time.time()
    budget = float(cfg["train"].get("time_budget_hours", 0)) * 3600
    out = Path(cfg["output_dir"] + ("_smoke" if a.smoke else ""))

    class TimeBudget(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if budget and time.time() - t0 > budget:
                control.should_save = control.should_training_stop = True
            return control

    tok = AutoTokenizer.from_pretrained(cfg["sft_adapter"] or cfg["base_model"])
    tok.pad_token = tok.pad_token or tok.eos_token
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    # merge the SFT adapter in full precision, then quantise for RL with a fresh LoRA on top
    base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype=dtype, device_map="auto")
    if cfg.get("sft_adapter"):
        base = PeftModel.from_pretrained(base, cfg["sft_adapter"]).merge_and_unload()
        merged = out / "sft_merged"
        base.save_pretrained(merged)
        tok.save_pretrained(merged)
        del base
        torch.cuda.empty_cache()
        model_path = str(merged)
    else:
        model_path = cfg["base_model"]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype) \
        if cfg.get("load_in_4bit") else None
    model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quant, torch_dtype=dtype,
                                                 device_map="auto")

    ds = load_dataset("json", data_files=cfg["prompts"])["train"]
    if a.smoke:
        ds = ds.select(range(min(64, len(ds))))
    t = cfg["train"]
    args = GRPOConfig(
        output_dir=str(out), learning_rate=t["lr"], per_device_train_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["grad_accum"], max_steps=10 if a.smoke else t["max_steps"],
        num_generations=cfg["num_generations"], max_prompt_length=cfg["max_prompt_length"],
        max_completion_length=cfg["max_completion_length"], beta=t["beta"], temperature=t["temperature"],
        logging_steps=t["logging_steps"], save_steps=t["save_steps"], bf16=bf16, fp16=not bf16,
        gradient_checkpointing=True, seed=t["seed"], report_to="none",
    )
    lora = LoraConfig(r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["alpha"], lora_dropout=cfg["lora"]["dropout"],
                      target_modules=cfg["lora"]["target_modules"], task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=model, reward_funcs=grpo_reward, args=args, train_dataset=ds,
                          processing_class=tok, peft_config=lora, callbacks=[TimeBudget()])
    trainer.train()
    final = out / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    hist = trainer.state.log_history
    rewards = [h["reward"] for h in hist if "reward" in h]
    info = {"config": cfg, "smoke": a.smoke, "minutes": round((time.time() - t0) / 60, 1),
            "steps": trainer.state.global_step, "reward_first": rewards[:5], "reward_last": rewards[-5:],
            "base_for_eval": model_path}
    (final / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("minutes", "steps", "reward_first", "reward_last")}))


if __name__ == "__main__":
    main()
