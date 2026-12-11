"""LoRA / QLoRA supervised fine-tune (GPU PC only; not run on the dev PC).

    python -m ganitguru.finetune.prepare --generate 60000 --out data/sft
    python -m ganitguru.finetune.train_lora --config configs/finetune.yaml
    python -m ganitguru.finetune.train_lora --config configs/finetune.yaml --smoke   # 20 steps, tiny data

Loss is on the assistant reply only (prompt-completion format). A time budget stops the run cleanly
and saves the adapter, so an overnight run always leaves a usable checkpoint. The adapter, the tokenizer
and run_info.json (config, versions, timings, final losses) are written to output_dir/final.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import yaml


def load_cfg(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def to_prompt_completion(rec: dict) -> dict:
    msgs = rec["messages"]
    return {"prompt": msgs[:-1], "completion": msgs[-1:]}


def main():  # pragma: no cover - needs a GPU and the training stack
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/finetune.yaml")
    ap.add_argument("--smoke", action="store_true", help="20 steps on 200 rows to check the setup")
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in output_dir")
    a = ap.parse_args()
    cfg = load_cfg(a.config)

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    out = Path(cfg["output_dir"] + ("_smoke" if a.smoke else ""))
    t0 = time.time()
    budget_s = float(cfg["train"].get("time_budget_hours", 0)) * 3600

    class TimeBudget(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if budget_s and time.time() - t0 > budget_s:
                control.should_save = True
                control.should_training_stop = True
            return control

    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=dtype) if cfg.get("load_in_4bit") else None
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=quant, torch_dtype=dtype,
                                                 device_map="auto")
    model.config.use_cache = False

    ds = load_dataset("json", data_files={"train": cfg["data"]["train"], "val": cfg["data"]["val"]})
    ds = ds.map(to_prompt_completion, remove_columns=ds["train"].column_names)
    train, val = ds["train"], ds["val"].select(range(min(len(ds["val"]), cfg["data"].get("max_val_rows", 500))))
    if a.smoke:
        train, val = train.select(range(min(200, len(train)))), val.select(range(min(20, len(val))))

    t = cfg["train"]
    args = SFTConfig(
        output_dir=str(out), num_train_epochs=t["epochs"], max_steps=20 if a.smoke else t.get("max_steps", -1),
        per_device_train_batch_size=t["per_device_batch_size"], per_device_eval_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=1 if a.smoke else t["grad_accum"], learning_rate=t["lr"],
        warmup_ratio=t["warmup_ratio"], lr_scheduler_type=t["lr_scheduler"], logging_steps=t["logging_steps"],
        eval_strategy="steps", eval_steps=10 if a.smoke else t["eval_steps"], save_steps=t["save_steps"],
        save_total_limit=3, bf16=bf16, fp16=not bf16, gradient_checkpointing=True, seed=t["seed"],
        max_length=cfg["max_seq_length"], completion_only_loss=True, report_to="none",
    )
    lora = LoraConfig(r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["alpha"], lora_dropout=cfg["lora"]["dropout"],
                      target_modules=cfg["lora"]["target_modules"], task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=args, train_dataset=train, eval_dataset=val, peft_config=lora,
                         processing_class=tok, callbacks=[TimeBudget()])
    trainer.train(resume_from_checkpoint=a.resume or None)
    final = out / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    import peft
    import transformers
    import trl
    hist = trainer.state.log_history
    info = {"config": cfg, "smoke": a.smoke, "minutes": round((time.time() - t0) / 60, 1),
            "steps": trainer.state.global_step, "stopped_by_time_budget": bool(budget_s and time.time() - t0 > budget_s),
            "last_train_loss": next((h["loss"] for h in reversed(hist) if "loss" in h), None),
            "last_eval_loss": next((h["eval_loss"] for h in reversed(hist) if "eval_loss" in h), None),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__, "trl": trl.__version__, "python": platform.python_version()}}
    (final / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("minutes", "steps", "last_train_loss", "last_eval_loss")}))


if __name__ == "__main__":
    main()
