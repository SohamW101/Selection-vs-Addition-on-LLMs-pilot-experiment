"""
LoRA fine-tuning — CONTENT-TARGET version.

Why this is a rewrite vs Phase 3
--------------------------------
Phase 3 trained LoRA on a single-token target: the option letter. The full
training sequence was

    prompt + " " + letter + eos
    labels = [-100, ..., -100, letter_id, eos_id]

This makes LoRA a 4-way letter classifier conditioned on the question. The
domain content is in the prompt but the loss gradient with respect to the
prompt is the same regardless of what the correct answer's actual text is.
At N=20, with rank 16 on all attention+MLP modules, this trivially overfits
the empirical letter prior — which is why the Phase 3 plot shows LoRA at
+2pp over baseline at N=20 already and flat by N=100.

Phase 4 trains on the *option text*:

    prompt + " " + option_text + eos
    labels = [-100, ..., -100, option_text_token_ids..., eos_id]

This makes LoRA learn the conditional probability of the correct answer's
content given the question, which is what we actually want it to do.

Three further consequences:
  - The letter_prior_kl regulariser from Phase 3 is removed. It was a patch
    for the letter-target failure mode; that failure mode does not exist
    with content-target training.
  - The KL regulariser parameter is silently ignored if present in the
    config (so old configs don't crash).
  - The eval-time scorer in src/eval.py *also* scores by content (see eval.py
    header). Training target and scoring target are now consistent — Phase 3
    had a subtle mismatch: training was on letter, scoring was on letter,
    but the LoRA model could update everything between, so the apparent
    LoRA "improvement" was really "LoRA learned to fit the conditional
    letter distribution given the question class".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    Trainer, TrainingArguments, EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, TaskType

from .data import MCQExample, format_train_content_target


# ---- Dataset for causal-LM CONTENT-target supervision --------------------

@dataclass
class _Tok:
    input_ids: List[int]
    labels: List[int]
    attention_mask: List[int]


class _MCQContentDataset(Dataset):
    """
    Each item supervises the option-text tokens (+ eos) for the correct
    option, with the prompt masked out via -100 labels. The letter is part
    of the prompt and is NOT supervised.
    """

    def __init__(self, examples, tokenizer, dataset_name, max_seq_len):
        self.examples = list(examples)
        self.tok = tokenizer
        self.dataset_name = dataset_name
        self.max_seq_len = max_seq_len
        self._cache: List[_Tok] = []
        for ex in self.examples:
            self._cache.append(self._encode(ex))

    def _encode(self, ex: MCQExample) -> _Tok:
        prompt, continuation = format_train_content_target(ex, self.dataset_name)

        prompt_ids = self.tok(prompt, add_special_tokens=True,
                              truncation=True, max_length=self.max_seq_len - 32,
                              return_attention_mask=False)["input_ids"]
        cont_ids = self.tok(continuation, add_special_tokens=False,
                            return_attention_mask=False)["input_ids"]
        if self.tok.eos_token_id is not None:
            cont_ids = cont_ids + [self.tok.eos_token_id]

        input_ids = prompt_ids + cont_ids
        labels = [-100] * len(prompt_ids) + list(cont_ids)
        attention_mask = [1] * len(input_ids)

        if len(input_ids) > self.max_seq_len:
            # If the *prompt* is too long, truncate from the left side of the
            # prompt — never truncate the continuation (we need the gradient
            # signal on the option text intact).
            cut = len(input_ids) - self.max_seq_len
            input_ids = input_ids[cut:]
            labels = labels[cut:]
            attention_mask = attention_mask[cut:]

        return _Tok(input_ids=input_ids, labels=labels,
                    attention_mask=attention_mask)

    def __len__(self): return len(self._cache)

    def __getitem__(self, idx):
        t = self._cache[idx]
        return {
            "input_ids": torch.tensor(t.input_ids, dtype=torch.long),
            "labels": torch.tensor(t.labels, dtype=torch.long),
            "attention_mask": torch.tensor(t.attention_mask, dtype=torch.long),
        }


def _collate(batch, pad_token_id: int):
    max_len = max(item["input_ids"].size(0) for item in batch)
    input_ids, labels, attn = [], [], []
    for item in batch:
        ids, lab, am = item["input_ids"], item["labels"], item["attention_mask"]
        pad = max_len - ids.size(0)
        if pad > 0:
            ids = torch.cat([ids, torch.full((pad,), pad_token_id, dtype=ids.dtype)])
            lab = torch.cat([lab, torch.full((pad,), -100, dtype=lab.dtype)])
            am  = torch.cat([am,  torch.zeros(pad, dtype=am.dtype)])
        input_ids.append(ids); labels.append(lab); attn.append(am)
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attn),
    }


# ---- Public entry point --------------------------------------------------

def train_lora(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    train_examples: Sequence[MCQExample],
    eval_examples: Sequence[MCQExample],
    dataset_name: str,
    lora_cfg: Dict,
    output_dir: str,
    seed: int,
    n_options: int = 4,
) -> AutoModelForCausalLM:
    # ---- Attach LoRA ----
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias=str(lora_cfg.get("bias", "none")),
    )
    model = get_peft_model(model, peft_config)
    if lora_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    # ---- Datasets ----
    train_ds = _MCQContentDataset(train_examples, tokenizer, dataset_name,
                                  max_seq_len=int(lora_cfg.get("max_seq_len", 1024)))
    eval_ds  = _MCQContentDataset(eval_examples,  tokenizer, dataset_name,
                                  max_seq_len=int(lora_cfg.get("max_seq_len", 1024)))

    # ---- Adaptive epoch count at low N ----
    n_examples_train = len(train_examples)
    base_epochs = float(lora_cfg["num_train_epochs"])
    low_n_thr = int(lora_cfg.get("low_n_threshold", 0) or 0)
    low_n_ep  = lora_cfg.get("low_n_num_train_epochs", None)
    if low_n_thr > 0 and low_n_ep is not None and n_examples_train <= low_n_thr:
        epochs = float(low_n_ep)
    else:
        epochs = base_epochs

    # ---- Trainer ----
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=int(lora_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(lora_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(lora_cfg["gradient_accumulation_steps"]),
        num_train_epochs=epochs,
        learning_rate=float(lora_cfg["learning_rate"]),
        lr_scheduler_type=str(lora_cfg["lr_scheduler_type"]),
        warmup_ratio=float(lora_cfg["warmup_ratio"]),
        weight_decay=float(lora_cfg["weight_decay"]),
        max_grad_norm=float(lora_cfg["max_grad_norm"]),
        bf16=bool(lora_cfg.get("bf16", True)),
        gradient_checkpointing=bool(lora_cfg.get("gradient_checkpointing", True)),
        optim=str(lora_cfg["optimizer"]),
        eval_strategy=str(lora_cfg["eval_strategy"]),
        save_strategy=str(lora_cfg.get("save_strategy", "no")),
        logging_steps=int(lora_cfg["logging_steps"]),
        load_best_model_at_end=False,
        report_to=str(lora_cfg.get("report_to", "none")),
        seed=int(seed),
        data_seed=int(seed),
        remove_unused_columns=False,
    )

    callbacks = []
    patience = int(lora_cfg.get("early_stopping_patience", 0) or 0)
    if patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))
        args.load_best_model_at_end = True
        args.metric_for_best_model = "eval_loss"
        args.greater_is_better = False
        args.save_strategy = "epoch"
        args.save_total_limit = 1

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=lambda b: _collate(b, tokenizer.pad_token_id),
        callbacks=callbacks,
    )
    trainer.train()

    model = model.merge_and_unload()
    model.eval()
    model.config.use_cache = False
    return model