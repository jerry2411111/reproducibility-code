"""Continue training one Pythia model on one run's corpus, scoring every half epoch.

Writes to <out_dir>:
  run_config.json, events.jsonl, train_docs.jsonl, data_config.json
  scores/e{epoch:.1f}.npz   log-probs of " rose"/" fell" per event and prompt form
  metrics.jsonl             training loss and a quick per-eval summary
  DONE                      written last
"""

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from . import data as D
from . import scoring as S
from .metrics import quick_summary


@dataclass
class TrainConfig:
    size: str = "70m"
    seed: int = 1
    lr: float = 3e-4
    epochs: float = 4.0
    evals_per_epoch: int = 2
    batch_size: int = 32
    warmup_steps: int = 100
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    precision: str = "auto"          # auto | bf16 | fp32
    revision: str = "main"           # Pythia checkpoint; main = final step143000
    save_weights_at: list = field(default_factory=list)  # epochs at which to save weights
    eval_batch_size: int = 64        # 256 overflowed 8 GB with 410M + optimizer state (4x slower)
    micro_batch: int = 0             # >0: split each batch into micro-batches (grad accumulation)
    max_steps: int = -1              # debug only
    data: D.DataConfig = field(default_factory=D.DataConfig)


def _device_and_dtype(cfg):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.precision == "fp32" or dev.type == "cpu":
        return dev, None
    if cfg.precision in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        return dev, torch.bfloat16
    return dev, None


def _batches(token_docs, order, bs, eos):
    for start in range(0, len(order), bs):
        batch = [token_docs[i] for i in order[start:start + bs]]
        L = max(len(x) for x in batch)
        ids = torch.full((len(batch), L), eos, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for r, x in enumerate(batch):
            ids[r, :len(x)] = torch.tensor(x)
            mask[r, :len(x)] = 1
        labels = ids.masked_fill(mask == 0, -100)
        yield ids, mask, labels


def run(cfg: TrainConfig, out_dir: str, model_cache: str = None):
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    if os.path.exists(os.path.join(out_dir, "DONE")):
        print(f"[skip] {out_dir} already done")
        return
    os.makedirs(os.path.join(out_dir, "scores"), exist_ok=True)
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    events, docs = D.build_run(cfg.data, cfg.seed)
    D.save_run_data(out_dir, events, docs, cfg.data, cfg.seed)

    dev, amp = _device_and_dtype(cfg)
    name = f"EleutherAI/pythia-{cfg.size}"
    tok = AutoTokenizer.from_pretrained(name, revision=cfg.revision, cache_dir=model_cache)
    # fp32 master weights: Pythia in fp16 gives unstable log-probs (checked: up to ~1 nat error)
    model = GPTNeoXForCausalLM.from_pretrained(name, revision=cfg.revision, cache_dir=model_cache,
                                               dtype=torch.float32).to(dev)
    assert next(model.parameters()).dtype == torch.float32
    n_params = model.num_parameters()
    eos = tok.eos_token_id
    S.target_ids(tok)  # fail early if " rose"/" fell" are not single tokens

    token_docs = [[eos] + tok(t, add_special_tokens=False)["input_ids"] + [eos] for _, _, t in docs]
    n_tokens = sum(len(x) for x in token_docs)
    steps_per_epoch = math.ceil(len(token_docs) / cfg.batch_size)
    total_steps = int(round(cfg.epochs * steps_per_epoch))
    if cfg.max_steps > 0:
        total_steps = min(total_steps, cfg.max_steps)
    eval_every = steps_per_epoch / cfg.evals_per_epoch
    eval_steps = sorted({int(round(i * eval_every)) for i in
                         range(0, int(cfg.epochs * cfg.evals_per_epoch) + 1)} | {total_steps})
    eval_steps = [s for s in eval_steps if s <= total_steps]

    run_meta = dict(asdict(cfg), model=name, n_params=n_params, n_docs=len(docs),
                    n_tokens=n_tokens, steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                    eval_steps=eval_steps, device=str(dev), amp=str(amp),
                    torch=torch.__version__)
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump(run_meta, f, indent=1)
    print(f"[run] {out_dir}: {name} params={n_params/1e6:.1f}M docs={len(docs)} "
          f"tokens={n_tokens} steps/epoch={steps_per_epoch} total={total_steps} lr={cfg.lr}")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg.lr, betas=tuple(cfg.betas), eps=1e-8,
                            fused=dev.type == "cuda")
    # linear warmup, then constant
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, cfg.warmup_steps)))

    metrics_f = open(os.path.join(out_dir, "metrics.jsonl"), "a")

    def evaluate(step):
        epoch = step / steps_per_epoch
        te = time.time()
        # scoring always in full fp32 so rose/fell comparisons are not rounding artefacts
        res = S.score_events(model, tok, events, dev, cfg.eval_batch_size, None)
        np.savez_compressed(os.path.join(out_dir, "scores", f"e{epoch:.1f}.npz"),
                            step=step, epoch=epoch, **res)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        summ = quick_summary(events, res)
        rec = dict(kind="eval", step=step, epoch=round(epoch, 3), secs=round(time.time() - te, 1),
                   **summ)
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()
        print("[eval]", json.dumps(rec))
        if any(abs(epoch - e) < 1e-6 for e in cfg.save_weights_at):
            model.save_pretrained(os.path.join(out_dir, f"weights_e{epoch:.1f}"))

    model.train()
    step, epoch_idx = 0, 0
    if 0 in eval_steps:
        evaluate(0)
    loss_acc, n_acc = 0.0, 0
    while step < total_steps:
        order = D.order_for_epoch(len(token_docs), cfg.seed, epoch_idx)
        for ids, mask, labels in _batches(token_docs, order, cfg.batch_size, eos):
            if step >= total_steps:
                break
            ids, mask, labels = ids.to(dev), mask.to(dev), labels.to(dev)
            mb = cfg.micro_batch if cfg.micro_batch > 0 else len(ids)
            n_tok_all = int((labels[:, 1:] != -100).sum())
            loss_sum = 0.0
            for s0 in range(0, len(ids), mb):
                sl = slice(s0, s0 + mb)
                n_tok = int((labels[sl, 1:] != -100).sum())
                with torch.autocast(device_type=dev.type, dtype=amp, enabled=amp is not None):
                    lmb = model(input_ids=ids[sl], attention_mask=mask[sl], labels=labels[sl]).loss
                # token-weighted, so the gradient equals that of the full batch's mean loss
                (lmb * (n_tok / n_tok_all)).backward()
                loss_sum += lmb.item() * n_tok
            loss = torch.tensor(loss_sum / n_tok_all)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            loss_acc += loss.item()
            n_acc += 1
            if step % 50 == 0:
                metrics_f.write(json.dumps(dict(kind="train", step=step, loss=loss_acc / n_acc,
                                                lr=sched.get_last_lr()[0])) + "\n")
                loss_acc, n_acc = 0.0, 0
            if step in eval_steps:
                evaluate(step)
        epoch_idx += 1

    metrics_f.close()
    with open(os.path.join(out_dir, "DONE"), "w") as f:
        f.write(f"{time.time() - t0:.0f} seconds\n")
    print(f"[done] {out_dir} in {time.time() - t0:.0f}s")
    del model, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()

