"""Score events: log p(" rose" | prompt) and log p(" fell" | prompt) for every prompt form."""

import numpy as np
import torch

from . import data as D

TARGETS = (" rose", " fell")


def target_ids(tok):
    ids = []
    for t in TARGETS:
        enc = tok(t, add_special_tokens=False)["input_ids"]
        assert len(enc) == 1, f"{t!r} is not a single token: {enc}"
        ids.append(enc[0])
    return ids


def prompts_for(events, ptype):
    if ptype == "direct":
        return [D.direct_prompt(e["headline"]) for e in events]
    if ptype == "para":
        return [D.para_prompt(e["para"]) for e in events]
    if ptype == "question":
        return [D.question_prompt(e["clause"], e["firm"]) for e in events]
    raise ValueError(ptype)


@torch.no_grad()
def score_prompts(model, tok, prompts, device, batch_size=128, autocast_dtype=None):
    """Return float32 array (n, 2): log-probs of " rose" and " fell" after each prompt.

    Each prompt is preceded by the EOS token, exactly as training documents are.
    """
    rose_id, fell_id = target_ids(tok)
    eos = tok.eos_token_id
    enc = [[eos] + tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    out = np.zeros((len(enc), 2), dtype=np.float32)
    was_training = model.training
    model.eval()
    order = np.argsort([len(x) for x in enc])  # length-sorted batches waste less padding
    for start in range(0, len(enc), batch_size):
        idx = order[start:start + batch_size]
        batch = [enc[i] for i in idx]
        L = max(len(x) for x in batch)
        ids = torch.full((len(batch), L), eos, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for r, x in enumerate(batch):
            ids[r, :len(x)] = torch.tensor(x)
            mask[r, :len(x)] = 1
        ids, mask = ids.to(device), mask.to(device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                            enabled=autocast_dtype is not None):
            # only the last position is needed: project just those hidden states to the vocab
            hidden = model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
            last = mask.sum(1) - 1
            h_last = hidden[torch.arange(len(batch), device=device), last]
            logits = model.get_output_embeddings()(h_last)
        lp = torch.log_softmax(logits.float(), -1)
        out[idx] = lp[:, [rose_id, fell_id]].cpu().numpy()
    if was_training:
        model.train()
    return out


def score_events(model, tok, events, device, batch_size=128, autocast_dtype=None):
    """Score all splits. Returns dict like {"test_direct": (n_test, 2), ...}."""
    res = {}
    for split, ptypes in (("test", D.PROMPT_TYPES), ("link", D.PROMPT_TYPES),
                          ("heldout", ("direct",))):
        evs = [e for e in events if e["split"] == split]
        for p in ptypes:
            res[f"{split}_{p}"] = score_prompts(model, tok, prompts_for(evs, p), device,
                                                batch_size, autocast_dtype)
    return res
