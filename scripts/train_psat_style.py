from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cgr.backbone.graph import load_backbone
from cgr.data.loaders import (LOADERS, TASK_LABELS, load_edaic,
                              stratified_sample)
from cgr.util.provenance import Run

ENCODER = "FacebookAI/roberta-base"
MAXLEN = 512


_PREFIX = {"severity": ("PHQ8_", "SYM_", "QUAL_"), "risk": ("SYM_", "RF_", "RISK_")}


def knowledge_items(task: str, arm: str = "canonical") -> list[str]:
    K = load_backbone()
    items = [n.label for nid, n in sorted(K.nodes.items())
             if nid.startswith(_PREFIX[task])]
    if arm == "canonical":
        return items
    if arm == "none":
        return []
    if arm == "cross_task":
        other = "risk" if task == "severity" else "severity"
        alt = [n.label for nid, n in sorted(K.nodes.items())
               if nid.startswith(_PREFIX[other])]
        return (alt * (1 + len(items) // max(1, len(alt))))[:len(items)]
    if arm == "placebo":
        return [" ".join(["item"] * max(1, len(t.split()))) for t in items]
    raise ValueError(arm)


def build_splits(dataset: str):
    if dataset == "edaic":
        train = load_edaic(split="train") + load_edaic(split="dev")
        test = load_edaic(split="test")
        task = "severity"
    elif dataset == "c_ssrs":
        full = LOADERS["c_ssrs"]()
        test = stratified_sample(full, 100, seed=0)
        test_ids = {e.example_id for e in test}
        train = [e for e in full if e.example_id not in test_ids]
        task = "risk"
    else:
        raise ValueError(dataset)
    return train, test, task


class DS(Dataset):
    def __init__(self, examples, labels, tok):
        self.ex = examples
        self.idx = {l: i for i, l in enumerate(labels)}
        self.tok = tok

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        e = self.ex[i]
        enc = self.tok(e.text, truncation=True, max_length=MAXLEN,
                       padding="max_length", return_tensors="pt")
        return {"input_ids": enc["input_ids"][0],
                "attention_mask": enc["attention_mask"][0],
                "y": torch.tensor(self.idx[e.gold])}


class PsatStyle(nn.Module):
    def __init__(self, encoder, n_know: int, n_labels: int, d: int = 768):
        super().__init__()
        self.encoder = encoder
        self.xattn = nn.MultiheadAttention(d, num_heads=8, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(d, n_labels))

    def forward(self, input_ids, attention_mask, know_emb):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        states = out.last_hidden_state
        cls = states[:, 0]
        if know_emb is None or know_emb.numel() == 0:
            K = states
        else:
            K = know_emb.unsqueeze(0).expand(states.size(0), -1, -1)
        att, _ = self.xattn(states, K, K,
                            key_padding_mask=None,
                            need_weights=False)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (att * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(torch.cat([cls, pooled], dim=-1))


def encode_knowledge(encoder, tok, items, device):
    if not items:
        return None
    enc = tok(items, truncation=True, max_length=48, padding=True,
              return_tensors="pt").to(device)
    with torch.no_grad():
        out = encoder(**enc)
    return out.last_hidden_state[:, 0].detach()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["edaic", "c_ssrs"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--knowledge", default="canonical",
                    choices=["canonical", "placebo", "cross_task", "none"],
                    help="what the cross-attended guideline elements contain")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_experiments import completed_runs, run_identity
    probe = {"experiment": "E2-trained", "system": "psat_style",
             "dataset": args.dataset, "backbone_variant": args.knowledge,
             "seed": args.seed, "model_id": ENCODER,
             "max_input_tokens": MAXLEN,
             "n_examples": 56 if args.dataset == "edaic" else 100}
    if run_identity(probe) in completed_runs(args.out):
        print(f"[psat_style] {args.dataset}/{args.knowledge} seed{args.seed} already complete — skipping")
        return 0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ENCODER)
    enc = AutoModel.from_pretrained(ENCODER).to(device)

    train, test, task = build_splits(args.dataset)
    labels = TASK_LABELS[task]
    items = knowledge_items(task, args.knowledge)
    model = PsatStyle(enc, len(items), len(labels)).to(device)

    know = encode_knowledge(enc, tok, items, device)

    dl = DataLoader(DS(train, labels, tok), batch_size=args.batch_size,
                    shuffle=True, drop_last=False)
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": model.xattn.parameters(), "lr": 5 * args.lr},
        {"params": model.head.parameters(), "lr": 5 * args.lr},
    ])
    lossf = nn.CrossEntropyLoss()

    cfg = {"experiment": "E2-trained", "system": "psat_style",
           "dataset": args.dataset, "task": task, "model_id": ENCODER,
           "n_examples": len(test), "seed": args.seed,
           "backbone_variant": args.knowledge, "max_input_tokens": MAXLEN,
           "n_train": len(train), "epochs": args.epochs,
           "knowledge_items": len(items),
           "deviations": ("reimplementation-in-spirit of PSAT (Dalal 2023): "
                          "our corpora/labels, backbone node labels as process "
                          "knowledge, roberta-base encoder (MentalBERT gated), "
                          "fixed-epoch training with no test-based selection")}

    with Run("E2-trained", cfg, seed=args.seed, root=args.out) as run:
        model.train()
        for ep in range(args.epochs):
            tot = n = 0
            for batch in dl:
                opt.zero_grad()
                logits = model(batch["input_ids"].to(device),
                               batch["attention_mask"].to(device), know)
                loss = lossf(logits, batch["y"].to(device))
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(batch["y"])
                n += len(batch["y"])
            print(f"  epoch {ep + 1}/{args.epochs} train_loss={tot / n:.4f}",
                  flush=True)

        model.eval()
        correct = 0
        with torch.no_grad():
            for e in test:
                b = tok(e.text, truncation=True, max_length=MAXLEN,
                        return_tensors="pt").to(device)
                logits = model(b["input_ids"], b["attention_mask"], know)
                pred = labels[int(logits.argmax())]
                ok = pred == e.gold
                correct += int(ok)
                run.record({**e.loggable(), "system": "psat_style",
                            "prediction": pred, "correct": ok,
                            "abstained": False})
        acc = correct / len(test)
        run.set("summary", {"system": "psat_style", "tier": "trained_domain",
                            "provenance": "reimplemented_in_spirit",
                            "dataset": args.dataset, "task": task,
                            "n": len(test), "accuracy": acc})
        print(f"[psat_style] {args.dataset} seed{args.seed} "
              f"test_acc={acc:.3f} (n={len(test)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
