# -*- coding: utf-8 -*-
"""v9: LLM-PMI scoring (Qwen2.5-1.5B-Instruct, zero-shot, fp16, RTX 3060 6GB).

Reference: Zhan-qwe/Herb-Recommendation-2026 step2_llm_pmi.py (shared-prefix KV cache,
full-vocab denominators, two templates, mean over templates).

Key trick: process the 805 herb names in length groups (1/2/3/4/5 tokens) so we never
pad, and only run lm_head on the positions that actually predict a name token.

Outputs are raw name log probabilities, saved by rebuild_text.py.
"""
from __future__ import annotations
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

TEMPLATES = ("患者症状：{syms}。现代中医临床常用对症中药：",
             "主治症状：{syms}。常用中成药核心成分中药：")
EMPTIES = ("无特定症状", "无")


def read_cols(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, strict=True))


def load_vocab():
    herbs = [r['herb_name'] for r in read_cols(DATA / 'items.csv')]
    syms = [r['symptom_name'] for r in read_cols(DATA / 'symptoms.csv')]
    return herbs, syms


class PMIScorer:
    def __init__(self, MODEL):
        herbs, syms = load_vocab()
        self.herbs = herbs
        self.syms = syms
        self.tk = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        self.hids = self.tk(herbs, add_special_tokens=False)['input_ids']
        self.ntok = np.array([len(t) for t in self.hids], np.float32)
        self.groups = {}
        for i, t in enumerate(self.hids):
            self.groups.setdefault(len(t), []).append(i)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(MODEL), torch_dtype=torch.float16, attn_implementation='sdpa',
            local_files_only=True).to('cuda').eval()
        self.model.requires_grad_(False)

    def prompt_ids(self, sym_ids, t=0):
        return self.tk(TEMPLATES[t].format(syms='、'.join(self.syms[s] for s in sym_ids)),
                       add_special_tokens=False)['input_ids']

    @torch.inference_mode()
    def score_prompt(self, prompt_ids, chunk=805):
        """Returns (805,) float32 log P(name | prompt_ids)."""
        P = torch.tensor(prompt_ids, device='cuda', dtype=torch.long).unsqueeze(0)
        out = self.model(input_ids=P, use_cache=True)
        pkv = out.past_key_values
        first_lp = out.logits[0, -1].float().log_softmax(-1)
        L = len(prompt_ids)
        res = np.zeros(len(self.hids), dtype=np.float32)
        for i in self.groups.get(1, []):
            res[i] = first_lp[self.hids[i][0]].item()
        for Lg in sorted(g for g in self.groups if g >= 2):
            idxs = self.groups[Lg]
            for s in range(0, len(idxs), chunk):
                ids = idxs[s:s + chunk]
                B = len(ids)
                inp = torch.tensor([self.hids[i] for i in ids], device='cuda', dtype=torch.long)  # (B, Lg)
                dc = copy.deepcopy(pkv)
                dc.batch_repeat_interleave(B)
                attn = torch.ones((B, L + Lg), dtype=torch.long, device='cuda')
                pos = torch.arange(L, L + Lg, device='cuda').unsqueeze(0).expand(B, Lg)
                o = self.model.model(input_ids=inp, attention_mask=attn, position_ids=pos,
                                     past_key_values=dc, use_cache=False)
                # NOTE: lm_head on a non-contiguous (B, Lg-1, hidden) slice is ~50x slower
                # (1.1 s vs 0.015 s at B=200); always flatten/contiguous first.
                hs = o.last_hidden_state[:, :Lg - 1, :].reshape(-1, o.last_hidden_state.shape[-1]).contiguous()
                logits = self.model.lm_head(hs).float()           # (B*(Lg-1), V)
                lse = torch.logsumexp(logits, dim=-1)             # (B*(Lg-1),)
                tg = torch.tensor([self.hids[i][1:] for i in ids], device='cuda', dtype=torch.long)  # (B, Lg-1)
                sel = logits.gather(1, tg.reshape(-1, 1)).squeeze(1) - lse
                first_tok = torch.tensor([self.hids[i][0] for i in ids], device='cuda', dtype=torch.long)
                vals = first_lp[first_tok] + sel.view(B, Lg - 1).sum(1)
                res[ids] = vals.cpu().numpy()
        return res

    @torch.inference_mode()
    def score_direct(self, prompt_ids, idxs):
        """Reference: full-sequence forward (no cache)."""
        out = []
        L = len(prompt_ids)
        for i in idxs:
            t = self.hids[i]
            seq = torch.tensor(prompt_ids + t, device='cuda').unsqueeze(0)
            o = self.model(input_ids=seq, use_cache=False)
            lp = o.logits[0].float().log_softmax(-1)
            out.append(sum(lp[L - 1 + k, tok].item() for k, tok in enumerate(t)))
        return np.array(out, dtype=np.float32)
