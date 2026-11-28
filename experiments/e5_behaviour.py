"""E5: lineage from behaviour where weights cannot be compared (PLAN.md, H9).

Probes (frozen, never trained on): the first PROBE_TEXTS lines of WikiText-2's *test*
split with more than 20 words, and the first PROBE_IMAGES images of CIFAR-10's *test*
split. For each family and split, the teacher is compared with:

  distill_s*          students distilled from it                    positive
  indep_s*            same student architecture, same data, labels  negative (same task)
  public derivatives  documented distillations (DistilBERT, DistilGPT-2)          positive
  E1 independents     public models sharing the teacher's tokenizer               negative

Measures over the probes: top-1 agreement and mean Jensen-Shannon divergence of the
output distributions (masked positions for a masked LM, every real position for a causal
LM, the 10 classes for images), and linear CKA of the final representation (mean-pooled
over tokens, or the pooled image feature). Rules and thresholds are chosen on dev only.

    python -m experiments.e5_behaviour text_decoder [dev|fresh]
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from experiments import distill, ledger
from experiments import finetune as ft
from pedigree.behaviour import linear_cka
from pedigree.verify import InMemory, compare

ROOT = Path(__file__).resolve().parent.parent
PROBE_TEXTS = 256
PROBE_IMAGES = 1000
MAX_LEN = 64
BATCH = 16
STUDENTS = Path(os.environ.get("PEDIGREE_STUDENTS", ft.OUT))
# H12 (PLAN.md amendment 2026-11-08 (3)): "test" = E5's probes, "offtask" = noise images and
# word-shuffled lines; which student seeds each split has; the ledger name of the run
PROBES = os.environ.get("PEDIGREE_PROBES", "test")
SPLIT_SEEDS = json.loads(os.environ.get("PEDIGREE_E5_SEEDS", '{"dev": [0, 1, 2], "fresh": [0, 1, 2]}'))
EXPERIMENT = os.environ.get("PEDIGREE_EXPERIMENT", "E5")
TRUTH = EXPERIMENT.startswith("E5e")  # E5e records the error-agreement statistics (amendment 2026-11-17)
PROBE_DATA = {
    "wikitext2_test": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
    "cifar10_test": "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet",
}
ft.TASK_DATA.update(PROBE_DATA)


def text_probes() -> tuple[list[str], str]:
    import pandas as pd
    path, digest = ft.task_file("wikitext2_test")
    lines = [t.strip() for t in pd.read_parquet(path)["text"].tolist() if len(t.split()) > 20]
    lines = lines[:PROBE_TEXTS]
    if PROBES == "offtask":   # the same tokens, no sentence: each line's words shuffled, seed 0
        import random
        out = []
        for t in lines:
            w = t.split()
            random.Random(0).shuffle(w)
            out.append(" ".join(w))
        lines = out
    return lines, digest


def image_probes(size: int, mean, std, labels: bool = False):
    """(images, digest), or (images, digest, labels) with labels=True (None for noise)."""
    if PROBES == "offtask":   # N(0, 1) noise in the normalised input space, seed 0
        g = torch.Generator().manual_seed(0)
        x = torch.randn(PROBE_IMAGES, 3, size, size, generator=g)
        return (x, "randn-seed0", None) if labels else (x, "randn-seed0")
    import pandas as pd
    from PIL import Image
    path, digest = ft.task_file("cifar10_test")
    df = pd.read_parquet(path).iloc[:PROBE_IMAGES]
    m, s = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
    xs = [(torch.from_numpy(np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB").resize((size, size))))
           .permute(2, 0, 1).float() / 255 - m) / s for b in df["img"]]
    if labels:
        return torch.stack(xs), digest, torch.tensor(df["label"].to_numpy(), dtype=torch.long)
    return torch.stack(xs), digest


class Stats:
    """Streaming agreement and JS divergence, plus pooled representations for CKA."""

    def __init__(self):
        self.n = 0
        self.agree = 0.0
        self.js = 0.0
        # E5e (PLAN.md, amendment 2026-11-17): with the true answer at each position
        self.wrong = 0          # positions the teacher gets wrong
        self.same_wrong = 0     # ... where the other model makes the same wrong prediction
        self.dark = 0.0         # JS divergence with the teacher's top class removed (dark knowledge)
        # amendment 2026-11-20 (H16b/H24 competence floor): each model's own task accuracy
        self.truth_n = 0
        self.right_p = 0
        self.right_q = 0
        self.dark_n = 0

    def add(self, p_logits: torch.Tensor, q_logits: torch.Tensor, truth: torch.Tensor | None = None) -> None:
        p, q = torch.softmax(p_logits.double(), -1), torch.softmax(q_logits.double(), -1)
        m = (p + q) / 2
        kl = lambda a, b: (a * (torch.log2(a.clamp_min(1e-12)) - torch.log2(b.clamp_min(1e-12)))).sum(-1)  # noqa: E731
        self.js += float(((kl(p, m) + kl(q, m)) / 2).sum())
        tp, tq = p.argmax(-1), q.argmax(-1)
        self.agree += float((tp == tq).sum())
        self.n += p.shape[0]
        if truth is not None:
            truth = truth.to(tp.device)
            ok = truth >= 0
            self.truth_n += int(ok.sum())
            self.right_p += int((ok & (tp == truth)).sum())
            self.right_q += int((ok & (tq == truth)).sum())
            self.dark_n += p.shape[0]
            wrong = ok & (tp != truth)
            self.wrong += int(wrong.sum())
            self.same_wrong += int((wrong & (tq == tp)).sum())
            keep = torch.ones_like(p, dtype=torch.bool).scatter_(-1, tp.unsqueeze(-1), False)
            pr = torch.where(keep, p, torch.zeros_like(p))
            qr = torch.where(keep, q, torch.zeros_like(q))
            pr, qr = pr / pr.sum(-1, keepdim=True).clamp_min(1e-12), qr / qr.sum(-1, keepdim=True).clamp_min(1e-12)
            mr = (pr + qr) / 2
            self.dark += float(((kl(pr, mr) + kl(qr, mr)) / 2).sum())

    def result(self) -> dict:
        out = {"positions": self.n, "agreement": self.agree / max(self.n, 1), "js": self.js / max(self.n, 1)}
        if self.wrong:
            out.update(teacher_wrong=self.wrong, error_agreement=self.same_wrong / self.wrong)
        if self.dark_n:
            out["dark_js"] = self.dark / self.dark_n
        if self.truth_n:
            out.update(teacher_accuracy=self.right_p / self.truth_n, accuracy=self.right_q / self.truth_n)
        return out


def _text_run(model, tok, lines, causal: bool):
    """Per batch: (logits at compared positions, pooled final representation)."""
    g = torch.Generator().manual_seed(0)
    for i in range(0, len(lines), BATCH):
        enc = tok(lines[i:i + BATCH], truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
        mask = enc["attention_mask"] == 1
        ids = enc["input_ids"].clone()
        if causal:       # the true answer at a position is the next real token (none after the last)
            nxt = torch.full_like(ids, -1)
            nxt[:, :-1] = torch.where(mask[:, 1:], ids[:, 1:], torch.full_like(ids[:, 1:], -1))
        if not causal:   # the same 15% of positions masked for every model compared
            pick = (torch.rand(enc["input_ids"].shape, generator=g) < 0.15) & mask
            enc["input_ids"] = enc["input_ids"].masked_fill(pick, tok.mask_token_id)
            mask = pick
        truth = (nxt if causal else ids)[mask]
        enc = {k: v.to(ft.DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[-1]
        am = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        yield out.logits[mask.to(ft.DEVICE)], ((h * am).sum(1) / am.sum(1)).cpu(), truth


def _image_run(model, x, y=None):
    for i in range(0, len(x), BATCH * 4):
        xb = x[i:i + BATCH * 4].to(ft.DEVICE)
        with torch.no_grad():
            if hasattr(model, "forward_head"):     # timm
                f = model.forward_head(model.forward_features(xb), pre_logits=True)
                logits = model.get_classifier()(f)
            else:                                   # transformers ViT
                out = model(pixel_values=xb, output_hidden_states=True)
                f, logits = out.hidden_states[-1][:, 0], out.logits
        yield logits, f.cpu(), (None if y is None else y[i:i + BATCH * 4])


def compare_behaviour(teacher, other, runner) -> dict:
    st = Stats()
    rt, ro = [], []
    for (lt, ft_, truth), (lo, fo, _) in zip(runner(teacher), runner(other)):
        if lt.shape != lo.shape:
            raise ValueError(f"output spaces differ: {tuple(lt.shape)} vs {tuple(lo.shape)}")
        st.add(lt, lo, truth if TRUTH else None)
        rt.append(ft_)
        ro.append(fo)
    return {**st.result(), "cka": linear_cka(torch.cat(rt).numpy(), torch.cat(ro).numpy())}


def _load_student(family: str, split: str, name: str, make):
    from safetensors.torch import load_file
    d = STUDENTS / family / split / name
    if not (d / "meta.json").exists():
        return None
    m = make()
    missing, unexpected = m.load_state_dict(load_file(str(d / "model.safetensors")), strict=False)
    if missing or unexpected:
        raise ValueError(f"{name}: weights do not fit ({missing[:2]} {unexpected[:2]})")
    return m


def main(family: str, splits: list[str]) -> None:
    spec = json.loads((ROOT / "results" / "e1_bases.json").read_text(encoding="utf-8"))
    for split in splits:
        teacher, make, _, info, causal = distill.teacher_and_student(family, split, 0)
        teacher.to(ft.DEVICE).eval()
        repo = ft.bases()[family][distill.tsplit(split)]["base"]
        if family in ("text_encoder", "text_decoder"):
            from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(repo)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            lines, digest = text_probes()
            runner = lambda m: _text_run(m, tok, lines, causal)  # noqa: E731
            cls = AutoModelForCausalLM if causal else AutoModelForMaskedLM
            public = [(r, "positive", "public_derivative") for r in spec.get("public_derivatives", {}).get(repo, [])]
            public += [(r, "negative", "independent") for r in ft.bases()[family][distill.tsplit(split)]["independent"]]
            probe = {"probes": "wikitext2_test" + ("_shuffled" if PROBES == "offtask" else ""), "sha256": digest, "n": len(lines)}
        else:
            size = 224 if family == "vision_transformer" else 160
            norm = ((0.5,) * 3, (0.5,) * 3) if family == "vision_transformer" else \
                ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
            x, digest, y = image_probes(size, *norm, labels=True)
            runner = lambda m: _image_run(m, x, y)  # noqa: E731
            public, cls = [], None
            probe = {"probes": "noise" if PROBES == "offtask" else "cifar10_test", "sha256": digest, "n": len(x)}
        run = ledger.Run(EXPERIMENT, family=family, split=split, teacher=info.get("teacher", repo), **probe)
        cands = [(f"{k}_s{s}", "positive" if k == "distill" else "negative", k)
                 for s in SPLIT_SEEDS[split] for k in ("distill", "indep")]
        if EXPERIMENT in ("E5n", "E5e-fresh", "E5e-h16", "E5e-h16b", "E5e-h16c-dev", "E5e-h16c", "E5e-h16d-dev", "E5e-h16d", "E5e-h24"):   # only the new students
            public = []
        for name, label, kind in cands + public:
            try:
                if kind in ("distill", "indep"):
                    m = _load_student(family, split, name, make)
                    if m is None:
                        run.record(model=name, kind=kind, label=label, error="student not built")
                        print(f"  {name}: MISSING", flush=True)
                        continue
                else:
                    # a public model only counts if it reads the same tokens as the teacher
                    from transformers import AutoTokenizer
                    if AutoTokenizer.from_pretrained(name).get_vocab() != tok.get_vocab():
                        run.record(model=name, kind=kind, label=label, error="different tokenizer: no shared output space")
                        print(f"  {name}: different tokenizer, skipped (recorded)", flush=True)
                        continue
                    m = cls.from_pretrained(name).float()
                r = compare_behaviour(teacher, m.to(ft.DEVICE).eval(), runner)
                # H5: the weight verifier on the same pair (students share no initialisation)
                w = compare(InMemory(m.state_dict()), InMemory(teacher.state_dict()))
                r.update(weight_median_cosine=w["median_cosine"], weight_compared=w["compared"],
                         weight_matched=w["matched"])
                run.record(model=name, kind=kind, label=label, **r)
                print(f"  {name:<45} agree {r['agreement']:.3f}  js {r['js']:.4f}  cka {r['cka']:.3f}"
                      + (f"  err_agree {r['error_agreement']:.3f}  dark_js {r['dark_js']:.4f}"
                         if "error_agreement" in r else ""), flush=True)
                del m
            except Exception as e:  # recorded, never dropped
                run.record(model=name, kind=kind, label=label, error=f"{type(e).__name__}: {e}")
                print(f"  {name}: ERROR {e}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["dev", "fresh"])
