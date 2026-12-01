"""Speech pilot scoring (PLAN.md amendment 2026-12-01): design data, never written to the ledger.

The pilot's students are trained by experiments.h24 (independent only, 5,000 steps, seeds 90-92, one
job per learning rate). This scores them on the first 200 LibriSpeech validation (dev-clean)
utterances, never on H24's test-clean probes, and applies the amendment's selection rule.

  python -m experiments.h24_pilot --out results/h24_speech_pilot.jsonl RATE=DIR [RATE=DIR ...]

DIR holds one job's output (students/speech/h24/indep_s90 ... indep_s92).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

VALIDATION_SHARD = "validation/0000.parquet"
PROBES = 200
SEEDS = (90, 91, 92)
CONTROL = "5e-4"
RATES = (CONTROL, "2e-4", "1e-4", "5e-5")
SETTING = {"family": "speech", "split": "h24", "kind": "indep", "steps": 5000, "warmup": 1000, "batch": 8}


def check_meta(meta: dict, rate: str, seed: int) -> None:
    want = {**SETTING, "lr": float(rate), "seed": seed}
    bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    if bad:
        raise ValueError(f"{rate} seed {seed}: not the registered pilot setting {bad}")


def select(rows: list[dict]) -> dict:
    """The amendment's rule: every seed of a non-control rate at >= 25% of the teacher's score; then the
    rate whose worst student scores highest. Nothing is chosen until all four rates are complete."""
    by = {}
    for r in rows:
        by.setdefault(r["rate"], {})[r["seed"]] = r
    missing = [(rate, s) for rate in RATES for s in SEEDS if s not in by.get(rate, {})]
    if missing:
        return {"complete": False, "missing": missing, "qualifying": [], "chosen": None}
    ok = [rate for rate in RATES if rate != CONTROL
          and all(by[rate][s]["accuracy"] >= 0.25 * by[rate][s]["teacher_accuracy"] for s in SEEDS)]
    worst = {rate: min(by[rate][s]["accuracy"] for s in SEEDS) for rate in RATES}
    return {"complete": True, "missing": [], "qualifying": ok, "worst": worst,
            "chosen": max(ok, key=lambda rate: worst[rate]) if ok else None}


def measure(model, proc, probes, blank: int) -> tuple[float, float]:
    """(1 - mean character error rate, share of frames whose top output is the blank)."""
    from experiments import finetune as ft, h24
    model.to(ft.DEVICE).eval()
    cer, blanks, frames = [], 0, 0
    for r in probes:
        x = proc(h24._audio(r), sampling_rate=16000, return_tensors="pt").input_values.to(ft.DEVICE)
        with torch.no_grad():
            ids = model(x).logits[0].argmax(-1).cpu()
        cer.append(h24._cer(r["text"], proc.batch_decode(ids[None])[0]))
        blanks += int((ids == blank).sum())
        frames += len(ids)
    return 1 - float(np.mean(cer)), blanks / frames


def main() -> None:
    from safetensors.torch import load_file
    from experiments import h24, ledger
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("jobs", nargs="+", metavar="RATE=DIR")
    a = ap.parse_args()
    dirs = dict(j.split("=", 1) for j in a.jobs)
    if set(dirs) - set(RATES):
        raise SystemExit(f"not a pilot rate: {sorted(set(dirs) - set(RATES))}")
    out = Path(a.out)
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    done = {(r["rate"], r["seed"]) for r in rows}
    probes = h24.speech_utterances([VALIDATION_SHARD], PROBES)
    teacher, make, proc = h24.teacher_and_student("speech", 0)
    blank = teacher.config.pad_token_id
    t_acc, t_blank = measure(teacher, proc, probes, blank)
    print(f"teacher 1-CER {t_acc:.4f}, blank frames {t_blank:.4f}, {len(probes)} utterances", flush=True)
    for rate, d in dirs.items():
        for seed in SEEDS:
            if (rate, seed) in done:
                continue
            s = Path(d) / "students" / "speech" / "h24" / f"indep_s{seed}"
            meta = json.loads((s / "meta.json").read_text(encoding="utf-8"))
            check_meta(meta, rate, seed)
            m = make()
            missing, unexpected = m.load_state_dict(load_file(str(s / "model.safetensors")), strict=False)
            if missing or unexpected:
                raise ValueError(f"{rate} seed {seed}: weights do not fit ({missing[:2]} {unexpected[:2]})")
            acc, blanks = measure(m, proc, probes, blank)
            row = {"rate": rate, "seed": seed, "accuracy": acc, "blank_frames": blanks, "teacher_accuracy": t_acc,
                   "teacher_blank_frames": t_blank, "probes": len(probes), "shard": VALIDATION_SHARD,
                   "last_loss": meta["losses"][-1], "train_code": meta["code"], "score_code": ledger.git_state()}
            rows.append(row)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
            print(f"{rate} s{seed}: 1-CER {acc:.4f}, blank frames {blanks:.4f}", flush=True)
    print(json.dumps(select(rows)))


if __name__ == "__main__":
    main()
