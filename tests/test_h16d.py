"""H16d (PLAN.md amendment 2026-11-28): the vision-transformer dev gate and judgement, on made-up scores."""
from scripts import analyse

TEACHER = 0.9   # the floor is half of it


def row(kind, seed, dark_js, acc, family="vision_transformer"):
    return {"family": family, "model": f"{kind}_s{seed}", "dark_js": dark_js,
            "accuracy": acc, "teacher_accuracy": TEACHER}


def batch(seeds, distill_js=0.2, indep_js=0.4, acc=0.6, family="vision_transformer"):
    return ([row("distill", s, distill_js, acc, family) for s in seeds]
            + [row("indep", s, indep_js, acc, family) for s in seeds])


def spread(rows):
    for r in rows:                      # small spread among independents so the dev gap is positive
        if r["model"].startswith("indep"):
            r["dark_js"] += (int(r["model"].rsplit("_s", 1)[1]) % 3) * 0.001
    return rows


def test_pending_before_any_student():
    h = analyse.h16d([], [])
    assert h["verdict"] == "pending" and "100-102" in h["evidence"]


def test_text_encoder_rows_do_not_count():
    assert analyse.h16d(batch([100, 101, 102], family="text_encoder"), [])["verdict"] == "pending"


def test_dev_gate_stops_when_a_dev_independent_misses_the_floor():
    dev = batch([100, 101, 102])
    dev[-1]["accuracy"] = 0.4           # under 0.45
    h = analyse.h16d(dev, [])
    assert h["verdict"] == "not decidable" and "dev gate" in h["evidence"]


def test_dev_gate_passes_and_waits_for_the_fresh_batch():
    h = analyse.h16d(batch([100, 101, 102]), [])
    assert h["verdict"] == "pending" and "dev gate passed" in h["evidence"] and "103-110" in h["evidence"]


def test_judged_on_the_full_batch():
    h = analyse.h16d([], spread(batch(range(100, 111))))
    assert h["verdict"] == "supported", h
    assert h["numbers"]["tpr"] == [5, 5] and h["numbers"]["fpr"][0] == 0


def test_a_fresh_independent_under_the_floor_makes_it_not_decidable():
    full = batch(range(100, 111))
    full[-1]["accuracy"] = 0.1
    assert analyse.h16d([], full)["verdict"] == "not decidable"


def test_h16c_unchanged_by_the_shared_gate():
    h = analyse.h16c([], [])
    assert h["verdict"] == "pending" and h["evidence"] == "dev batch (seeds 70-72) waits for GPU quota"
