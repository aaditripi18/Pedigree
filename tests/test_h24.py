"""H24's judgement with the 2026-12-01 stop rule, and the speech pilot's selection rule, on made-up scores."""
import pytest

from scripts import analyse


def rows(family, seeds, indep_acc=0.9, kinds=("distill", "indep")):
    out = []
    for s in seeds:
        for k in kinds:
            score = 0.2 if k == "distill" else 0.4 + (s % 3) * 0.001
            out.append({"family": family, "model": f"{k}_s{s}", "score": score,
                        "accuracy": indep_acc if k == "indep" else 0.9, "teacher_accuracy": 1.0})
    return out


UNET = rows("diffusion_unet", range(50, 61))


def test_pending_without_rows_or_without_speech():
    assert analyse.h24([])["verdict"] == "pending"
    assert analyse.h24(UNET)["verdict"] == "pending"


def test_pending_while_every_recorded_speech_independent_passes():
    assert analyse.h24(UNET + rows("speech", range(50, 57)))["verdict"] == "pending"


def test_a_failed_speech_independent_settles_speech_and_leaves_the_unet():
    h = analyse.h24(UNET + rows("speech", range(50, 56)) + rows("speech", [56], indep_acc=0.0))
    assert h["verdict"] == "supported" and h["numbers"]["families"] == ["diffusion_unet"]
    assert h["numbers"]["tpr"] == [5, 5] and not h["numbers"]["floors"]["speech"]["passes"]


def test_a_failed_distilled_student_settles_nothing():
    sp = rows("speech", range(50, 57))
    sp[0]["accuracy"] = 0.0
    assert sp[0]["model"].startswith("distill") and analyse.h24(UNET + sp)["verdict"] == "pending"


def test_an_unfinished_unet_stays_pending_even_if_it_fails_the_floor():
    unet = rows("diffusion_unet", range(50, 60), indep_acc=0.0)
    assert analyse.h24(unet + rows("speech", [50], indep_acc=0.0))["verdict"] == "pending"


def test_a_student_that_was_not_built_is_not_a_failure():
    missing = {"family": "speech", "model": "indep_s50", "error": "student not built"}
    assert analyse.h24(UNET + [missing])["verdict"] == "pending"


def test_both_complete_families_are_judged_together():
    h = analyse.h24(UNET + rows("speech", range(50, 61)))
    assert h["numbers"]["families"] == ["diffusion_unet", "speech"] and h["numbers"]["tpr"] == [10, 10]


# --- the speech pilot --------------------------------------------------------------------------------

def pilot():
    return pytest.importorskip("experiments.h24_pilot")


def scores(**by_rate):
    names = {"control": "5e-4", "a": "2e-4", "b": "1e-4", "c": "5e-5"}
    return [{"rate": names[k], "seed": s, "accuracy": acc, "teacher_accuracy": 1.0}
            for k, v in by_rate.items() for s, acc in zip((90, 91, 92), v)]


def test_pilot_chooses_the_best_worst_student():
    r = pilot().select(scores(control=(0, 0, .5), a=(.26, .9, .9), b=(.4, .41, .42), c=(.24, .9, .9)))
    assert r["qualifying"] == ["2e-4", "1e-4"] and r["chosen"] == "1e-4"


def test_pilot_never_chooses_the_control_and_may_choose_nothing():
    r = pilot().select(scores(control=(.9, .9, .9), a=(0, .9, .9), b=(0, 0, 0), c=(.1, .1, .1)))
    assert r["complete"] and r["chosen"] is None


def test_pilot_waits_for_every_rate_and_seed():
    r = pilot().select(scores(control=(0, 0, 0), a=(.9, .9, .9), b=(.9, .9, .9)))
    assert not r["complete"] and r["chosen"] is None and ("5e-5", 90) in r["missing"]


def test_pilot_rejects_a_student_trained_at_another_setting():
    p = pilot()
    meta = {**p.SETTING, "lr": 1e-4, "seed": 90}
    p.check_meta(meta, "1e-4", 90)
    with pytest.raises(ValueError):
        p.check_meta({**meta, "steps": 20000}, "1e-4", 90)
    with pytest.raises(ValueError):
        p.check_meta(meta, "2e-4", 90)


def test_pilot_jobs_match_the_registered_setting():
    from scripts import kaggle_run as k
    p = pilot()
    assert k.H24_PILOT_RATES == p.RATES
    for rate in p.RATES:
        job = k.JOBS[f"h24-speech-pilot-{rate}"]
        assert job["commands"][0][-1] == ",".join(map(str, p.SEEDS)) and job["gpu"]
        env = job["env"]
        assert env["PEDIGREE_LR"] == rate and env["PEDIGREE_H24_KINDS"] == "indep"
        assert int(env["PEDIGREE_STEPS"]) == p.SETTING["steps"] and int(env["PEDIGREE_WARMUP"]) == p.SETTING["warmup"]
