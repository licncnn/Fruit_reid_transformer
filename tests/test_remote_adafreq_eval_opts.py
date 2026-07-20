from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_kaggle_followup_adafreq_eval_uses_training_overrides():
    script = (REPO_ROOT / "scripts/remote/run_4090_kaggle_followup_pack.sh").read_text(
        encoding="utf-8"
    )

    assert "MODEL.JPM True" in script
    eval_call = 'eval_self_if_needed adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT"'
    assert eval_call not in [line.strip() for line in script.splitlines()]
    assert 'eval_self_if_needed adafreq "$ADAFREQ_CONFIG" "$MANIFEST" "$SPLIT" "$OUT" "$SPLIT" \\' in script
    assert "MODEL.NO_MARGIN True" in script
    assert "MODEL.IF_LABELSMOOTH off" in script
    assert "TEST.NECK_FEAT after" in script


def test_tiger_clean_baseline_adafreq_eval_has_overrides_but_rottrans_eval_does_not():
    script = (
        REPO_ROOT / "scripts/remote/run_4090_tiger_clean_baselines.sh"
    ).read_text(encoding="utf-8")
    rottrans_block = script.split("run_adafreq() {", 1)[0]
    adafreq_eval_block = script.split("SELF-EVAL AdaFreq Tiger epoch=$E START", 1)[1]

    assert "MODEL.JPM True" not in rottrans_block
    assert "MODEL.JPM True" in adafreq_eval_block
    assert "TEST.NECK_FEAT after" in adafreq_eval_block
