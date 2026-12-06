"""Clean dataset, feature tables, one model in the nested CV, the trigger replay and the live scorer."""

from pathlib import Path

import pytest

from hci.analysis import compare, features as F, threshold

pytestmark = pytest.mark.skipif(not (Path("dataset") / "participants.csv").exists(), reason="dataset/ not built")


@pytest.fixture(scope="module")
def data():
    return F.Data()


def test_dataset_is_clean(data):
    p = data.participants
    assert p["participant"].is_unique and len(p) >= 50
    assert not p["participant"].str.contains(r"[A-Za-z]{3,}").any()           # ids only, no names
    assert {"P58", "P59"} <= set(p["participant"]) and (p["retain_data"] != "no").all()


def test_tables_have_one_label_per_choice_set(data):
    t1 = F.t1(data)
    assert t1.groupby("set_id")["label"].sum().eq(1).all()
    assert set(t1["candidate"]) <= set(F.LOOKS)
    t2 = F.t2(data)
    assert set(t2["label"]) == {0, 1}


def test_grouped_folds_never_share_a_participant(data):
    df = F.t2(data)
    for tr, te in compare.group_folds(df["group"].to_numpy(), 5, 0):
        assert not set(df["group"].iloc[tr]) & set(df["group"].iloc[te])


def test_one_model_runs(data):
    row, unit = compare.run_one("T2", "binary", F.t2(data), "logreg", ["C", "E"], 0)
    assert 0 <= row["auc"] <= 1 and len(unit) == len(F.t2(data))


def test_trigger_replay(tmp_path):
    s = threshold.run(out=tmp_path, log=lambda *a: None)
    assert s["chosen"]["calm_rate"] <= threshold.MAX_CALM < s["absolute"]["calm_rate"]
