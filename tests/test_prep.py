import pytest
import pandas as pd

from abkit.prep import guess_group_col, is_id_like, tidy_upload


def test_messy_csv_is_understood():
    raw = pd.DataFrame({
        "user_id": range(100),
        "variant": ["control", "treatment"] * 50,
        "signed_up": ["Yes", "no"] * 50,
        "paid": [True, False] * 50,
        "minutes": [1.5] * 100,
    })
    df = tidy_upload(raw)
    assert df["signed_up"].tolist()[:2] == [1.0, 0.0]
    assert df["paid"].tolist()[:2] == [1, 0]
    assert guess_group_col(df) == "variant"
    assert is_id_like(df, "user_id")
    assert not is_id_like(df, "minutes")


def test_group_column_without_a_telling_name():
    df = pd.DataFrame({"id": range(60), "arm_label": ["A", "B", "C"] * 20, "x": [0, 1] * 30})
    df = df.rename(columns={"arm_label": "page"})
    assert guess_group_col(df) == "page"


def test_free_text_is_left_alone():
    df = tidy_upload(pd.DataFrame({"comment": ["great", "no", "yes"]}))
    assert df["comment"].tolist() == ["great", "no", "yes"]


def test_daily_totals_are_detected_summed_and_expanded():
    from abkit import two_proportion_ztest
    from abkit.prep import expand_totals, guess_count_col, looks_aggregated, sum_totals

    daily = pd.DataFrame({
        "date": ["12-01", "12-01", "12-02", "12-02"],
        "version": ["A", "B", "A", "B"],
        "visitors": [700, 690, 650, 660],
        "purchases": [61, 75, 58, 70],
    })
    assert looks_aggregated(daily, "version")
    assert guess_count_col(daily, exclude=("version",)) == "visitors"

    totals = sum_totals(daily, "version", "visitors", ["purchases"])
    assert totals.loc["A", "visitors"] == 1350 and totals.loc["B", "purchases"] == 145

    people = expand_totals(totals, "visitors", ["purchases"])
    assert len(people) == 2700
    r = two_proportion_ztest(people.loc[people.version == "A", "purchases"],
                             people.loc[people.version == "B", "purchases"])
    assert r.control_mean == pytest.approx(119 / 1350)
    assert r.treatment_mean == pytest.approx(145 / 1350)


def test_per_user_file_is_not_mistaken_for_totals():
    from abkit.prep import looks_aggregated

    df = pd.DataFrame({"user_id": range(4000), "variant": ["a", "b"] * 2000, "bought": [0, 1] * 2000})
    assert not looks_aggregated(df, "variant")


def test_impossible_totals_are_rejected():
    from abkit.prep import sum_totals

    df = pd.DataFrame({"version": ["A", "B"], "users": [10, 10], "buys": [11, 3]})
    with pytest.raises(ValueError):
        sum_totals(df, "version", "users", ["buys"])
