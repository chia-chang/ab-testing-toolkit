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
