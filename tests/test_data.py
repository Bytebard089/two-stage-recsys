import pandas as pd

from two_stage_recsys.data import _price, item_text, period_queries


def test_item_text_leads_with_title_and_publisher():
    text = item_text(
        {
            "title": "Zelda",
            "store": "Nintendo",
            "categories": "['Video Games', 'Switch', 'Games']",
            "features": "['Open world']",
            "description": "['A long adventure.']",
        }
    )
    assert text.startswith("Zelda. by Nintendo. Switch / Games. Open world")


def test_price_parsing():
    assert _price("$1,299.00") == 1299.0
    assert _price("None") != _price("None")  # NaN


def test_period_queries_use_first_history_and_drop_owned_targets():
    df = pd.DataFrame(
        {
            "user_id": ["u", "u", "v"],
            "item": ["b", "a", "c"],
            "ts": [1, 2, 3],
            "split": ["test"] * 3,
            "history": [["a"], ["a", "b"], []],
        }
    )
    q = period_queries(df, "test")
    i = q.users.index("u")
    assert q.history[i] == ["a"] and q.targets[i] == {"b"}
    assert q.history[q.users.index("v")] == [] and q.targets[q.users.index("v")] == {"c"}
