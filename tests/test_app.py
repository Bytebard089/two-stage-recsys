import json
import re
from pathlib import Path

APP = Path(__file__).parents[1] / "app"


def test_scripts_contain_nothing_the_sanitiser_would_delete():
    """DOMPurify drops a whole script if its text contains '<' followed by a letter or '/'."""
    for script in (APP / "assets").glob("*.js"):
        hits = re.findall(r"<[/\w]", script.read_text())
        assert not hits, f"{script.name} contains tag-like text {hits}; build elements with DOM calls instead"


def test_demo_data_has_what_the_app_reads():
    path = APP / "demo_data.json"
    if not path.exists():
        return  # created by scripts/evaluate.py
    demo = json.loads(path.read_text())
    assert len(demo["shoppers"]) == 60
    for s in demo["shoppers"]:
        assert len(s["recs"]) == 10 and len(s["history"]) >= 3
        assert all({"title", "store", "new", "bought", "reasons", "candidate_rank"} <= set(r) for r in s["recs"])
        # The cart: 150 step-1 candidates, the last 50 from the bestseller top-up.
        pop = s["candidate_from_popularity"]
        assert len(s["candidate_is_game"]) == len(pop) == 150 and pop == "0" * 100 + "1" * 50
        for r in s["recs"]:
            assert pop[r["candidate_rank"]] == ("1" if r["from_popularity"] else "0")
        assert len({r["candidate_rank"] for r in s["recs"]}) == 10
    assert len(demo["shelf"]) == 360 and all(item["title"] for item in demo["shelf"])
    for metric in ("ndcg@10", "recall@10", "recall@50"):
        assert set(demo["methods"]) <= set(demo["results"]["bootstrap"][metric])
