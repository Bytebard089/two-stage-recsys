"""Demo: which 10 of 25,612 products should a shopper see? Reads only app/demo_data.json."""

import json
from html import escape
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
DATA = json.loads((HERE / "demo_data.json").read_text())
REPO = "https://github.com/Bytebard089/two-stage-recsys"

st.set_page_config(page_title="Which 10 should a shopper see?", page_icon="🛒", layout="wide")


def asset(name: str) -> str:
    return (HERE / "assets" / name).read_text()


R = DATA["results"]
B = R["bootstrap"]
FINAL = DATA["methods"][-1]
BEST_SINGLE = max(DATA["methods"][:-1], key=lambda m: B["ndcg@10"][m]["mean"])
gain = B["ndcg@10"][FINAL]["mean"] / B["ndcg@10"][BEST_SINGLE]["mean"]
r50 = {m: B["recall@50"][m]["mean"] for m in DATA["methods"]}
r10 = {m: B["recall@10"][m]["mean"] for m in DATA["methods"]}
# The shop data goes into the page as JSON; "</" is escaped so no title can close the script tag early.
shop_json = json.dumps({"shoppers": DATA["shoppers"], "shelf": DATA["shelf"]}).replace("</", "<\\/")

st.html(f"<style>{asset('style.css')}</style>")

st.html(
    f"""
<header class="rs-hero">
  <p class="rs-label">A data science project &middot; a real year of Amazon purchases</p>
  <h1>Which 10 of {R["catalogue_size"]:,} products <span>should a shopper see?</span></h1>
  <p>An online shop can only show a handful of products at a time, so it has to guess which few each shopper wants
  out of thousands. This project builds the two-step system large shops use. Step 1 quickly narrows Amazon's
  {R["catalogue_size"]:,} video-game products (games, consoles and accessories) to the 150 a shopper is most likely to
  want. Step 2 looks at those 150 carefully and puts the best 10 on display.</p>
  <p>To test it honestly, the system learned only from purchases up to mid-2022, then had to guess what
  {R["n_shoppers"]:,} shoppers bought over the following year.</p>
  <div class="rs-tags">
    <div class="rs-tag-card"><b>{r50[FINAL]:.0%}</b><span>of the products shoppers bought that year were in the
      system's top 50 picks for them, against {r50["Popularity"]:.0%} for simply showing the bestsellers.</span></div>
    <div class="rs-tag-card"><b>{gain:.1f}&times;</b><span>better ranking quality (NDCG@10) than the best single
      method, the {BEST_SINGLE} model on its own.</span></div>
    <div class="rs-tag-card"><b>{R["share_purchases_new_games"]:.0%}</b><span>of that year's purchases were products
      with no earlier sales. A bestseller list can never suggest them; this system can, from their descriptions.</span></div>
  </div>
</header>
<script type="application/json" id="rs-data">{shop_json}</script>
{asset("explorer.html")}
""",
    unsafe_allow_javascript=True,
)
# The shop's code goes in its own call, after its markup.
st.html(f"<script>{asset('explorer.js')}</script>", unsafe_allow_javascript=True)

st.html(
    f"""
<section class="rs-section">
  <h2>Why most stands hold none of the shopper's purchases</h2>
  <p>Guessing one person's next purchases out of {R["catalogue_size"]:,} products is hard: across all
  {R["n_shoppers"]:,} test shoppers, the 10 products on the stand contain <strong>{r10[FINAL]:.1%}</strong> of what they
  went on to buy. That sounds small, but it is <strong>{r10[FINAL] / r10["Popularity"]:.1f} times</strong> what the
  bestseller list achieves, and the gap holds in every one of 1,000 simulated reruns. The demo picks its 60 shoppers at
  random rather than showing only the successes; the checkbox above shows the ones with a hit.</p>
</section>
"""
)

WHAT = {
    "Popularity": ("Bestsellers", "The most-bought products of the last 6 months, the same for everyone"),
    "Text similarity": ("Text similarity", "Products described like the shopper's past purchases"),
    "ALS": ("ALS", "Bought together by similar shoppers (matrix factorisation)"),
    "Two-tower": ("Step 1 alone", "The learned taste model (two-tower), without the ranker"),
    FINAL: ("Both steps", "Taste model and bestsellers fill the cart, then the ranker picks 10"),
}
body = ""
for m in DATA["methods"]:
    nd, age = B["ndcg@10"][m], R["by_game_age"][m]
    name, what = WHAT[m]
    body += (
        f'<tr class="{"is-final" if m == FINAL else ""}"><td>{escape(name)}<span class="rs-what">{escape(what)}</span></td>'
        f'<td class="n">{nd["mean"]:.4f} <small>[{nd["low"]:.4f}, {nd["high"]:.4f}]</small></td>'
        f'<td class="n">{r50[m]:.1%}</td><td class="n">{age["new_games_recall@50"]:.1%}</td>'
        f'<td class="n">{age["existing_games_recall@50"]:.1%}</td></tr>'
    )
st.html(
    f"""
<section class="rs-section">
  <h2>How the five methods compare</h2>
  <p>Each method ranks every product for every test shopper. <strong>Recall@50</strong> is the share of a shopper's
  purchases that appear in the method's top 50. <strong>NDCG@10</strong> is like recall in the top 10, but a hit at
  position 1 counts more than a hit at position 10; 1 would be a perfect list.</p>
  <div class="rs-scroll" role="region" aria-label="Results table" tabindex="0">
    <table class="rs-board">
      <caption>Test year, {R["n_shoppers"]:,} shoppers. The 95% interval comes from 1,000 bootstrap resamples of shoppers.
        New products are those with no sales before the test year.</caption>
      <thead><tr><th scope="col">Method</th><th scope="col">NDCG@10 [95% interval]</th><th scope="col">Recall@50</th>
        <th scope="col">Recall@50, new products</th><th scope="col">Recall@50, older products</th></tr></thead>
      <tbody>{body}</tbody>
    </table>
  </div>
</section>
"""
)

ab = R["ablation"]
biggest = max(abs(a["change"]) for a in ab.values())
smallest = min(abs(a["change"]) for a in ab.values())
LABELS = {
    "retrieval": "Step-1 score",
    "text similarity": "Description similarity",
    "co-purchase (ALS)": "Bought together (ALS)",
    "popularity and age": "Sales and time on sale",
    "shopper and game context": "Price, publisher, category",
}
planks = "".join(
    f'<div class="rs-plank-row" style="--i:{i}"><span>{LABELS[group]}</span>'
    f'<div class="rs-plank-track"><div class="rs-plank" style="--w:{abs(a["change"]) / biggest:.4f}"></div></div>'
    f"<b>{a['change']:+.4f}</b></div>"
    for i, (group, a) in enumerate(sorted(ab.items(), key=lambda kv: kv[1]["change"]))
)
st.html(
    f"""
<section class="rs-section">
  <h2>What step 2 relies on</h2>
  <p>The ranker was retrained five more times, each time with one group of evidence taken away, and scored again on the
  test year. The longer the plank, the more NDCG@10 dropped without that group. Recent sales and how long a product
  has been on sale matter most; who-bought-what-together (ALS) adds least, {smallest / biggest:.0%} of the biggest
  effect.</p>
  <p class="rs-planks-title">Drop in NDCG@10 when the group is removed (full system: {B["ndcg@10"][FINAL]["mean"]:.4f})</p>
  <div class="rs-planks" role="img" aria-label="Drop in NDCG@10 for each removed feature group">{planks}</div>
</section>
<script>{asset("reveal.js")}</script>
""",
    unsafe_allow_javascript=True,
)

st.html(
    f"""
<section class="rs-section">
  <h2>How it was built</h2>
  <div class="rs-built">
    <div>
      <h3>Step 1: fill a cart of 150, fast</h3>
      <ul>
        <li><strong>Two-tower model.</strong> One small neural network turns each product into a list of 128 numbers
        from its description and an ID; another turns a shopper's purchase history into 128 numbers in the same space.
        Products whose numbers point the same way as the shopper's are the candidates: one multiplication covers the
        whole catalogue.</li>
        <li><strong>New products.</strong> During training the product ID is randomly hidden half the time, so the
        model learns to place a product from its description alone. That is how it can suggest products released
        after training.</li>
        <li><strong>Bestsellers top up the cart.</strong> The model's top 100 plus the 50 most popular recent products
        make the 150. On its own, the bestseller list finds more purchases in its top 50 than any personalised model;
        together they put {R["candidate_recall@150"]:.0%} of purchases in the cart.</li>
      </ul>
    </div>
    <div>
      <h3>Step 2: choose the 10 for the stand</h3>
      <ul>
        <li><strong>LightGBM LambdaRank,</strong> a model trained to put the right items at the top of a list, using
        14 pieces of evidence per product: the step-1 score, recent and all-time sales, how long it has been on sale,
        description similarity, co-purchase strength, price against the shopper's usual spend, and publisher and
        category matches.</li>
        <li><strong>No peeking.</strong> All evidence is computed from data before the test year. Amazon's star
        ratings and review counts are left out on purpose: they were collected in 2023 and include the test year's
        reviews.</li>
      </ul>
    </div>
  </div>
  <div class="rs-limits">
    <h3>Limits</h3>
    <ul>
      <li>A review stands in for a purchase, and the data only includes shoppers and products with at least 5
      reviews.</li>
      <li>The catalogue is fixed for the whole test year, including products released during it.</li>
      <li>The step-1 model was retrained once at the start of the test year, not continuously as a real shop
      would.</li>
    </ul>
  </div>
  <p class="rs-foot">Built by Isha Tomar &middot; <a href="{REPO}">Code and full results on GitHub</a> &middot;
  Data: Amazon Reviews 2023 (Hou et al., McAuley Lab, UC San Diego)</p>
</section>
"""
)
