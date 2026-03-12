"""
=============================================================
  Zomato Bangalore — Kaggle Dataset Analysis
  Kaggle : https://www.kaggle.com/datasets/himanshupoddar/
           zomato-bangalore-restaurants
  Tools  : Python | Pandas | NumPy | Matplotlib | Seaborn
=============================================================
  Exact Kaggle columns used:
    name, online_order, book_table, rate, votes,
    location, rest_type, dish_liked, cuisines,
    approx_cost(for two people),
    listed_in(type), listed_in(city)

  Usage:
    python zomato_analysis.py
    python zomato_analysis.py --csv /path/to/zomato.csv
=============================================================
"""

import warnings, argparse, os, sys
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import matplotlib.pyplot   as plt
import matplotlib.patches  as mpatches
import matplotlib.gridspec as gridspec
import seaborn             as sns

# ── CLI ───────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--csv", default=None)
args, _ = parser.parse_known_args()

BASE  = os.path.dirname(os.path.abspath(__file__))
CSV   = args.csv or os.path.join(BASE, "data", "zomato.csv")
PLOTS = os.path.join(BASE, "plots")
os.makedirs(PLOTS, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────
RED   = "#E23744"
GOLD  = "#FFB800"
TEAL  = "#00B4D8"
GREEN = "#2DC653"
PAL   = [RED, TEAL, GOLD, GREEN, "#845EC2",
         "#FF6F91", "#00C9A7", "#C34B4B", "#F9C74F", "#90BE6D"]

sns.set_theme(style="darkgrid", rc={
    "axes.facecolor":   "#1E1E2E",
    "figure.facecolor": "#13131F",
    "axes.edgecolor":   "#333355",
    "grid.color":       "#2A2A3F",
    "grid.linewidth":   0.5,
    "text.color":       "#EAEAEA",
    "axes.labelcolor":  "#CCCCDD",
    "xtick.color":      "#AAAACC",
    "ytick.color":      "#AAAACC",
    "axes.titlepad":    14,
})
plt.rcParams["font.family"] = "DejaVu Sans"


def save(fig, name):
    p = os.path.join(PLOTS, name)
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  ✔  {name}")
    plt.close(fig)


def topn(s, n=10):
    return s.dropna().value_counts().head(n)


# ═════════════════════════════════════════════════════════════
# 1.  LOAD
# ═════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  ZOMATO BANGALORE — KAGGLE DATASET ANALYSIS")
print("=" * 60)

if not os.path.exists(CSV):
    sys.exit(f"\n❌  File not found: {CSV}\n"
             "    Download from Kaggle and place at data/zomato.csv\n")

df = pd.read_csv(CSV)
print(f"\n[RAW]  {df.shape[0]:,} rows  x  {df.shape[1]} columns")
print(df.dtypes.to_string())


# ═════════════════════════════════════════════════════════════
# 2.  CLEAN
# ═════════════════════════════════════════════════════════════
print("\n[CLEANING]")

# ── rate → float ──────────────────────────────────────────────
# Kaggle: "4.1/5", "NEW", "-", NaN, " 3.8 /5"
def parse_rate(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().replace("/5", "").strip()
    return np.nan if s in ("NEW", "-", "") else _safe_float(s)

def _safe_float(s):
    try: return float(s)
    except: return np.nan

df["rate"] = df["rate"].apply(parse_rate)

# ── cost → int ────────────────────────────────────────────────
# Kaggle: "300", "1,200", "2500.0", NaN
def parse_cost(v):
    if pd.isna(v): return np.nan
    s = str(v).replace(",", "").strip()
    try: return int(float(s))
    except: return np.nan

df["cost"] = df["approx_cost(for two people)"].apply(parse_cost)

# ── votes → int ───────────────────────────────────────────────
df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype(int)

# ── Yes/No columns ────────────────────────────────────────────
for c in ["online_order", "book_table"]:
    if c in df.columns:
        df[c] = df[c].astype(str).str.strip().str.title()

# ── location / city fallback ──────────────────────────────────
if "listed_in(city)" not in df.columns:
    df["listed_in(city)"] = df.get("location", "Unknown")

# ── rest_type / listed_in(type) fallback ──────────────────────
if "listed_in(type)" not in df.columns:
    df["listed_in(type)"] = df.get("rest_type", "Unknown")

# ── dish_liked fallback ───────────────────────────────────────
if "dish_liked" not in df.columns and "liked_dishes" in df.columns:
    df["dish_liked"] = df["liked_dishes"]

# ── primary_cuisine  (FIRST value from comma-separated list) ──
#    e.g. "North Indian, Mughlai, Chinese"  →  "North Indian"
df["primary_cuisine"] = (df["cuisines"]
                         .dropna()
                         .str.split(",")
                         .str[0]
                         .str.strip())

# ── drop duplicates ───────────────────────────────────────────
before = len(df)
df.drop_duplicates(subset=["name", "location"], keep="first", inplace=True)
print(f"  Duplicates removed  : {before - len(df):,}")

# ── rated subset ──────────────────────────────────────────────
df_r = df[df["rate"].notna()].copy()
print(f"  Unrated restaurants : {df['rate'].isna().sum():,}")
print(f"[CLEAN]  {len(df):,} rows  |  Rated: {len(df_r):,}")

print("\nMissing values (post-clean):")
print(df[["rate", "dish_liked", "cuisines", "cost", "primary_cuisine"]]
      .isnull().sum().to_string())

# ── cost bucket ───────────────────────────────────────────────
bins   = [0, 200, 400, 700, 1000, 1500, 99999]
labels = ["₹0–200", "₹201–400", "₹401–700",
          "₹701–1000", "₹1001–1500", "₹1500+"]
df["cost_bucket"]   = pd.cut(df["cost"],   bins=bins, labels=labels)
df_r["cost_bucket"] = pd.cut(df_r["cost"], bins=bins, labels=labels)

print("\nBasic stats (rated subset):")
print(df_r[["rate", "votes", "cost"]].describe().round(2).to_string())


# ═════════════════════════════════════════════════════════════
# PLOT helpers
# ═════════════════════════════════════════════════════════════
def bar_labels(ax, bars, fmt="{:,}", offset_frac=0.01, fontsize=9):
    """Add value labels on top of each bar."""
    vmax = max(b.get_height() for b in bars) or 1
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2,
                h + vmax * offset_frac,
                fmt.format(int(h)), ha="center", va="bottom",
                fontsize=fontsize, fontweight="bold", color="white")

def hbar_labels(ax, bars, fmt="{:,}", offset_frac=0.01, fontsize=9):
    """Add value labels on right side of horizontal bars."""
    vmax = max(b.get_width() for b in bars) or 1
    for bar in bars:
        w = bar.get_width()
        ax.text(w + vmax * offset_frac,
                bar.get_y() + bar.get_height() / 2,
                fmt.format(int(w)), va="center", fontsize=fontsize, color="white")


# ═════════════════════════════════════════════════════════════
# PLOT 1 — Online Order Distribution
# ═════════════════════════════════════════════════════════════
print("\n[PLOTS]")
cnt = df["online_order"].value_counts()
fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor="#13131F")
fig.suptitle("Online Order vs Dining In", fontsize=18,
             fontweight="bold", color="white", y=1.02)

axes[0].pie(cnt, labels=cnt.index, autopct="%1.1f%%",
            colors=[RED, TEAL], startangle=90,
            wedgeprops=dict(edgecolor="#13131F", linewidth=2.5),
            textprops=dict(color="white", fontsize=13))
for t in axes[0].texts[1::2]:
    t.set_fontsize(14); t.set_fontweight("bold")
axes[0].set_title("Share of Online vs Offline", color="white")
axes[0].set_facecolor("#13131F")

bars = axes[1].bar(cnt.index, cnt.values, color=[RED, TEAL],
                   edgecolor="#13131F", width=0.5)
bar_labels(axes[1], bars, fontsize=12)
axes[1].set_title("Count by Order Type", color="white")
axes[1].set_ylabel("Restaurants", fontsize=11)
axes[1].set_facecolor("#1E1E2E")

plt.tight_layout(); save(fig, "01_online_order_distribution.png")


# ═════════════════════════════════════════════════════════════
# PLOT 2 — Rating Distribution
# ═════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#13131F")
fig.suptitle("Restaurant Rating Analysis", fontsize=18,
             fontweight="bold", color="white", y=1.02)

sns.histplot(df_r["rate"], bins=28, kde=True, ax=axes[0],
             color=RED, edgecolor="#13131F",
             line_kws={"linewidth": 2.5, "color": GOLD})
axes[0].axvline(df_r["rate"].mean(), color=TEAL, linestyle="--",
                linewidth=2, label=f"Mean = {df_r['rate'].mean():.2f}")
axes[0].set_title("Rating Distribution (Rated Only)", color="white")
axes[0].set_xlabel("Rating (out of 5)"); axes[0].set_ylabel("Count")
axes[0].legend(fontsize=11)

# Violin — online vs offline
grps = {k: v.tolist() for k, v in
        df_r.groupby("online_order")["rate"]}
keys  = [k for k in ["No", "Yes"] if k in grps]
if len(keys) == 2:
    parts = axes[1].violinplot([grps[k] for k in keys],
                               positions=[1, 2],
                               showmedians=True, showmeans=True)
    for pc, c in zip(parts["bodies"], [TEAL, RED]):
        pc.set_facecolor(c); pc.set_alpha(0.75)
    parts["cmedians"].set_colors(GOLD)
    parts["cmeans"].set_colors("white")
    for p in ["cbars", "cmins", "cmaxes"]:
        parts[p].set_colors("#AAAACC")
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(["Dine-in Only", "Online Order"], fontsize=12)
    axes[1].set_ylim(1.0, 5.5)
axes[1].set_title("Rating: Online vs Offline", color="white")
axes[1].set_ylabel("Rating")

for ax in axes: ax.set_facecolor("#1E1E2E")
plt.tight_layout(); save(fig, "02_rating_distribution.png")


# ═════════════════════════════════════════════════════════════
# PLOT 3 — Top 20 Restaurants by Votes
# ═════════════════════════════════════════════════════════════
top20 = (df_r.nlargest(20, "votes")
         [["name", "votes", "rate", "rest_type", "location"]]
         .reset_index(drop=True))

fig, ax = plt.subplots(figsize=(13, 9), facecolor="#13131F")
ax.set_facecolor("#1E1E2E")
colors = [RED if i < 3 else TEAL for i in range(len(top20))]
bars = ax.barh(top20["name"], top20["votes"],
               color=colors, edgecolor="#13131F", height=0.75)
for bar, row in zip(bars, top20.itertuples()):
    ax.text(bar.get_width() + top20["votes"].max() * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"★ {row.rate:.1f}  |  {row.rest_type}",
            va="center", fontsize=9, color="#CCCCDD")
ax.set_xlabel("Total Votes", fontsize=13)
ax.set_title("Top 20 Restaurants by Votes", fontsize=18,
             fontweight="bold", color="white")
ax.invert_yaxis()
ax.set_xlim(0, top20["votes"].max() * 1.30)
ax.tick_params(labelsize=9)
ax.legend(handles=[mpatches.Patch(color=RED,  label="Top 3"),
                   mpatches.Patch(color=TEAL, label="Top 4–20")],
          fontsize=11, facecolor="#1E1E2E",
          edgecolor="#333355", labelcolor="white")
plt.tight_layout(); save(fig, "03_top_restaurants_votes.png")


# ═════════════════════════════════════════════════════════════
# PLOT 4 — Cost Analysis (3-panel)
# ═════════════════════════════════════════════════════════════
df_c = df.dropna(subset=["cost"])
fig = plt.figure(figsize=(17, 6), facecolor="#13131F")
gs  = gridspec.GridSpec(1, 3, wspace=0.38)

# 4a — histogram
ax1 = fig.add_subplot(gs[0]); ax1.set_facecolor("#1E1E2E")
sns.histplot(df_c["cost"].clip(upper=3000), bins=40, color=RED,
             edgecolor="#13131F", kde=True, ax=ax1,
             line_kws={"color": GOLD, "linewidth": 2})
ax1.axvline(df_c["cost"].median(), color=TEAL, linestyle="--",
            linewidth=2, label=f"Median ₹{df_c['cost'].median():.0f}")
ax1.set_title("Cost for Two Distribution", color="white", fontsize=13)
ax1.set_xlabel("Approx Cost (₹)"); ax1.set_ylabel("Count")
ax1.legend(fontsize=10)

# 4b — price bucket bar
ax2 = fig.add_subplot(gs[1]); ax2.set_facecolor("#1E1E2E")
bkt = df["cost_bucket"].value_counts().sort_index()
b2  = ax2.bar(bkt.index, bkt.values,
              color=sns.color_palette("RdYlGn", len(bkt))[::-1],
              edgecolor="#13131F", width=0.72)
bar_labels(ax2, b2, fontsize=8)
ax2.set_title("Price Range Popularity", color="white", fontsize=13)
ax2.set_xlabel("Price Range"); ax2.set_ylabel("Restaurants")
ax2.tick_params(axis="x", rotation=30, labelsize=8)

# 4c — boxplot by rest_type
ax3 = fig.add_subplot(gs[2]); ax3.set_facecolor("#1E1E2E")
order3 = (df.dropna(subset=["cost", "rest_type"])
          .groupby("rest_type")["cost"]
          .median()
          .sort_values(ascending=False)
          .head(8).index)
sns.boxplot(data=df[df["rest_type"].isin(order3)].dropna(subset=["cost"]),
            y="rest_type", x="cost", order=order3,
            palette=PAL[:8], ax=ax3,
            flierprops=dict(marker="o", markerfacecolor=RED,
                            markersize=2, alpha=0.3))
ax3.set_xlim(0, 3000)
ax3.set_title("Cost by Restaurant Type", color="white", fontsize=13)
ax3.set_xlabel("Cost (₹, capped ₹3000)"); ax3.set_ylabel("")
ax3.tick_params(labelsize=8)

fig.suptitle("Price Range & Cost Analysis", fontsize=19,
             fontweight="bold", color="white", y=1.02)
save(fig, "04_cost_analysis.png")


# ═════════════════════════════════════════════════════════════
# PLOT 5 — Restaurant Type Analysis
# ═════════════════════════════════════════════════════════════
tc  = topn(df["rest_type"], 12)
avr = (df_r.dropna(subset=["rest_type"])
       .groupby("rest_type")["rate"].mean()
       .reindex(tc.index))

fig, axes = plt.subplots(1, 2, figsize=(15, 7), facecolor="#13131F")
fig.suptitle("Restaurant Type Breakdown", fontsize=18,
             fontweight="bold", color="white", y=1.02)

ax = axes[0]; ax.set_facecolor("#1E1E2E")
bars = ax.barh(tc.index, tc.values,
               color=sns.color_palette("husl", len(tc)),
               edgecolor="#13131F", height=0.72)
hbar_labels(ax, bars)
ax.set_xlabel("Number of Restaurants"); ax.set_title("Count by Type", color="white")
ax.invert_yaxis()

ax2 = axes[1]; ax2.set_facecolor("#1E1E2E")
ax2.scatter(tc.values, avr.values,
            s=tc.values / tc.max() * 600,
            c=range(len(tc)), cmap="plasma",
            edgecolors="white", linewidths=0.8, alpha=0.9)
for i, lbl in enumerate(tc.index):
    ax2.annotate(lbl, (tc.iloc[i], avr.iloc[i]),
                 textcoords="offset points", xytext=(8, 2),
                 fontsize=8, color="#CCCCDD")
ax2.set_xlabel("Number of Restaurants")
ax2.set_ylabel("Average Rating")
ax2.set_title("Popularity vs Rating  (bubble = count)", color="white")
ax2.set_ylim(1, 5)

for ax in axes: ax.tick_params(labelsize=9)
plt.tight_layout(); save(fig, "05_restaurant_type_analysis.png")


# ═════════════════════════════════════════════════════════════
# PLOT 6 — Neighbourhood (location) Analysis
# ═════════════════════════════════════════════════════════════
top_locs = topn(df["location"], 12).index
df_l  = df[df["location"].isin(top_locs)]
df_lr = df_r[df_r["location"].isin(top_locs)]

loc_stats = df_lr.groupby("location").agg(
    count=("name",         "count"),
    avg_rating=("rate",    "mean"),
    avg_cost=("cost",      "mean"),
    online_pct=("online_order", lambda x: (x == "Yes").mean() * 100)
).reset_index().sort_values("count", ascending=False)

fig, axes = plt.subplots(2, 2, figsize=(16, 11), facecolor="#13131F")
fig.suptitle("Neighbourhood-wise Restaurant Intelligence (Top 12)",
             fontsize=18, fontweight="bold", color="white", y=1.01)
pal_loc = sns.color_palette("Set2", len(loc_stats))

for (col, ax, title, unit) in [
    ("count",      axes[0,0], "Restaurants per Neighbourhood",  ""),
    ("avg_rating", axes[0,1], "Avg Rating per Neighbourhood",   "★"),
    ("avg_cost",   axes[1,0], "Avg Cost for Two (₹)",           "₹"),
    ("online_pct", axes[1,1], "Online Order Adoption (%)",      "%"),
]:
    ax.set_facecolor("#1E1E2E")
    vals = loc_stats[col].fillna(0)
    bs   = ax.bar(loc_stats["location"], vals,
                  color=pal_loc, edgecolor="#13131F", width=0.65)
    for b, v in zip(bs, vals):
        lbl = (f"₹{v:.0f}" if unit == "₹"
               else f"{v:.1f}{unit}" if unit
               else f"{v:,.0f}")
        ax.text(b.get_x() + b.get_width()/2,
                b.get_height() + vals.max() * 0.012,
                lbl, ha="center", fontsize=7.5,
                fontweight="bold", color="white")
    ax.set_title(title, color="white", fontsize=13)
    ax.tick_params(axis="x", rotation=35, labelsize=7)
    if col == "online_pct":
        ax.set_ylim(0, 100)
        ax.axhline(50, color=GOLD, linestyle="--",
                   linewidth=1.5, label="50% line")
        ax.legend(fontsize=9, facecolor="#1E1E2E",
                  edgecolor="#333355", labelcolor="white")

plt.tight_layout(); save(fig, "06_neighbourhood_analysis.png")


# ═════════════════════════════════════════════════════════════
# PLOT 7 — Cuisine Analysis
#   Uses  primary_cuisine  (first item from the comma-separated list)
#   AND   all_cuisines      (every individual cuisine, exploded)
# ═════════════════════════════════════════════════════════════
# --- all individual cuisines (exploded) ---
all_cuisines = (df["cuisines"]
                .dropna()
                .str.split(",")
                .explode()
                .str.strip()
                .replace("", np.nan)
                .dropna())
cuisine_counts = all_cuisines.value_counts().head(15)

# --- avg rating per primary_cuisine ---
cuisine_rating = (df_r
                  .dropna(subset=["primary_cuisine"])
                  .groupby("primary_cuisine")["rate"]
                  .mean()
                  .reindex(cuisine_counts.index)
                  .dropna())

fig, axes = plt.subplots(1, 2, figsize=(15, 8), facecolor="#13131F")
fig.suptitle("Cuisine Popularity & Ratings", fontsize=18,
             fontweight="bold", color="white", y=1.02)

ax = axes[0]; ax.set_facecolor("#1E1E2E")
ax.barh(cuisine_counts.index[::-1], cuisine_counts.values[::-1],
        color=sns.color_palette("rocket_r", len(cuisine_counts)),
        edgecolor="#13131F", height=0.72)
for i, (idx, val) in enumerate(
        zip(cuisine_counts.index[::-1], cuisine_counts.values[::-1])):
    ax.text(val + cuisine_counts.max() * 0.012, i,
            f"{val:,}", va="center", fontsize=10, color="white")
ax.set_title("Top 15 Cuisines  (all restaurants)", color="white")
ax.set_xlabel("Number of Restaurants")

ax2 = axes[1]; ax2.set_facecolor("#1E1E2E")
mean_r = df_r["rate"].mean()
cr = cuisine_rating.sort_values(ascending=True)
colors_cr = [GREEN if v >= mean_r else RED for v in cr.values]
ax2.barh(cr.index, cr.values, color=colors_cr,
         edgecolor="#13131F", height=0.72)
for i, (idx, val) in enumerate(zip(cr.index, cr.values)):
    ax2.text(val + 0.02, i, f"{val:.2f}",
             va="center", fontsize=10, color="white")
ax2.axvline(mean_r, color=GOLD, linestyle="--", linewidth=2,
            label=f"Overall avg {mean_r:.2f}")
ax2.set_title("Avg Rating by Primary Cuisine", color="white")
ax2.set_xlabel("Average Rating")
ax2.set_xlim(1, 5)
ax2.legend(fontsize=10, facecolor="#1E1E2E",
           edgecolor="#333355", labelcolor="white")

plt.tight_layout(); save(fig, "07_cuisine_analysis.png")


# ═════════════════════════════════════════════════════════════
# PLOT 8 — Heatmap: rest_type × location
# ═════════════════════════════════════════════════════════════
top_types = topn(df_r["rest_type"], 8).index
top_locs2 = topn(df_r["location"],  10).index

pivot = (df_r[df_r["rest_type"].isin(top_types) &
              df_r["location"].isin(top_locs2)]
         .pivot_table(values="rate",
                      index="rest_type", columns="location",
                      aggfunc="mean"))

fig, ax = plt.subplots(figsize=(15, 7), facecolor="#13131F")
ax.set_facecolor("#1E1E2E")
sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn",
            linewidths=0.4, linecolor="#13131F", ax=ax,
            annot_kws={"size": 8, "weight": "bold"},
            cbar_kws={"label": "Avg Rating"},
            vmin=2.5, vmax=4.8)
ax.set_title("Average Rating: Restaurant Type × Neighbourhood",
             fontsize=16, fontweight="bold", color="white", pad=16)
ax.set_xlabel("Neighbourhood", fontsize=12, color="#CCCCDD")
ax.set_ylabel("Restaurant Type", fontsize=12, color="#CCCCDD")
ax.tick_params(colors="#AAAACC", labelsize=8)
ax.collections[0].colorbar.ax.yaxis.label.set_color("white")
ax.collections[0].colorbar.ax.tick_params(colors="white")
plt.tight_layout(); save(fig, "08_heatmap_type_location.png")


# ═════════════════════════════════════════════════════════════
# PLOT 9 — Online Order Impact
# ═════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(17, 6), facecolor="#13131F")
fig.suptitle("Impact of Online Ordering", fontsize=18,
             fontweight="bold", color="white", y=1.02)

# KDE
ax = axes[0]; ax.set_facecolor("#1E1E2E")
for grp, col, lbl in [("Yes", RED, "Online Order"),
                       ("No",  TEAL, "Dine-in Only")]:
    d = df_r[df_r["online_order"] == grp]["rate"].dropna()
    if len(d) > 5:
        sns.kdeplot(d, ax=ax, color=col, fill=True, alpha=0.35,
                    linewidth=2, label=f"{lbl}  (μ={d.mean():.2f})")
ax.set_title("Rating Distribution", color="white")
ax.set_xlabel("Rating")
ax.legend(fontsize=10, facecolor="#1E1E2E",
          edgecolor="#333355", labelcolor="white")

# Avg votes
ax2 = axes[1]; ax2.set_facecolor("#1E1E2E")
vavg = (df_r.groupby("online_order")["votes"]
        .mean().reindex(["No","Yes"]).dropna())
bs = ax2.bar(vavg.index, vavg.values,
             color=[TEAL, RED], width=0.45, edgecolor="#13131F")
bar_labels(ax2, bs, fmt="{:.0f}", fontsize=12)
ax2.set_title("Avg Votes per Restaurant", color="white")
ax2.set_xlabel("Online Order"); ax2.set_ylabel("Avg Votes")

# Cost vs Rating scatter
ax3 = axes[2]; ax3.set_facecolor("#1E1E2E")
for grp, col, mk in [("Yes", RED, "o"), ("No", TEAL, "s")]:
    pool = df_r[(df_r["online_order"] == grp) & df_r["cost"].notna()]
    sub  = pool.sample(min(500, len(pool)), random_state=42)
    ax3.scatter(sub["cost"].clip(upper=2500), sub["rate"],
                c=col, alpha=0.35, s=12, marker=mk,
                label="Online" if grp=="Yes" else "Dine-in")
ax3.set_title("Cost vs Rating  (capped ₹2500)", color="white")
ax3.set_xlabel("Cost for Two (₹)"); ax3.set_ylabel("Rating")
ax3.legend(fontsize=10, facecolor="#1E1E2E",
           edgecolor="#333355", labelcolor="white")

for ax in axes: ax.tick_params(labelsize=10)
plt.tight_layout(); save(fig, "09_online_order_impact.png")


# ═════════════════════════════════════════════════════════════
# PLOT 10 — Correlation Heatmap
# ═════════════════════════════════════════════════════════════
df_corr = df_r[["rate", "votes", "cost"]].dropna().copy()
df_corr["Online Order"]  = (df_r["online_order"] == "Yes").astype(int)
df_corr["Table Booking"] = (df_r["book_table"]   == "Yes").astype(int)
df_corr.columns = ["Rating", "Votes", "Cost (₹)", "Online Order", "Table Booking"]

fig, ax = plt.subplots(figsize=(9, 7), facecolor="#13131F")
ax.set_facecolor("#1E1E2E")
sns.heatmap(df_corr.corr(), annot=True, fmt=".3f",
            cmap="coolwarm", center=0,
            linewidths=0.5, linecolor="#13131F",
            ax=ax, square=True,
            annot_kws={"size": 12, "weight": "bold"},
            cbar_kws={"shrink": 0.8, "label": "Correlation"})
ax.set_title("Feature Correlation Matrix", fontsize=16,
             fontweight="bold", color="white", pad=14)
ax.tick_params(colors="#AAAACC", labelsize=11)
ax.collections[0].colorbar.ax.yaxis.label.set_color("white")
ax.collections[0].colorbar.ax.tick_params(colors="white")
plt.tight_layout(); save(fig, "10_correlation_heatmap.png")


# ═════════════════════════════════════════════════════════════
# PLOT 11 — Table Booking Analysis
# ═════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor="#13131F")
fig.suptitle("Table Booking Behaviour", fontsize=18,
             fontweight="bold", color="white", y=1.02)

bc = df["book_table"].value_counts()
axes[0].set_facecolor("#13131F")
axes[0].pie(bc, labels=bc.index, autopct="%1.1f%%",
            colors=[GOLD, TEAL], startangle=140,
            wedgeprops=dict(edgecolor="#13131F", linewidth=2.5),
            textprops=dict(color="white", fontsize=13))
axes[0].set_title("Table Booking Share", color="white")

br = df_r.groupby("book_table")["rate"].mean()
axes[1].set_facecolor("#1E1E2E")
bs2 = axes[1].bar(br.index, br.values,
                  color=[TEAL, GOLD], width=0.45, edgecolor="#13131F")
for b, v in zip(bs2, br.values):
    axes[1].text(b.get_x() + b.get_width()/2,
                 b.get_height() + 0.02,
                 f"{v:.3f}", ha="center", fontsize=14,
                 fontweight="bold", color="white")
axes[1].set_title("Avg Rating: Book Table vs Walk-in", color="white")
axes[1].set_xlabel("Book Table"); axes[1].set_ylabel("Avg Rating")
axes[1].set_ylim(0, 5)
plt.tight_layout(); save(fig, "11_table_booking_analysis.png")


# ═════════════════════════════════════════════════════════════
# PLOT 12 — Votes Distribution
# ═════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#13131F")
fig.suptitle("Restaurant Engagement — Votes Analysis", fontsize=18,
             fontweight="bold", color="white", y=1.02)

ax = axes[0]; ax.set_facecolor("#1E1E2E")
sns.histplot(df_r[df_r["votes"] > 0]["votes"], bins=50,
             color=TEAL, edgecolor="#13131F",
             log_scale=(True, False), ax=ax)
ax.set_title("Vote Distribution  (log x-scale)", color="white")
ax.set_xlabel("Votes (log)"); ax.set_ylabel("Count")

ax2 = axes[1]; ax2.set_facecolor("#1E1E2E")
loc_votes = (df_r.groupby("location")["votes"]
             .sum().nlargest(12).sort_values())
ax2.barh(loc_votes.index, loc_votes.values,
         color=sns.color_palette("magma", len(loc_votes)),
         edgecolor="#13131F", height=0.72)
for i, (loc, v) in enumerate(zip(loc_votes.index, loc_votes.values)):
    ax2.text(v + loc_votes.max()*0.012, i,
             f"{v:,}", va="center", fontsize=9, color="white")
ax2.set_title("Total Votes by Neighbourhood (Top 12)", color="white")
ax2.set_xlabel("Total Votes")

for ax in axes: ax.tick_params(labelsize=9)
plt.tight_layout(); save(fig, "12_votes_analysis.png")


# ═════════════════════════════════════════════════════════════
# PLOT 13 — Liked Dishes Word Cloud (bar chart)
# ═════════════════════════════════════════════════════════════
if "dish_liked" in df.columns:
    dishes = (df["dish_liked"]
              .dropna()
              .str.split(",")
              .explode()
              .str.strip()
              .replace("", np.nan)
              .dropna())
    top_dishes = dishes.value_counts().head(20)

    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#13131F")
    ax.set_facecolor("#1E1E2E")
    bars = ax.barh(top_dishes.index[::-1], top_dishes.values[::-1],
                   color=sns.color_palette("flare", len(top_dishes)),
                   edgecolor="#13131F", height=0.75)
    hbar_labels(ax, bars)
    ax.set_title("Top 20 Most-Liked Dishes (from dish_liked column)",
                 fontsize=16, fontweight="bold", color="white")
    ax.set_xlabel("Mentions", fontsize=12)
    ax.tick_params(labelsize=9)
    plt.tight_layout(); save(fig, "13_liked_dishes.png")


# ═════════════════════════════════════════════════════════════
# PLOT 14 — Executive Dashboard
# ═════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(19, 13), facecolor="#0D0D1A")
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.42)
fig.suptitle("🍽  Zomato Bangalore — Executive Dashboard",
             fontsize=22, fontweight="bold", color="white", y=0.98)
CB = "#1A1A2E"

def card(pos):
    a = fig.add_subplot(pos)
    a.set_facecolor(CB)
    for sp in a.spines.values(): sp.set_edgecolor("#333355")
    return a

# KPI tiles
kpis = [
    ("Total\nRestaurants",     f"{len(df):,}",                                RED),
    ("Avg Rating",             f"{df_r['rate'].mean():.2f} ★",                GOLD),
    ("Online Order\nAdoption", f"{(df['online_order']=='Yes').mean()*100:.1f}%", GREEN),
    ("Avg Cost\nfor Two",      f"₹{df['cost'].mean():.0f}",                   TEAL),
]
for col, (title, value, color) in enumerate(kpis):
    a = fig.add_subplot(gs[0, col])
    a.set_facecolor(CB); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(2.5)
    a.text(0.5, 0.62, value, ha="center", va="center", fontsize=23,
           fontweight="bold", color=color, transform=a.transAxes)
    a.text(0.5, 0.25, title, ha="center", va="center", fontsize=11,
           color="#AAAACC", transform=a.transAxes)

# Row 1 — type bar | rating KDE
a1 = card(gs[1, :2])
tc2 = topn(df["rest_type"], 7)
a1.barh(tc2.index[::-1], tc2.values[::-1],
        color=sns.color_palette("husl", 7), edgecolor="#0D0D1A", height=0.65)
a1.set_title("Top Restaurant Types", color="white", fontsize=13)
a1.tick_params(labelsize=8)

a2 = card(gs[1, 2:])
sns.kdeplot(df_r["rate"], ax=a2, fill=True, color=RED, alpha=0.5, linewidth=2)
a2.axvline(df_r["rate"].mean(), color=GOLD, linestyle="--", linewidth=2,
           label=f"Mean {df_r['rate'].mean():.2f}")
a2.legend(fontsize=9, facecolor=CB, edgecolor="#333355", labelcolor="white")
a2.set_title("Rating Distribution", color="white", fontsize=13)
a2.set_xlabel("Rating", fontsize=10)

# Row 2 — neighbourhood | cost bucket
a3 = card(gs[2, :2])
nc = topn(df["location"], 8)
a3.bar(range(len(nc)), nc.values,
       color=sns.color_palette("Set2", len(nc)), edgecolor="#0D0D1A")
a3.set_xticks(range(len(nc)))
a3.set_xticklabels(nc.index, rotation=35, ha="right", fontsize=7)
a3.set_title("Restaurants by Neighbourhood", color="white", fontsize=13)

a4 = card(gs[2, 2:])
bkt2 = df["cost_bucket"].value_counts().sort_index()
a4.bar(range(len(bkt2)), bkt2.values,
       color=sns.color_palette("RdYlGn", len(bkt2))[::-1],
       edgecolor="#0D0D1A")
a4.set_xticks(range(len(bkt2)))
a4.set_xticklabels(bkt2.index, rotation=35, ha="right", fontsize=7)
a4.set_title("Price Range Popularity", color="white", fontsize=13)

save(fig, "14_executive_dashboard.png")


# ═════════════════════════════════════════════════════════════
# KEY FINDINGS
# ═════════════════════════════════════════════════════════════
online_pct = (df["online_order"] == "Yes").mean() * 100
book_pct   = (df["book_table"]   == "Yes").mean() * 100
top_loc    = topn(df["location"],  1).index[0]
top_type   = topn(df["rest_type"], 1).index[0]
top_cuis   = all_cuisines.value_counts().index[0]
best_type  = (df_r.groupby("rest_type")["rate"]
              .mean().dropna().idxmax())
pop_price  = df["cost_bucket"].value_counts().idxmax()
bk_diff    = (df_r.groupby("book_table")["rate"].mean().get("Yes",0) -
              df_r.groupby("book_table")["rate"].mean().get("No",0))

print("\n" + "="*60)
print("  KEY FINDINGS")
print("="*60)
print(f"""
  Total restaurants        : {len(df):,}
  Rated restaurants        : {len(df_r):,}  ({len(df_r)/len(df)*100:.1f}%)
  Avg Rating               : {df_r['rate'].mean():.2f} / 5.0
  Median Rating            : {df_r['rate'].median():.1f}
  Online Order Adoption    : {online_pct:.1f}%
  Table Booking Rate       : {book_pct:.1f}%
  Table-booking uplift     : {bk_diff:+.3f} rating points
  Top Neighbourhood        : {top_loc}
  Top Restaurant Type      : {top_type}
  Best-Rated Type          : {best_type}
  Most Popular Cuisine     : {top_cuis}
  Most Popular Price Range : {pop_price}
  Avg Cost for Two         : ₹{df['cost'].mean():.0f}
  Median Cost for Two      : ₹{df['cost'].median():.0f}

  All plots saved to       : {PLOTS}
""")
print("="*60 + "\n")