# 🍽️ Zomato Restaurant Data Analysis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-1.x-013243?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557c)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12%2B-4c72b0)
![License](https://img.shields.io/badge/License-MIT-green)

> **End-to-end exploratory data analysis on Zomato restaurant data** — uncovering consumer ordering behaviour, restaurant popularity patterns, cuisine trends, price sensitivity, and city-level intelligence using Python's core data science stack.

---

## 📸 Preview

| Executive Dashboard | Online Order Analysis |
|---|---|
| ![dashboard](plots/12_executive_dashboard.png) | ![online](plots/01_online_order_distribution.png) |

| Cost Analysis | City Intelligence |
|---|---|
| ![cost](plots/04_cost_analysis.png) | ![city](plots/06_city_analysis.png) |

---

## 📁 Project Structure

```
zomato_analysis/
│
├── data/
│   ├── zomato.csv               # Dataset (1 000 restaurants)
│   └── generate_dataset.py      # Synthetic data generator
│
├── plots/                       # All 12 generated visualisations
│   ├── 01_online_order_distribution.png
│   ├── 02_rating_distribution.png
│   ├── 03_top_restaurants_votes.png
│   ├── 04_cost_analysis.png
│   ├── 05_restaurant_type_analysis.png
│   ├── 06_city_analysis.png
│   ├── 07_cuisine_analysis.png
│   ├── 08_heatmap_type_city.png
│   ├── 09_online_order_impact.png
│   ├── 10_correlation_heatmap.png
│   ├── 11_table_booking_analysis.png
│   └── 12_executive_dashboard.png
│
├── notebooks/
│   └── zomato_analysis.ipynb    # Jupyter notebook (same analysis)
│
├── zomato_analysis.py           # Main analysis script
├── requirements.txt
└── README.md
```

---

## 🔍 Analysis Objectives

| # | Question | Chart |
|---|---|---|
| 1 | What proportion of restaurants accept online orders? | Pie + Bar |
| 2 | How are restaurant ratings distributed? | Histogram + Violin |
| 3 | Which restaurants are most popular (by votes)? | Horizontal Bar |
| 4 | What price ranges do customers prefer? | Histogram + Bucket Bar + Boxplot |
| 5 | Which restaurant types are most common and best rated? | Bar + Bubble Scatter |
| 6 | How does restaurant density/quality vary across cities? | 4-panel city grid |
| 7 | What cuisines are most popular and best rated? | Horizontal Bar pair |
| 8 | Do certain restaurant types perform better in specific cities? | Heatmap |
| 9 | Does online ordering affect ratings, votes, and cost? | KDE + Bar + Scatter |
| 10 | What features correlate with higher ratings? | Correlation Heatmap |
| 11 | Do restaurants with table booking get better ratings? | Pie + Bar |
| 12 | — | Executive KPI Dashboard |

---

## 📊 Dataset Schema

| Column | Type | Description |
|---|---|---|
| `name` | str | Restaurant name |
| `online_order` | Yes/No | Accepts online orders |
| `book_table` | Yes/No | Table reservation available |
| `rate` | float | Rating (0 = unrated) |
| `votes` | int | Total votes received |
| `approx_cost(for two people)` | int | Estimated cost for 2 (₹) |
| `listed_in(type)` | str | Restaurant category |
| `listed_in(city)` | str | City location |
| `cuisines` | str | Primary cuisine served |
| `liked_dishes` | str | Popular dishes (tags) |

---

## 💡 Key Findings

```
✅  64.2% of restaurants accept online orders
✅  Fine Dining restaurants have the highest average ratings
✅  ₹201–₹400 is the most popular price range
✅  Bangalore has the highest restaurant density
✅  North Indian is the most popular cuisine
✅  Table-booking restaurants consistently outperform walk-in only
✅  Online-order restaurants attract ~10% higher engagement (votes)
✅  Average rating across all restaurants: 3.73 / 5.0
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/zomato-data-analysis.git
cd zomato-data-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the analysis
```bash
# Generate dataset (if not already present)
python data/generate_dataset.py

# Run full analysis + save all 12 plots
python zomato_analysis.py
```

### 4. Open the Jupyter Notebook
```bash
jupyter notebook notebooks/zomato_analysis.ipynb
```

---

## 🛠 Tech Stack

| Library | Purpose |
|---|---|
| **Pandas** | Data loading, cleaning, groupby aggregations |
| **NumPy** | Numerical operations, array manipulation |
| **Matplotlib** | Base plotting, subplots, GridSpec layouts |
| **Seaborn** | Statistical plots: violin, KDE, heatmap, boxplot |

---

## 📈 Visualisation Highlights

- **Dark theme** with Zomato-brand colour palette
- **12 publication-ready plots** covering all analysis dimensions
- **Executive Dashboard** — KPI tiles + 4 summary charts in one view
- **Violin plots** comparing rating distributions across order types
- **Bubble scatter** — restaurant type popularity vs quality
- **GridSpec heatmap** — rating cross-tabulation (type × city)

---

## 📌 Using Your Own Data

To use the real Zomato dataset from Kaggle:

1. Download from [Kaggle – Zomato Bangalore Restaurants](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants)
2. Replace `data/zomato.csv` with the downloaded file
3. Adjust column names in `zomato_analysis.py` to match the original schema (mainly `rate` and `approx_cost(for two people)` should already match)

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">Made with ❤️ using Python & Zomato data</p>
