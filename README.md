# SmartCart — Customer Segmentation with Unsupervised Learning

Segments retail customers into behavioral groups using clustering, so marketing efforts can be
targeted by spending power and household profile instead of treated as one-size-fits-all.

## Dataset

`smartcart_customers.csv` — 2,240 customers, 21 raw fields covering demographics
(`Year_Birth`, `Education`, `Marital_Status`, `Income`, `Kidhome`, `Teenhome`), enrollment date
(`Dt_Customer`), purchase history (`Recency`, spend across 6 product categories, purchase counts
by channel), and campaign response (`Complain`, `Response`).

## Pipeline

1. **Cleaning** — median-impute missing `Income`
2. **Feature engineering** — `Age`, `Customer_Tenure_Days`, `Total_Spending` (sum of category
   spend), `Total_Children`, simplified `Education` tiers, `Living_With` (Partner / Alone)
3. **Outlier removal** — drop `Age` ≥ 90 and `Income` ≥ ₹600,000
4. **Encoding & scaling** — one-hot encode categoricals, `StandardScaler` on all features
5. **Dimensionality reduction** — PCA to 3 components for clustering and visualization
6. **Choosing k** — elbow method (`kneed`) and silhouette score both point to **k = 4**
7. **Clustering** — K-Means and Agglomerative (Ward linkage) compared; Agglomerative used for
   final cluster characterization
8. **Cluster profiling** — group-wise means to interpret each segment

## Results

| Cluster | Size | Avg. Income | Avg. Spending | Avg. Children | Household |
|---|---|---|---|---|---|
| 0 | 905 | ₹39.7k | ₹222 | 1.2 | With partner |
| 1 | 534 | ₹72.8k | ₹1,237 | 0.5 | With partner |
| 2 | 444 | ₹37.0k | ₹166 | 1.3 | Living alone |
| 3 | 353 | ₹70.7k | ₹1,190 | 0.5 | Living alone |

Income and household composition — not age or recency — are the strongest drivers of spend:
high-income, low-children customers (clusters 1 & 3) spend roughly 5–7x more than
budget-conscious households with children (clusters 0 & 2), regardless of whether they live
with a partner.

## Setup

```bash
git clone <your-repo-url>
cd smartcart-customer-segmentation
pip install -r requirements.txt
jupyter notebook smartcart.ipynb
```

## Project Structure

```
.
├── smartcart.ipynb          # full analysis: EDA → features → clustering → profiling
├── smartcart_customers.csv  # raw dataset
├── requirements.txt
└── README.md
```
