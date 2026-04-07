# Databricks notebook source
# MAGIC %md
# MAGIC ## Setting Environment 

# COMMAND ----------

pip install cvxpy

# COMMAND ----------

# ============================================================
# 0. Setup: Spark session and Python libraries
# ============================================================

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

import numpy as np
import pandas as pd

# For FE regression (two-way fixed effects)
import statsmodels.api as sm

# For convex weight optimization
import cvxpy as cp

# ------------------------------------------------------------
# Create a SparkSession (in Databricks or local PySpark env)
# ------------------------------------------------------------
spark = SparkSession.builder \
    .appName("BlendedPricing_Simulation") \
    .getOrCreate()



# COMMAND ----------

# MAGIC %md
# MAGIC # 1. Section 5.2 Data Center Simulation

# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Constrcut Simulation Datasets

# COMMAND ----------

# DBTITLE 1,Two Senarios
# ============================================================
# 1. Construct synthetic data
# ============================================================

from pyspark.sql import SparkSession
from pyspark.sql import types as T

# ------------------------------------------------------------
# Create or get SparkSession
# ------------------------------------------------------------
spark = SparkSession.builder \
    .appName("BlendedPricing_Simulation") \
    .getOrCreate()

# ------------------------------------------------------------
# Scenario A: J=4 campuses, I=3 products
# ------------------------------------------------------------
# Products: standardized server trays A, B, C
# Campuses: E1 (most expensive), E2, E3, E4 (cheapest)
# Local prices: A < B < C at every campus
# Quantities are designed so that:
#   - A is mostly deployed in expensive campuses
#   - B is mostly deployed in cheap campuses
# to induce Simpson-type reversals for naive aggregation.

data_small_raw = [
    # product, campus, price, quantity
    # Campus E1
    ("A", "E1", 10.0, 70),
    ("B", "E1", 12.0,  5),
    ("C", "E1", 14.0, 25),
    # Campus E2
    ("A", "E2",  8.0, 20),
    ("B", "E2", 10.0,  5),
    ("C", "E2", 12.0, 25),
    # Campus E3
    ("A", "E3",  6.0,  5),
    ("B", "E3",  8.0, 20),
    ("C", "E3", 10.0, 25),
    # Campus E4
    ("A", "E4",  4.0,  5),
    ("B", "E4",  6.0, 70),
    ("C", "E4",  8.0, 25),
]

# Explicitly cast price and quantity to float to match DoubleType()
data_small = [
    (prod, campus, float(price), float(qty))
    for (prod, campus, price, qty) in data_small_raw
]

schema_small = T.StructType([
    T.StructField("product",  T.StringType(), nullable=False),
    T.StructField("campus",   T.StringType(), nullable=False),
    T.StructField("price",    T.DoubleType(), nullable=False),
    T.StructField("quantity", T.DoubleType(), nullable=False),
])

df_small = spark.createDataFrame(data_small, schema=schema_small)

print("=== Scenario A: df_small ===")
df_small.show()

# ------------------------------------------------------------
# Scenario B: J=8 campuses, I=5 products
# ------------------------------------------------------------
# Products: P1, P2, P3, P4, P5 (standardized trays)
# Campuses: C1 ... C8
# Price structure: price_ij = base_j + offset_i,
#   so that at each campus, P1 < P2 < ... < P5.
# Quantity patterns are chosen to generate heterogeneous
# location mixes and potential Simpson-type reversals.

products_large = ["P1", "P2", "P3", "P4", "P5"]
campuses_large = ["C1","C2","C3","C4","C5","C6","C7","C8"]

# Base price by campus (C1 most expensive, C8 cheapest)
base_price_by_campus = {
    "C1": 14.0,
    "C2": 13.0,
    "C3": 12.0,
    "C4": 11.0,
    "C5": 10.0,
    "C6":  9.0,
    "C7":  8.0,
    "C8":  7.0,
}

# Product-specific offsets to maintain ordering across all campuses
# P1 cheapest, P5 most expensive
offset_by_product = {
    "P1": 0.0,
    "P2": 1.0,
    "P3": 2.0,
    "P4": 3.0,
    "P5": 4.0,
}

# Quantity patterns by product across the 8 campuses.
# Each list is (C1,...,C8). Patterns are intentionally heterogeneous:
#   - P1 skewed toward expensive campuses,
#   - P5 skewed toward cheaper campuses, etc.
quantity_patterns = {
    "P1": [50, 30, 10,  5,  3,  1,  0,  1],
    "P2": [ 5,  5, 10, 20, 25, 15, 10, 10],
    "P3": [ 5, 10, 20, 20, 20, 10, 10,  5],
    "P4": [ 2,  3, 10, 15, 20, 25, 25,  0],
    "P5": [ 0,  2,  5, 10, 20, 25, 30,  8],
}

rows_large = []
for prod in products_large:
    pattern = quantity_patterns[prod]
    total_q = sum(pattern)
    # Scale so each product has total quantity ≈ 200
    scale = 200.0 / float(total_q)
    for campus, w in zip(campuses_large, pattern):
        qty = float(w) * scale
        price = float(base_price_by_campus[campus] + offset_by_product[prod])
        rows_large.append((prod, campus, price, qty))

schema_large = T.StructType([
    T.StructField("product",  T.StringType(), nullable=False),
    T.StructField("campus",   T.StringType(), nullable=False),
    T.StructField("price",    T.DoubleType(), nullable=False),
    T.StructField("quantity", T.DoubleType(), nullable=False),
])

df_large = spark.createDataFrame(rows_large, schema=schema_large)

print("=== Scenario B: df_large (first 20 rows) ===")
df_large.show(20, truncate=False)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Helper functions for blended pricing operators and metrics

# COMMAND ----------

# DBTITLE 1,Naive + 2 Methods
# ============================================================
# 2. Helper functions for blended pricing operators and metrics
# ============================================================

# ------------------------------------------------------------
# 2.1 Naive blended price: product-specific quantity weights
#     bar_p_i = sum_j (q_ij / Q_i) * p_ij
# ------------------------------------------------------------

def compute_naive_world_prices(df):
    """
    Compute naive blended prices using product-specific location mix.
    Returns a Spark DataFrame with columns: product, world_price_naive.
    """
    # Weighted average by product
    df_agg = (df
        .groupBy("product")
        .agg(
            (F.sum(F.col("price") * F.col("quantity")) / 
             F.sum("quantity")).alias("world_price_naive")
        )
    )
    return df_agg


# ------------------------------------------------------------
# 2.2 FE-based world prices (two-way fixed effects)
# ------------------------------------------------------------

def compute_fe_world_prices(df):
    """
    Compute FE-based blended prices using a two-way fixed-effect model:
        p_ij = alpha_i + gamma_j + eps_ij,
    estimated by quantity-weighted least squares.
    Returns a Spark DataFrame: product, world_price_fe.
    """
    # Collect to pandas for FE regression (data is small at (I * J) level)
    pdf = df.select("product", "campus", "price", "quantity").toPandas()
    
    # Create dummy variables for products and campuses
    # We exclude one product and one campus to avoid perfect collinearity.
    prod_dummies = pd.get_dummies(pdf["product"], prefix="prod", drop_first=True)
    camp_dummies = pd.get_dummies(pdf["campus"],  prefix="camp", drop_first=True)
    
    # Design matrix: intercept + product dummies + campus dummies
    X = pd.concat([pd.Series(1.0, index=pdf.index, name="intercept"),
                   prod_dummies, camp_dummies], axis=1)
    y = pdf["price"]
    w = pdf["quantity"]
    
    # Weighted least squares
    model = sm.WLS(y, X, weights=w)
    results = model.fit()
    
    params = results.params
    
    # Reconstruct alpha_i (product effects) from parameters.
    # Let the dropped product be the "base" product, with alpha_base as intercept.
    products = sorted(pdf["product"].unique())
    campuses = sorted(pdf["campus"].unique())
    
    base_product = products[0]  # the one without a dummy
    # For simplicity, we treat "intercept" + zero product dummy as alpha_base + gamma_base (in practice
    # one could choose a different normalization; here we only need relative alpha_i).
    # We will reconstruct product-specific "alpha_i" up to a constant, then adjust with delta to enforce cost preservation.
    
    # Build alpha_i as: alpha_base = intercept, alpha_j = intercept + coeff(prod_j_dummy)
    alpha_hat = {}
    intercept = params["intercept"]
    
    for prod in products:
        if prod == base_product:
            alpha_hat[prod] = intercept
        else:
            dummy_name = f"prod_{prod}"
            alpha_hat[prod] = intercept + params.get(dummy_name, 0.0)
    
    # Compute preliminary world prices tilde_p_i = alpha_hat[i]
    tilde_p = alpha_hat  # dict: product -> tilde_p_i
    
    # Compute total quantity and realized cost C in Spark
    Q_df = (df
        .groupBy("product")
        .agg(F.sum("quantity").alias("Q_i"))
    )
    Q_pd = Q_df.toPandas().set_index("product")["Q_i"].to_dict()
    
    C = df.select(F.sum(F.col("price") * F.col("quantity")).alias("C")).collect()[0]["C"]
    
    # Compute sum_i tilde_p_i * Q_i
    sum_tilde_p_Q = sum(tilde_p[prod] * Q_pd[prod] for prod in products)
    sum_Q = sum(Q_pd.values())
    
    # Delta to enforce cost preservation
    delta = (C - sum_tilde_p_Q) / sum_Q
    
    world_price_fe = {prod: tilde_p[prod] + delta for prod in products}
    
    # Convert to Spark DataFrame
    rows = [(prod, float(world_price_fe[prod])) for prod in products]
    schema = T.StructType([
        T.StructField("product", T.StringType(), nullable=False),
        T.StructField("world_price_fe", T.DoubleType(), nullable=False),
    ])
    df_fe = spark.createDataFrame(rows, schema=schema)
    
    return df_fe


# ------------------------------------------------------------
# 2.3 Constrained convex weight aggregation
#      (common campus weights, cost-preserving)
# ------------------------------------------------------------

def compute_convex_weight_world_prices(df):
    """
    Compute blended prices using constrained convex campus weights:
        - common, nonnegative weights w_j (sum_j w_j = 1),
        - cost-preserving: sum_j w_j A_j = C,
          where A_j = sum_i p_ij * Q_i and Q_i = sum_j q_ij.
        - objective: minimize ||w - w_tilde||^2, where w_tilde is baseline weights.
    Returns Spark DataFrame: product, world_price_convex.
    """
    # Get products and campuses
    products = [row["product"] for row in df.select("product").distinct().collect()]
    campuses = [row["campus"] for row in df.select("campus").distinct().collect()]
    
    # Compute total quantity per product and overall quantity
    Q_df = (df
        .groupBy("product")
        .agg(F.sum("quantity").alias("Q_i"))
    )
    Q_pd = Q_df.toPandas().set_index("product")["Q_i"].to_dict()
    total_Q = sum(Q_pd.values())
    
    # Compute realized total cost
    C = df.select(F.sum(F.col("price") * F.col("quantity")).alias("C")).collect()[0]["C"]
    
    # Baseline campus weights: global quantity share across all products
    campus_q_df = (df
        .groupBy("campus")
        .agg(F.sum("quantity").alias("campus_quantity"))
    )
    campus_q_pd = campus_q_df.toPandas().set_index("campus")["campus_quantity"].to_dict()
    w_tilde = np.array([campus_q_pd[c] / total_Q for c in campuses])
    
    # Compute A_j = sum_i p_ij * Q_i
    # First join df with Q_i
    Q_map_df = spark.createDataFrame(
        [(prod, float(Q_pd[prod])) for prod in products],
        schema=T.StructType([
            T.StructField("product", T.StringType(), nullable=False),
            T.StructField("Q_i", T.DoubleType(), nullable=False),
        ])
    )
    
    df_with_Q = df.join(Q_map_df, on="product", how="inner")
    
    A_df = (df_with_Q
        .groupBy("campus")
        .agg(F.sum(F.col("price") * F.col("Q_i")).alias("A_j"))
    )
    A_pd = A_df.toPandas().set_index("campus")["A_j"].to_dict()
    A_vec = np.array([A_pd[c] for c in campuses])
    
    # Solve convex optimization:
    #   min_w ||w - w_tilde||^2
    #   s.t. w >= 0, sum w = 1, sum_j w_j * A_j = C
    
    J = len(campuses)
    w = cp.Variable(J)
    
    constraints = [
        w >= 0,
        cp.sum(w) == 1,
        A_vec @ w == C
    ]
    
    objective = cp.Minimize(cp.sum_squares(w - w_tilde))
    
    prob = cp.Problem(objective, constraints)
    prob.solve()
    
    w_star = np.array(w.value).flatten()
    
    # Compute blended prices for each product: bar_p_i = sum_j w_j * p_ij
    pdf = df.select("product", "campus", "price").toPandas()
    # Pivot to product x campus matrix of prices
    price_matrix = pdf.pivot_table(index="product", columns="campus", values="price")
    price_matrix = price_matrix.loc[products, campuses]  # ensure consistent order
    
    world_price_convex = (price_matrix.values @ w_star)
    
    rows = [(prod, float(wp)) for prod, wp in zip(products, world_price_convex)]
    schema = T.StructType([
        T.StructField("product", T.StringType(), nullable=False),
        T.StructField("world_price_convex", T.DoubleType(), nullable=False),
    ])
    df_convex = spark.createDataFrame(rows, schema=schema)
    
    return df_convex


# COMMAND ----------

# DBTITLE 1,Inconsistency Metrics

# ------------------------------------------------------------
# 2.4 OVR and CDR metrics
# ------------------------------------------------------------

def compute_ovr_and_cdr(df, df_world_price, col_name):
    """
    Compute the Order Violation Rate (OVR) and Cost Distortion Ratio (CDR)
    for a given blended pricing operator.
    
    Parameters
    ----------
    df : Spark DataFrame
        Columns: product, campus, price, quantity.
    df_world_price : Spark DataFrame
        Columns: product, <col_name> (blended world price).
    col_name : str
        Name of blended price column in df_world_price.
    
    Returns
    -------
    (ovr, cdr) : tuple of floats
    """
    # Collect basic data to pandas (dimension is I * J, small in simulations)
    pdf = df.select("product", "campus", "price", "quantity").toPandas()
    products = sorted(pdf["product"].unique())
    campuses = sorted(pdf["campus"].unique())
    I = len(products)
    
    # Price matrix p_ij
    price_matrix = pdf.pivot_table(index="product", columns="campus", values="price")
    price_matrix = price_matrix.loc[products, campuses].values  # shape: (I, J)
    
    # Quantities and total cost
    Q_series = pdf.groupby("product")["quantity"].sum()
    Q_vec = Q_series.loc[products].values  # shape: (I,)
    C = (pdf["price"] * pdf["quantity"]).sum()
    
    # Blended prices
    wp_df = df_world_price.toPandas().set_index("product")
    wp_vec = wp_df[col_name].loc[products].values  # shape: (I,)
    
    # ----- CDR -----
    C_blended = float(np.dot(wp_vec, Q_vec))
    cdr = abs(C_blended - C) / C
    
    # ----- OVR -----
    # D_ik = 1 if strict componentwise dominance holds for (i,k)
    # V_ik = 1 if D_ik=1 and blended prices reverse the local ordering
    n_dom = 0
    n_viol = 0
    
    for a in range(I):
        for b in range(a+1, I):
            p_a = price_matrix[a, :]
            p_b = price_matrix[b, :]
            # Check dominance: a <= b or b <= a componentwise, with at least one strict
            a_leq_b = np.all(p_a <= p_b)
            b_leq_a = np.all(p_b <= p_a)
            a_lt_b = np.any(p_a < p_b)
            b_lt_a = np.any(p_b < p_a)
            
            dominant = False
            cheaper_idx = None  # 0 -> a, 1 -> b
            
            if a_leq_b and a_lt_b:
                dominant = True
                cheaper_idx = 0
            elif b_leq_a and b_lt_a:
                dominant = True
                cheaper_idx = 1
            
            if not dominant:
                continue
            
            n_dom += 1
            # Check if blended prices reverse the dominance
            if cheaper_idx == 0:
                # a locally cheaper; violation if wp_a > wp_b
                if wp_vec[a] > wp_vec[b]:
                    n_viol += 1
            else:
                # b locally cheaper; violation if wp_b > wp_a
                if wp_vec[b] > wp_vec[a]:
                    n_viol += 1
    
    if n_dom == 0:
        ovr = 0.0
    else:
        ovr = n_viol / n_dom
    
    return float(ovr), float(cdr)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Run the full pipeline for both scenarios

# COMMAND ----------

# DBTITLE 1,3.1 Scenario A (J=4, I=3)
# ============================================================
# 3. Run operators and metrics: Scenario A (J=4, I=3)
# ============================================================

print("========== Scenario A: J=4, I=3 ==========")

# ----- Naive -----
df_naive_small = compute_naive_world_prices(df_small)
ovr_naive_small, cdr_naive_small = compute_ovr_and_cdr(
    df_small, df_naive_small, col_name="world_price_naive"
)

print("Naive blended prices (Scenario A):")
df_naive_small.orderBy("world_price_naive").show()
print(f"OVR (naive, small): {ovr_naive_small:.4f}")
print(f"CDR (naive, small): {cdr_naive_small:.6f}\n")

# ----- FE-based -----
df_fe_small = compute_fe_world_prices(df_small)
ovr_fe_small, cdr_fe_small = compute_ovr_and_cdr(
    df_small, df_fe_small, col_name="world_price_fe"
)

print("FE-based blended prices (Scenario A):")
df_fe_small.orderBy("world_price_fe").show()
print(f"OVR (FE, small): {ovr_fe_small:.4f}")
print(f"CDR (FE, small): {cdr_fe_small:.6f}\n")

# ----- Convex weights -----
df_convex_small = compute_convex_weight_world_prices(df_small)
ovr_convex_small, cdr_convex_small = compute_ovr_and_cdr(
    df_small, df_convex_small, col_name="world_price_convex"
)

print("Convex-weight blended prices (Scenario A):")
df_convex_small.orderBy("world_price_convex").show()
print(f"OVR (Convex, small): {ovr_convex_small:.4f}")
print(f"CDR (Convex, small): {cdr_convex_small:.6f}\n")

# COMMAND ----------

# DBTITLE 1,3.2 Scenario B (J=8, I=5)
# ============================================================
# 4. Run operators and metrics: Scenario B (J=8, I=5)
# ============================================================

print("========== Scenario B: J=8, I=5 ==========")

# ----- Naive -----
df_naive_large = compute_naive_world_prices(df_large)
ovr_naive_large, cdr_naive_large = compute_ovr_and_cdr(
    df_large, df_naive_large, col_name="world_price_naive"
)

print("Naive blended prices (Scenario B):")
df_naive_large.orderBy("world_price_naive").show()
print(f"OVR (naive, large): {ovr_naive_large:.4f}")
print(f"CDR (naive, large): {cdr_naive_large:.6f}\n")

# ----- FE-based -----
df_fe_large = compute_fe_world_prices(df_large)
ovr_fe_large, cdr_fe_large = compute_ovr_and_cdr(
    df_large, df_fe_large, col_name="world_price_fe"
)

print("FE-based blended prices (Scenario B):")
df_fe_large.orderBy("world_price_fe").show()
print(f"OVR (FE, large): {ovr_fe_large:.4f}")
print(f"CDR (FE, large): {cdr_fe_large:.6f}\n")

# ----- Convex weights -----
df_convex_large = compute_convex_weight_world_prices(df_large)
ovr_convex_large, cdr_convex_large = compute_ovr_and_cdr(
    df_large, df_convex_large, col_name="world_price_convex"
)

print("Convex-weight blended prices (Scenario B):")
df_convex_large.orderBy("world_price_convex").show()
print(f"OVR (Convex, large): {ovr_convex_large:.4f}")
print(f"CDR (Convex, large): {cdr_convex_large:.6f}\n")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Visualization

# COMMAND ----------

# DBTITLE 1,Scenario A
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================================
# Scenario A: Visualization with product colors + method hatches
# ============================================================

# 1. Collect data to pandas
pdf_small = df_small.toPandas()

pdf_naive_small  = df_naive_small.toPandas().set_index("product")
pdf_fe_small     = df_fe_small.toPandas().set_index("product")
pdf_convex_small = df_convex_small.toPandas().set_index("product")

# Products: A, B, C – keep natural alphabetical order
products_small = sorted(pdf_small["product"].unique())

# Campuses: E1, E2, E3, E4 – sort by numeric suffix
campuses_small = sorted(
    pdf_small["campus"].unique(),
    key=lambda x: int(x.replace("E", ""))
)

# Pivot price matrix: rows = product, columns = campus
price_matrix_small = pdf_small.pivot_table(
    index="product",
    columns="campus",
    values="price"
)
price_matrix_small = price_matrix_small.loc[products_small, campuses_small]

# Build world-price DataFrame
wp_small = pd.DataFrame(index=products_small)
wp_small["Naive"]  = pdf_naive_small.loc[products_small, "world_price_naive"].values
wp_small["FE"]     = pdf_fe_small.loc[products_small, "world_price_fe"].values
wp_small["Convex"] = pdf_convex_small.loc[products_small, "world_price_convex"].values

# ------------------------------------------------------------
# 2. Define product colors and method hatches
# ------------------------------------------------------------

product_colors = {
    "A": "tab:blue",
    "B": "tab:orange",
    "C": "tab:green",
}

method_hatches = {
    "Naive":  "",      # solid
    "FE":     "---",   # horizontal
    "Convex": "xx",    # cross
}
methods = ["Naive", "FE", "Convex"]

# ------------------------------------------------------------
# 3. Plot double panel
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# ---------- Panel (a): local prices by campus ----------
ax_left = axes[0]

for prod in products_small:
    ax_left.plot(
        campuses_small,
        price_matrix_small.loc[prod, campuses_small].values,
        marker="o",
        color=product_colors.get(prod, "gray"),
        label=prod
    )

ax_left.set_title("Local prices by campus (Scenario A)")
ax_left.set_xlabel("Campus")
ax_left.set_ylabel("Local unit price")
ax_left.legend(title="Product", loc="best", fontsize="small", title_fontsize="small")

# ---------- Panel (b): world prices by method ----------
ax_right = axes[1]

x = np.arange(len(products_small))
bar_width = 0.25

for i, prod in enumerate(products_small):
    for j, method in enumerate(methods):
        offset = (j - 1) * bar_width  # -0.25, 0, +0.25
        if method == "Naive":
            y = wp_small.loc[prod, "Naive"]
        elif method == "FE":
            y = wp_small.loc[prod, "FE"]
        else:
            y = wp_small.loc[prod, "Convex"]

        ax_right.bar(
            x[i] + offset,
            y,
            width=bar_width,
            color=product_colors.get(prod, "gray"),
            edgecolor="black",
            hatch=method_hatches[method]
        )

ax_right.set_xticks(x)
ax_right.set_xticklabels(products_small)
ax_right.set_xlabel("Product")
ax_right.set_ylabel("Blended (world) price")
ax_right.set_title("World prices by aggregation method (Scenario A)")

# Method legend (hatch only)
method_patches = [
    Patch(
        facecolor="lightgray",
        edgecolor="black",
        hatch=method_hatches[m],
        label=m
    )
    for m in methods
]

ax_right.legend(
    handles=method_patches,
    title="Method",
    loc="upper center",
    bbox_to_anchor=(0.3, 1.00),
    ncol=3,
    fontsize="small",
    title_fontsize="small",
    framealpha=0.8
)

plt.tight_layout()
plt.show()


# COMMAND ----------

# DBTITLE 1,Scenario B
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================================
# Scenario B: Visualization with product colors + method hatches
# ============================================================

# 1. Collect data to pandas
pdf_large = df_large.toPandas()

pdf_naive_large  = df_naive_large.toPandas().set_index("product")
pdf_fe_large     = df_fe_large.toPandas().set_index("product")
pdf_convex_large = df_convex_large.toPandas().set_index("product")

# Products: P1..P5 – sort by numeric suffix
products_large = sorted(
    pdf_large["product"].unique(),
    key=lambda x: int(x.replace("P", ""))
)

# Campuses: C1..C8 – sort by numeric suffix
campuses_large = sorted(
    pdf_large["campus"].unique(),
    key=lambda x: int(x.replace("C", ""))
)

# Pivot price matrix: rows = product, columns = campus
price_matrix_large = pdf_large.pivot_table(
    index="product",
    columns="campus",
    values="price"
)
price_matrix_large = price_matrix_large.loc[products_large, campuses_large]

# Build world-price DataFrame
wp_large = pd.DataFrame(index=products_large)
wp_large["Naive"]  = pdf_naive_large.loc[products_large, "world_price_naive"].values
wp_large["FE"]     = pdf_fe_large.loc[products_large, "world_price_fe"].values
wp_large["Convex"] = pdf_convex_large.loc[products_large, "world_price_convex"].values

# ------------------------------------------------------------
# 2. Define product colors and method hatches
# ------------------------------------------------------------

product_colors_large = {
    "P1": "tab:blue",
    "P2": "tab:orange",
    "P3": "tab:green",
    "P4": "tab:red",
    "P5": "tab:purple",
}

method_hatches = {
    "Naive":  "",      # solid
    "FE":     "---",   # horizontal
    "Convex": "xx",    # cross
}
methods = ["Naive", "FE", "Convex"]

# ------------------------------------------------------------
# 3. Plot double panel
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# ---------- Panel (a): local prices by campus ----------
ax_left = axes[0]

for prod in products_large:
    ax_left.plot(
        campuses_large,
        price_matrix_large.loc[prod, campuses_large].values,
        marker="o",
        color=product_colors_large.get(prod, "gray"),
        label=prod
    )

ax_left.set_title("Local prices by campus (Scenario B)")
ax_left.set_xlabel("Campus")
ax_left.set_ylabel("Local unit price")
ax_left.legend(title="Product", loc="best", fontsize="small", title_fontsize="small")

# ---------- Panel (b): world prices by method ----------
ax_right = axes[1]

x = np.arange(len(products_large))
bar_width = 0.25

for i, prod in enumerate(products_large):
    for j, method in enumerate(methods):
        offset = (j - 1) * bar_width  # -0.25, 0, +0.25

        if method == "Naive":
            y = wp_large.loc[prod, "Naive"]
        elif method == "FE":
            y = wp_large.loc[prod, "FE"]
        else:
            y = wp_large.loc[prod, "Convex"]

        ax_right.bar(
            x[i] + offset,
            y,
            width=bar_width,
            color=product_colors_large.get(prod, "gray"),
            edgecolor="black",
            hatch=method_hatches[method]
        )

ax_right.set_xticks(x)
ax_right.set_xticklabels(products_large)
ax_right.set_xlabel("Product")
ax_right.set_ylabel("Blended (world) price")
ax_right.set_title("World prices by aggregation method (Scenario B)")

# Method legend
method_patches = [
    Patch(
        facecolor="lightgray",
        edgecolor="black",
        hatch=method_hatches[m],
        label=m
    )
    for m in methods
]

ax_right.legend(
    handles=method_patches,
    title="Method",
    loc="upper center",
    bbox_to_anchor=(0.3, 1.00),
    ncol=3,
    fontsize="small",
    title_fontsize="small",
    framealpha=0.8
)

plt.tight_layout()
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC # 2. Section 5.3 AI DCs Simulation with Opex Illustration

# COMMAND ----------

# DBTITLE 1,1. Set up context
# ============================================================
# AI Data Center OPEX Illustration: synthetic but calibrated data
# M = 10 data center locations, P = 6 AI compute SKUs
# ============================================================

import numpy as np
from pyspark.sql import types as T

# ------------------------------------------------------------
# 1. Define data center electricity price and PUE
# ------------------------------------------------------------
# We anonymize 10 data center regions as DC1 ... DC10.
# Electricity prices (USD per kWh) are chosen to roughly span
# the 2024–2025 US retail/commercial range (~0.09–0.18),
# with some variation reflecting "cheaper" and "more expensive" regions.
# PUE values are chosen in the 1.2–1.6 range, consistent with
# typical enterprise / colocation / hyperscale facilities.

dcs = [f"DC{i}" for i in range(1, 11)]

elec_price_by_dc = {
    "DC1": 0.18,  # expensive region
    "DC2": 0.16,
    "DC3": 0.15,
    "DC4": 0.14,
    "DC5": 0.13,
    "DC6": 0.12,
    "DC7": 0.11,
    "DC8": 0.10,
    "DC9": 0.09,  # cheaper region
    "DC10":0.11,
}

pue_by_dc = {
    "DC1": 1.60,
    "DC2": 1.50,
    "DC3": 1.45,
    "DC4": 1.40,
    "DC5": 1.35,
    "DC6": 1.30,
    "DC7": 1.25,
    "DC8": 1.30,
    "DC9": 1.20,
    "DC10":1.25,
}

# ------------------------------------------------------------
# 2. Define AI compute SKUs and SKU-specific cost multipliers
# ------------------------------------------------------------
# We define six standardized AI compute SKUs:
#   SKU1, SKU2: training-heavy configurations
#   SKU3, SKU4: mixed training/inference
#   SKU5, SKU6: inference-optimized SKUs
#
# sku_factor adjusts the unit OPEX relative level across SKUs,
# keeping all costs in a realistic range.

skus = [f"SKU{i}" for i in range(1, 7)]

sku_factor = {
    "SKU1": 1.15,  # training-heavy, slightly more expensive
    "SKU2": 1.10,
    "SKU3": 1.05,  # mixed
    "SKU4": 1.00,
    "SKU5": 0.95,  # inference-leaning
    "SKU6": 0.90,
}

# ------------------------------------------------------------
# 3*. Compute unit OPEX cost per (SKU, DC) with interaction
# ------------------------------------------------------------
# New design:
#   base_dc_cost[dc] = elec * PUE * 3kWh * markup  (same as before)
#   sku_base_factor[sku] = basic level difference across SKUs
#   sensitivity[sku] * dc_tier[dc] = small SKU×DC interaction
#
# This interaction makes relative differences between SKUs vary
# across DCs (while keeping the local ordering SKU1>...>SKU6),
# so Simpson-type reversals become possible when combined with
# heterogeneous deployment mixes.

IT_kwh_per_unit_hour = 3.0
non_energy_markup = 1.8

# DC base OPEX level
base_dc_cost = {}
for dc in dcs:
    elec = elec_price_by_dc[dc]
    pue  = pue_by_dc[dc]
    eff_price = elec * pue
    base_dc_cost[dc] = eff_price * IT_kwh_per_unit_hour * non_energy_markup

# DC “tier”：expensive DC with higher rank, for interaction
# ranking by electricity price
dc_tier = {
    "DC1":  1.0,
    "DC2":  0.8,
    "DC3":  0.6,
    "DC4":  0.4,
    "DC5":  0.2,
    "DC6":  0.0,
    "DC7": -0.2,
    "DC8": -0.4,
    "DC9": -0.6,
    "DC10":-0.3,
}

# SKU base factors
sku_base_factor = {
    "SKU1": 1.15,
    "SKU2": 1.10,
    "SKU3": 1.05,
    "SKU4": 1.00,
    "SKU5": 0.95,
    "SKU6": 0.90,
}

# SKU is more sensitive to expensive DC，training-heavy，less sensitive to inference 
sensitivity = {
    "SKU1":  0.04,   # training-heavy, gets relatively more expensive in high-tier DCs
    "SKU2":  0.03,
    "SKU3":  0.00,   # mixed
    "SKU4": -0.01,
    "SKU5": -0.02,   # inference-leaning, slightly favored in high-tier DCs
    "SKU6": -0.03,
}

unit_cost = {}  # (sku, dc) -> cost

for dc in dcs:
    base_cost = base_dc_cost[dc]
    tier = dc_tier[dc]
    for sku in skus:
        factor = sku_base_factor[sku] + sensitivity[sku] * tier
        # clip factor to avoid extreme cases
        factor = max(0.80, min(1.25, factor))
        cost = base_cost * factor
        unit_cost[(sku, dc)] = float(cost)

# Sanity check: Ensure within each DC, SKU1>...>SKU6
for dc in dcs:
    levels = [unit_cost[(sku, dc)] for sku in skus]
    if not all(levels[i] > levels[i+1] for i in range(len(levels)-1)):
        print("WARNING: local ordering violated in", dc, levels)
  

# ------------------------------------------------------------
# 4. Define annual compute-hour deployment patterns q_{pm}
# ------------------------------------------------------------
# For each SKU we define a 10-element pattern across DC1...DC10
# indicating relative deployment concentration. Training SKUs
# are more concentrated in a few high-cost AI hubs; inference
# SKUs are more spread out and skewed toward cheaper DCs.
#
# We then scale each pattern so that the total annual compute-hours
# for each SKU is ~500,000.

quantity_patterns = {
    #   DC1 DC2 DC3 DC4 DC5 DC6 DC7 DC8 DC9 DC10
    "SKU1": [ 1,  1,  1, 1, 1, 20, 25, 30, 35, 60],  # heavy in expensive hubs
    "SKU2": [ 1,  1, 0, 0, 1, 1, 10, 30, 45, 91],
    "SKU3": [0, 0, 0, 20, 20, 55, 20, 20, 15, 10],  # more balanced
    "SKU4": [0, 0, 0, 20, 20, 20, 75, 10, 10, 10],
    "SKU5": [68, 45, 40, 10, 5, 1,  1,  0,  0,  0],  # inference, skew to cheaper DCs
    "SKU6": [80, 70, 40, 10, 5, 5,  5,  5,  0,  0],
}

target_total_hours_per_sku = 500_000.0  # e.g. 500k compute-hours per year

rows_dc = []
for sku in skus:
    pattern = np.array(quantity_patterns[sku], dtype=float)
    total_pattern = pattern.sum()
    scale = target_total_hours_per_sku / total_pattern
    for dc, w in zip(dcs, pattern):
        compute_hours = float(w * scale)
        cost = unit_cost[(sku, dc)]
        rows_dc.append((sku, dc, cost, compute_hours))

schema_dc = T.StructType([
    T.StructField("sku",           T.StringType(),  nullable=False),
    T.StructField("dc",            T.StringType(),  nullable=False),
    T.StructField("unit_cost",     T.DoubleType(),  nullable=False),
    T.StructField("compute_hours", T.DoubleType(),  nullable=False),
])

df_dc_raw = spark.createDataFrame(rows_dc, schema_dc)

print("=== AI DC OPEX synthetic dataset (first 20 rows) ===")
df_dc_raw.show(20, truncate=False)

# ------------------------------------------------------------
# 5. (Optional) Map to the generic (product, campus, price, quantity)
#    schema used earlier in the paper's methods, so we can reuse
#    the same operators and metric code.
# ------------------------------------------------------------

from pyspark.sql.functions import col

df_dc = (df_dc_raw
    .withColumnRenamed("sku", "product")
    .withColumnRenamed("dc", "campus")
    .withColumnRenamed("unit_cost", "price")
    .withColumnRenamed("compute_hours", "quantity")
)

print("=== df_dc with generic schema for operators ===")
df_dc.show(20, truncate=False)


# COMMAND ----------

# DBTITLE 1,2. Three methods + OVR
# ============================================================
# 6.2 AI DC: run naive / FE / convex operators + OVR/CDR
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Compute blended world prices for AI DC data
# ------------------------------------------------------------

# Naive blended prices (SKU-specific deployment mix)
df_naive_dc = compute_naive_world_prices(df_dc)

# FE-based blended prices
df_fe_dc = compute_fe_world_prices(df_dc)

# Convex-weight blended prices
df_convex_dc = compute_convex_weight_world_prices(df_dc)

print("=== Naive world prices (AI DC) ===")
df_naive_dc.orderBy("world_price_naive").show()

print("=== FE-based world prices (AI DC) ===")
df_fe_dc.orderBy("world_price_fe").show()

print("=== Convex-weight world prices (AI DC) ===")
df_convex_dc.orderBy("world_price_convex").show()

# ------------------------------------------------------------
# 2. Compute OVR and CDR for each operator
# ------------------------------------------------------------

ovr_naive_dc, cdr_naive_dc = compute_ovr_and_cdr(
    df_dc, df_naive_dc, col_name="world_price_naive"
)
ovr_fe_dc, cdr_fe_dc = compute_ovr_and_cdr(
    df_dc, df_fe_dc, col_name="world_price_fe"
)
ovr_convex_dc, cdr_convex_dc = compute_ovr_and_cdr(
    df_dc, df_convex_dc, col_name="world_price_convex"
)

print("=== OVR / CDR summary (AI DC) ===")
print(f"Naive   -> OVR = {ovr_naive_dc:.4f}, CDR = {cdr_naive_dc:.6e}")
print(f"FE      -> OVR = {ovr_fe_dc:.4f}, CDR = {cdr_fe_dc:.6e}")
print(f"Convex  -> OVR = {ovr_convex_dc:.4f}, CDR = {cdr_convex_dc:.6e}")


# COMMAND ----------

# DBTITLE 1,3. Visualization
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================================
# Visualization: AI DC local vs blended world prices
# with consistent SKU colors and hatch patterns by method
# (FE uses horizontal hatch, legend moved & shrunk)
# ============================================================

# 1. Collect data to pandas
pdf_dc = df_dc.toPandas()

pdf_naive_dc  = df_naive_dc.toPandas().set_index("product")
pdf_fe_dc     = df_fe_dc.toPandas().set_index("product")
pdf_convex_dc = df_convex_dc.toPandas().set_index("product")

# Products (SKUs) – natural order: SKU1, SKU2, ..., SKU6
products_dc = sorted(pdf_dc["product"].unique(),
                     key=lambda x: int(x.replace("SKU", "")))

# Campuses (DCs) – natural numeric order: DC1, DC2, ..., DC10
campuses_dc = sorted(pdf_dc["campus"].unique(),
                     key=lambda x: int(x.replace("DC", "")))

# Pivot price matrix: rows = SKU (product), columns = DC (campus)
price_matrix_dc = pdf_dc.pivot_table(
    index="product",
    columns="campus",
    values="price"
)
price_matrix_dc = price_matrix_dc.loc[products_dc, campuses_dc]

# Build DataFrame of world prices by method
wp_dc = pd.DataFrame(index=products_dc)
wp_dc["Naive"]  = pdf_naive_dc.loc[products_dc, "world_price_naive"].values
wp_dc["FE"]     = pdf_fe_dc.loc[products_dc, "world_price_fe"].values
wp_dc["Convex"] = pdf_convex_dc.loc[products_dc, "world_price_convex"].values

# ------------------------------------------------------------
# 2. Define a consistent color map by SKU and hatch by method
# ------------------------------------------------------------

# Fixed color per SKU, shared by both panels
sku_colors = {
    "SKU1": "tab:blue",
    "SKU2": "tab:orange",
    "SKU3": "tab:green",
    "SKU4": "tab:red",
    "SKU5": "tab:purple",
    "SKU6": "tab:brown",
}

# Hatch styles to distinguish aggregation methods
# Naive: solid; FE: horizontal lines; Convex: cross hatch.
method_hatches = {
    "Naive":  "",      # solid fill
    "FE":     "---",   # horizontal hatch
    "Convex": "xx",    # cross-hatch
}

methods = ["Naive", "FE", "Convex"]

# ------------------------------------------------------------
# 3. Plot double panel
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# ---------- Panel (a): local unit OPEX by DC ----------
ax_left = axes[0]

for prod in products_dc:
    ax_left.plot(
        campuses_dc,
        price_matrix_dc.loc[prod, campuses_dc].values,
        marker="o",
        color=sku_colors.get(prod, "gray"),
        label=prod
    )

ax_left.set_title("Local OPEX per compute-hour by data center (AI DC)")
ax_left.set_xlabel("Data center (campus)")
ax_left.set_ylabel("Local unit OPEX (USD per compute-hour)")
ax_left.legend(title="SKU", loc="best", fontsize="small", title_fontsize="small")

# ---------- Panel (b): blended world prices by method ----------
ax_right = axes[1]

x = np.arange(len(products_dc))
bar_width = 0.25

# For each SKU, draw three bars (Naive, FE, Convex) with same color
# but different hatch patterns.
for i, prod in enumerate(products_dc):
    for j, method in enumerate(methods):
        # Horizontal offset so three bars sit side-by-side
        offset = (j - 1) * bar_width  # -0.25, 0, +0.25

        if method == "Naive":
            y = wp_dc.loc[prod, "Naive"]
        elif method == "FE":
            y = wp_dc.loc[prod, "FE"]
        else:  # "Convex"
            y = wp_dc.loc[prod, "Convex"]

        ax_right.bar(
            x[i] + offset,
            y,
            width=bar_width,
            color=sku_colors.get(prod, "gray"),
            edgecolor="black",
            hatch=method_hatches[method]
        )

ax_right.set_xticks(x)
ax_right.set_xticklabels(products_dc)
ax_right.set_xlabel("AI compute SKU (product)")
ax_right.set_ylabel("Blended (world) OPEX per compute-hour")
ax_right.set_title("World prices by aggregation method (AI DC)")

# ------------------------------------------------------------
# 4. Legend for methods: smaller, placed above the right panel
# ------------------------------------------------------------

method_patches = [
    Patch(
        facecolor="lightgray",
        edgecolor="black",
        hatch=method_hatches[m],
        label=m
    )
    for m in methods
]

# Place legend at upper center, slightly above the plotting area,
# with smaller font size to avoid covering bars.
legend_methods = ax_right.legend(
    handles=method_patches,
    title="Aggregation method",
    loc="upper center",
    bbox_to_anchor=(0.4, 1.00),  # (x, y) in axes fraction
    ncol=3,                       # three methods in one row
    fontsize="small",
    title_fontsize="small",
    framealpha=0.8
)

plt.tight_layout()
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC # 3. Secion 6

# COMMAND ----------

# DBTITLE 1,Stress Testing 1 Extreme Cases
# ============================================
# Stress Test (Dimension 1): Mix Extremity
# 4 campuses (J=4), 2 SKUs (I=2)
# PySpark end-to-end: data gen -> operators -> visualization
# ============================================

from pyspark.sql import functions as F
from pyspark.sql import types as T

# --------------------------------------------
# 0) Configuration
# --------------------------------------------

# Campus indexing: use 1..4 (consistent with paper notation)
campuses = [1, 2, 3, 4]

# Two SKUs: A and B
skus = ["A", "B"]

# Base prices (campuswise dominance): A is cheaper than B in every campus
# This is the dominance condition that naive blending may still reverse due to mix heterogeneity.
price_rows = [
    ("A", 1,  90.0), ("A", 2, 180.0), ("A", 3, 270.0), ("A", 4, 360.0),
    ("B", 1, 100.0), ("B", 2, 200.0), ("B", 3, 300.0), ("B", 4, 400.0),
]

# Fixed product totals Q_i (kept constant across eta; only deployment location changes)
Q_map = {"A": 1000.0, "B": 1000.0}

# Sweep parameter eta in [0,1]
N_ETA = 201  # number of grid points; adjust if needed
# eta = k/(N_ETA-1)

# Baseline campus weights w0 (uniform)
w0 = [0.25, 0.25, 0.25, 0.25]

# --------------------------------------------
# 1) Create base price DataFrame
# --------------------------------------------

price_schema = T.StructType([
    T.StructField("sku", T.StringType(), False),
    T.StructField("campus", T.IntegerType(), False),
    T.StructField("p", T.DoubleType(), False),
])

prices_df = spark.createDataFrame(price_rows, schema=price_schema)

# Add product totals Q_i
Q_udf = F.create_map([F.lit(x) for kv in Q_map.items() for x in kv])
prices_df = prices_df.withColumn("Q", Q_udf[F.col("sku")].cast("double"))

# --------------------------------------------
# 2) Create eta grid
# --------------------------------------------

eta_df = (spark.range(0, N_ETA)
          .withColumn("eta", (F.col("id") / F.lit(N_ETA - 1)).cast("double"))
          .select("eta"))

# Cross join: (eta, sku, campus)
base_df = eta_df.crossJoin(prices_df)

# --------------------------------------------
# 3) Define Mix Extremity weights w_{i,j}(eta)
# --------------------------------------------
# Stress design: only campus 1 and 4 carry weight, campuses 2 and 3 are 0.
#
# w_A(eta) = [1-eta, 0, 0, eta]
# w_B(eta) = [eta, 0, 0, 1-eta]
#
# This is an extreme "swap" pattern that maximizes Simpson reversal risk for naive SKU-specific mixing.

base_df = (base_df
    .withColumn(
        "w_ij",
        F.when((F.col("sku") == F.lit("A")) & (F.col("campus") == 1), 1.0 - F.col("eta"))
         .when((F.col("sku") == F.lit("A")) & (F.col("campus") == 4), F.col("eta"))
         .when((F.col("sku") == F.lit("B")) & (F.col("campus") == 1), F.col("eta"))
         .when((F.col("sku") == F.lit("B")) & (F.col("campus") == 4), 1.0 - F.col("eta"))
         .otherwise(F.lit(0.0))
    )
    # Compute deployed quantity q_ij = Q_i * w_ij
    .withColumn("q", F.col("Q") * F.col("w_ij"))
)

# --------------------------------------------
# 4) Operator 0: Naive SKU-specific blend
#    p̃_i^N(eta) = sum_j p_ij q_ij / sum_j q_ij
# --------------------------------------------

naive_df = (base_df
    .groupBy("eta", "sku")
    .agg(
        (F.sum(F.col("p") * F.col("q")) / F.sum("q")).alias("p_world_naive"),
        F.sum("q").alias("Q_check")  # should equal Q_i
    )
)

# --------------------------------------------
# 5) Operator 1: Two-way FE world prices (balanced, levels) + cost normalization
#
# Balanced two-way FE in levels implies:
#   alpha_hat_i = row_mean(p_i.) - grand_mean(p..)
#   p0_i = alpha_hat_i
# Then choose scalar kappa(eta) so that:
#   sum_i (p0_i + kappa) Q_i = C(eta) = sum_{i,j} p_ij q_ij
#
# Note: Here p does NOT depend on eta, but kappa does (because q depends on eta).
# --------------------------------------------

# Compute row means and grand mean (constant w.r.t eta)
row_mean_df = prices_df.groupBy("sku").agg(F.avg("p").alias("row_mean"))
grand_mean = prices_df.agg(F.avg("p").alias("grand_mean")).collect()[0]["grand_mean"]

p0_df = (row_mean_df
         .withColumn("p0", F.col("row_mean") - F.lit(grand_mean))
         .select("sku", "p0"))

# Compute realized total cost C(eta)
C_df = (base_df
        .groupBy("eta")
        .agg(F.sum(F.col("p") * F.col("q")).alias("C_eta")))

# Compute sum_i p0_i Q_i and sum_i Q_i (constants)
p0Q_sum = (p0_df.join(prices_df.select("sku", "Q").dropDuplicates(["sku"]), on="sku")
           .withColumn("p0Q", F.col("p0") * F.col("Q"))
           .agg(F.sum("p0Q").alias("sum_p0Q"), F.sum("Q").alias("sum_Q"))
           .collect()[0])
sum_p0Q = p0Q_sum["sum_p0Q"]
sum_Q = p0Q_sum["sum_Q"]

# kappa(eta) = (C(eta) - sum_i p0_i Q_i) / sum_i Q_i
kappa_df = (C_df
            .withColumn("kappa", (F.col("C_eta") - F.lit(sum_p0Q)) / F.lit(sum_Q))
            .select("eta", "kappa"))

fe_df = (p0_df.crossJoin(kappa_df)
         .withColumn("p_world_fe", F.col("p0") + F.col("kappa"))
         .select("eta", "sku", "p_world_fe"))

# --------------------------------------------
# 6) Operator 2: Constrained convex common-weight aggregation
#
# Solve for common w(eta) close to w0 such that:
#   1' w = 1
#   s' w = C(eta), where s_j = sum_i Q_i p_ij
#   w >= 0
#
# Then p̃_i^CW(eta) = sum_j w_j(eta) p_ij
#
# Implementation: closed-form projection + active-set (J=4 is tiny).
# We'll compute w(eta) by a Python UDF returning an array of length 4.
# --------------------------------------------

# Compute exposure s_j = sum_i Q_i p_ij (constant w.r.t eta)
s_df = (prices_df
        .groupBy("campus")
        .agg(F.sum(F.col("Q") * F.col("p")).alias("s_j"))
        .orderBy("campus"))

s_list = [r["s_j"] for r in s_df.collect()]  # campus 1..4
# Broadcast constants for UDF
s_b = spark.sparkContext.broadcast(s_list)
w0_b = spark.sparkContext.broadcast(w0)

def _solve_common_weights_active_set(C, s, w0, tol=1e-12, max_iter=50):
    """
    Solve: min 0.5||w-w0||^2 s.t. 1'w=1, s'w=C, w>=0
    Active-set projection in R^J with only two linear constraints.
    """
    import numpy as np

    s = np.array(s, dtype=float)
    w0 = np.array(w0, dtype=float)
    J = len(w0)

    Fset = np.ones(J, dtype=bool)

    w = np.zeros(J, dtype=float)
    for _ in range(max_iter):
        idx = np.where(Fset)[0]
        if len(idx) == 0:
            # Infeasible (should not happen in this constructed example)
            return [float("nan")] * J

        A1 = np.ones(len(idx))
        A2 = s[idx]

        # Solve 2x2 system: (A A^T) lambda = (A w0 - b)
        AA = np.array([[A1 @ A1, A1 @ A2],
                       [A2 @ A1, A2 @ A2]], dtype=float)
        rhs = np.array([A1 @ w0[idx] - 1.0,
                        A2 @ w0[idx] - C], dtype=float)

        lam = np.linalg.solve(AA, rhs)
        wF = w0[idx] - (lam[0] * A1 + lam[1] * A2)

        w[:] = 0.0
        w[idx] = wF

        neg = (w < -tol) & Fset
        if not neg.any():
            # Clamp small negatives to zero for numerical stability
            w[w < 0] = 0.0
            # Normalize for safety (should already satisfy constraints)
            sdot = float(w @ s)
            if abs(sdot - C) > 1e-6:
                # If numerical issues arise, return as-is; paper can note conditioning handling.
                pass
            return w.tolist()

        # Move negative indices to the fixed (zero) set
        Fset[neg] = False

    return [float("nan")] * J

@F.udf(returnType=T.ArrayType(T.DoubleType()))
def common_weights_udf(C_eta):
    # Use broadcasted s and w0
    return _solve_common_weights_active_set(float(C_eta), s_b.value, w0_b.value)

weights_df = (C_df
              .withColumn("w_common", common_weights_udf(F.col("C_eta")))
              .select("eta", "w_common"))

# Join weights back and compute world prices
# Note: element_at() is 1-indexed for arrays in Spark SQL.
cw_df = (prices_df.crossJoin(eta_df)
    .join(weights_df, on="eta", how="inner")
    .withColumn("w_campus",
                F.expr("element_at(w_common, campus)"))  # campus is 1..4
    .withColumn("p_weighted", F.col("p") * F.col("w_campus"))
    .groupBy("eta", "sku")
    .agg(F.sum("p_weighted").alias("p_world_cw"))
)

# --------------------------------------------
# 7) Combine results and compute Delta(eta) = p̃_A - p̃_B
# --------------------------------------------

# Pivot helper
def pivot_delta(df, value_col, method_name):
    return (df
        .select("eta", "sku", F.col(value_col).alias(method_name))
        .groupBy("eta")
        .pivot("sku", ["A", "B"])
        .agg(F.first(method_name))
        .withColumn(f"Delta_{method_name}", F.col("A") - F.col("B"))
        .select("eta", f"Delta_{method_name}")
    )

delta_naive = pivot_delta(naive_df, "p_world_naive", "naive")
delta_fe    = pivot_delta(fe_df,    "p_world_fe",    "fe")
delta_cw    = pivot_delta(cw_df,    "p_world_cw",    "cw")

delta_all = (delta_naive
    .join(delta_fe, on="eta", how="inner")
    .join(delta_cw, on="eta", how="inner")
    .orderBy("eta")
)

# Optionally inspect a few rows in Spark
display(delta_all.limit(10))

# --------------------------------------------
# 8) Visualization (collect to pandas and plot) - improved readability
# --------------------------------------------

result_pdf = delta_all.toPandas()

import matplotlib.pyplot as plt
import numpy as np

plt.figure(figsize=(10, 5))

# Plot naive line normally
line_naive, = plt.plot(
    result_pdf["eta"], result_pdf["Delta_naive"],
    label="Naive (SKU-specific mix)"
)

# Plot FE with a distinct linestyle + marker
line_fe, = plt.plot(
    result_pdf["eta"], result_pdf["Delta_fe"],
    linestyle="--", marker="o", markevery=20, markersize=3,
    label="Two-way FE + cost normalization"
)

# Plot convex common-weight with a distinct linestyle + marker
line_cw, = plt.plot(
    result_pdf["eta"], result_pdf["Delta_cw"],
    linestyle="-.", marker="s", markevery=20, markersize=3,
    label="Convex common-weight"
)

# Dashed horizontal reference at y=0
plt.axhline(0.0, linestyle="--", linewidth=1.0)

plt.xlabel("Mix extremity parameter η")
plt.ylabel("Δ(η) = p̃_A(η) - p̃_B(η)")
plt.title("Stress Test (Mix Extremity): Dominance Reversal Path")

# Add end-of-line labels to disambiguate overlapping curves
# (This is especially helpful when FE and CW nearly overlap.)
def _end_label(x, y, text, pad_x=-0.05, pad_y=0.0):
    # Place a small text label near the rightmost end of a curve
    plt.text(float(x.iloc[-1]) + pad_x, float(y.iloc[-1]) + pad_y, text,
             fontsize=9, va="center")

_end_label(result_pdf["eta"], result_pdf["Delta_naive"], "Naive", pad_y=0.0)
_end_label(result_pdf["eta"], result_pdf["Delta_fe"],    "FE",    pad_y=10)
_end_label(result_pdf["eta"], result_pdf["Delta_cw"],    "CW",    pad_y=-20)

# Keep legend as well (but end labels will do most of the work)
plt.legend(loc="best")

plt.tight_layout()
plt.show()

# --------------------------------------------
# 9) Identify reversal region for naive (Δ > 0)
# --------------------------------------------

reversal_pdf = result_pdf[result_pdf["Delta_naive"] > 0.0]
if len(reversal_pdf) == 0:
    print("No dominance reversal for naive within the scanned η grid.")
else:
    eta_min = reversal_pdf["eta"].min()
    eta_max = reversal_pdf["eta"].max()
    print(f"Naive dominance reversal occurs for η in approximately [{eta_min:.3f}, {eta_max:.3f}]")


# --------------------------------------------
# 10) Optional: visualize mix weights at a selected η
# --------------------------------------------

eta_show = 0.90  # choose a representative extreme value
mix_pdf = (base_df
    .filter(F.abs(F.col("eta") - F.lit(eta_show)) < 1e-12)
    .select("sku", "campus", "w_ij")
    .orderBy("sku", "campus")
    .toPandas()
)

# Simple heatmap-like display using pivot table
mix_pivot = mix_pdf.pivot(index="sku", columns="campus", values="w_ij")
print(f"Mix weights w_ij at η={eta_show}:")
print(mix_pivot)


# COMMAND ----------

# DBTITLE 1,Stress Testing 2 Interaction Robustness
# ============================================
# Stress Test (Dimension 2): Interaction Strength
# Simplified, robust version: Naive vs Two-way FE only
# 4 campuses (J=4), 2 SKUs (I=2)
# PySpark end-to-end: data gen -> operators -> visualization
# Comments are in English
# ============================================

from pyspark.sql import functions as F
from pyspark.sql import types as T

import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------
# 0) Configuration
# --------------------------------------------

campuses = [1, 2, 3, 4]
skus = ["A", "B"]

# Sweep gamma (interaction strength)
N_GAMMA = 81
GAMMA_MAX = 2.0

# Fixed product totals (constant across gamma)
Q_map = {"A": 1000.0, "B": 1000.0}
sumQ = float(sum(Q_map.values()))

# Fixed moderate mix mismatch (keep constant across gamma)
# w_A = [1-eta, 0, 0, eta], w_B = [eta, 0, 0, 1-eta]
eta_fixed = 0.80

# Deterministic additive + interaction structure (reproducible)
# log p_ij = alpha_i + beta_j + gamma*(u_i*v_j)
alpha_map = {"A": 0.00, "B": 0.12}                   # product intercepts (log scale)
beta_map  = {1: 0.00, 2: 0.25, 3: 0.50, 4: 0.75}     # campus intercepts (log scale)
u_map     = {"A": -1.0, "B": +1.0}                   # SKU interaction direction
v_map     = {1: -1.00, 2: -0.30, 3: +0.30, 4: +1.00} # campus interaction direction

PRICE_SCALE = 120.0  # converts exp(logp) into a reasonable level scale

# --------------------------------------------
# 1) Create gamma grid
# --------------------------------------------

gamma_df = (spark.range(0, N_GAMMA)
    .withColumn("gamma", (F.col("id") * F.lit(GAMMA_MAX) / F.lit(N_GAMMA - 1)).cast("double"))
    .select("gamma")
)

# --------------------------------------------
# 2) Build (sku, campus) grid and attach parameters
# --------------------------------------------

grid_rows = [(sku, c) for sku in skus for c in campuses]
grid_schema = T.StructType([
    T.StructField("sku", T.StringType(), False),
    T.StructField("campus", T.IntegerType(), False),
])

grid_df = spark.createDataFrame(grid_rows, grid_schema)

alpha_udf = F.create_map([F.lit(x) for kv in alpha_map.items() for x in kv])
u_udf     = F.create_map([F.lit(x) for kv in u_map.items() for x in kv])
beta_udf  = F.create_map([F.lit(x) for kv in beta_map.items() for x in kv])
v_udf     = F.create_map([F.lit(x) for kv in v_map.items() for x in kv])
Q_udf     = F.create_map([F.lit(x) for kv in Q_map.items() for x in kv])

base_params_df = (grid_df
    .withColumn("alpha", alpha_udf[F.col("sku")].cast("double"))
    .withColumn("u",     u_udf[F.col("sku")].cast("double"))
    .withColumn("beta",  beta_udf[F.col("campus")].cast("double"))
    .withColumn("v",     v_udf[F.col("campus")].cast("double"))
    .withColumn("Q",     Q_udf[F.col("sku")].cast("double"))
)

# --------------------------------------------
# 3) Generate price matrix with SKU×Campus interaction
# --------------------------------------------

prices_df = (gamma_df.crossJoin(base_params_df)
    .withColumn("logp", F.col("alpha") + F.col("beta") + F.col("gamma") * (F.col("u") * F.col("v")))
    .withColumn("p",    F.exp(F.col("logp")) * F.lit(PRICE_SCALE))
    .select("gamma", "sku", "campus", "p", "Q")
)

# --------------------------------------------
# 4) Generate quantities q_ij using fixed eta (product-specific mixes)
# --------------------------------------------

qty_df = (prices_df
    .withColumn(
        "w_ij",
        F.when((F.col("sku") == F.lit("A")) & (F.col("campus") == 1), F.lit(1.0 - eta_fixed))
         .when((F.col("sku") == F.lit("A")) & (F.col("campus") == 4), F.lit(eta_fixed))
         .when((F.col("sku") == F.lit("B")) & (F.col("campus") == 1), F.lit(eta_fixed))
         .when((F.col("sku") == F.lit("B")) & (F.col("campus") == 4), F.lit(1.0 - eta_fixed))
         .otherwise(F.lit(0.0))
    )
    .withColumn("q", F.col("Q") * F.col("w_ij"))
)

# --------------------------------------------
# 5) Operator 0: Naive SKU-specific blend
#    p̃_i^N(gamma) = sum_j p_ij q_ij / sum_j q_ij
# --------------------------------------------

naive_df = (qty_df
    .groupBy("gamma", "sku")
    .agg(
        (F.sum(F.col("p") * F.col("q")) / F.sum("q")).alias("p_world_naive"),
        F.sum("q").alias("Q_check")
    )
)

# --------------------------------------------
# 6) Operator 1: Two-way FE in levels + cost-preserving normalization
#
# FE fitted value in levels:
#   p_hat_ij = row_mean_i + col_mean_j - grand_mean
# Residual:
#   r_ij = p_ij - p_hat_ij
#
# World price:
#   p0_i = row_mean_i - grand_mean
#   choose kappa(gamma) so sum_i (p0_i + kappa) Q_i = C(gamma)
# --------------------------------------------

# Row means, column means, grand mean per gamma
row_mean_df = prices_df.groupBy("gamma", "sku").agg(F.avg("p").alias("row_mean"))
col_mean_df = prices_df.groupBy("gamma", "campus").agg(F.avg("p").alias("col_mean"))
grand_mean_df = prices_df.groupBy("gamma").agg(F.avg("p").alias("grand_mean"))

# FE RMS residual diagnostic per gamma
fe_resid_df = (prices_df
    .join(row_mean_df, on=["gamma", "sku"], how="inner")
    .join(col_mean_df, on=["gamma", "campus"], how="inner")
    .join(grand_mean_df, on=["gamma"], how="inner")
    .withColumn("p_hat", F.col("row_mean") + F.col("col_mean") - F.col("grand_mean"))
    .withColumn("resid", F.col("p") - F.col("p_hat"))
    .groupBy("gamma")
    .agg(F.sqrt(F.avg(F.col("resid") * F.col("resid"))).alias("fe_rms_resid"))
)

# Realized cost C(gamma) from deployment q
C_df = (qty_df
    .groupBy("gamma")
    .agg(F.sum(F.col("p") * F.col("q")).alias("C_gamma"))
)

# p0_i(gamma) = row_mean_i - grand_mean
p0_df = (row_mean_df
    .join(grand_mean_df, on="gamma", how="inner")
    .withColumn("p0", F.col("row_mean") - F.col("grand_mean"))
    .select("gamma", "sku", "p0")
)

# sum_i p0_i Q_i (per gamma) to form kappa(gamma)
sum_p0Q_df = (p0_df
    .withColumn("Q", Q_udf[F.col("sku")].cast("double"))
    .withColumn("p0Q", F.col("p0") * F.col("Q"))
    .groupBy("gamma")
    .agg(F.sum("p0Q").alias("sum_p0Q_gamma"))
)

kappa_df = (C_df
    .join(sum_p0Q_df, on="gamma", how="inner")
    .withColumn("kappa", (F.col("C_gamma") - F.col("sum_p0Q_gamma")) / F.lit(sumQ))
    .select("gamma", "kappa")
)

fe_df = (p0_df
    .join(kappa_df, on="gamma", how="inner")
    .withColumn("p_world_fe", F.col("p0") + F.col("kappa"))
    .select("gamma", "sku", "p_world_fe")
)

# --------------------------------------------
# 7) Compute Delta(gamma) = p̃_A - p̃_B for each method
# --------------------------------------------

def pivot_delta(df, value_col, method_name):
    return (df
        .select("gamma", "sku", F.col(value_col).alias(method_name))
        .groupBy("gamma")
        .pivot("sku", ["A", "B"])
        .agg(F.first(method_name))
        .withColumn(f"Delta_{method_name}", F.col("A") - F.col("B"))
        .select("gamma", f"Delta_{method_name}")
    )

delta_naive = pivot_delta(naive_df, "p_world_naive", "naive")
delta_fe    = pivot_delta(fe_df,    "p_world_fe",    "fe")

delta_all = (delta_naive
    .join(delta_fe, on="gamma", how="inner")
    .join(fe_resid_df, on="gamma", how="inner")
    .orderBy("gamma")
)

display(delta_all.limit(10))

# --------------------------------------------
# 8) Visualization A: FE residual diagnostic (RMS residual vs gamma)
# --------------------------------------------

pdf = delta_all.toPandas()

plt.figure(figsize=(10, 4))
plt.plot(pdf["gamma"], pdf["fe_rms_resid"], marker="o", markevery=8, markersize=3)
plt.xlabel("Interaction strength γ")
plt.ylabel("Two-way FE RMS residual (levels)")
plt.title("Interaction Stress: Two-way FE misspecification diagnostic")
plt.tight_layout()
plt.show()

# --------------------------------------------
# 9) Visualization B: Delta(gamma) paths (Naive vs FE)
# --------------------------------------------

plt.figure(figsize=(10, 5))
plt.plot(pdf["gamma"], pdf["Delta_naive"], label="Naive (SKU-specific mix)")
plt.plot(pdf["gamma"], pdf["Delta_fe"], linestyle="--", marker="o", markevery=8, markersize=3,
         label="Two-way FE + cost normalization")
plt.axhline(0.0, linestyle="--", linewidth=1.0)
plt.xlabel("Interaction strength γ")
plt.ylabel("Δ(γ) = p̃_A(γ) - p̃_B(γ)")
plt.title("Interaction Stress: World-price ranking path under SKU×Campus interaction")
plt.legend(loc="best")
plt.tight_layout()
plt.show()

# --------------------------------------------
# 10) Optional: quantify reversal intervals (if any) for each method
# --------------------------------------------

def reversal_interval(df, col, xcol="gamma"):
    sub = df[df[col] > 0.0]
    if len(sub) == 0:
        return None
    return (float(sub[xcol].min()), float(sub[xcol].max()))

ri_naive = reversal_interval(pdf, "Delta_naive")
ri_fe    = reversal_interval(pdf, "Delta_fe")

print(f"Naive reversal interval (Delta>0): {ri_naive}")
print(f"FE reversal interval (Delta>0): {ri_fe}")

# --------------------------------------------
# 11) Optional: show divergence between Naive and FE deltas
# --------------------------------------------

plt.figure(figsize=(10, 4))
plt.plot(pdf["gamma"], pdf["Delta_naive"] - pdf["Delta_fe"], marker="o", markevery=8, markersize=3)
plt.axhline(0.0, linestyle="--", linewidth=1.0)
plt.xlabel("Interaction strength γ")
plt.ylabel("Δ_Naive(γ) - Δ_FE(γ)")
plt.title("Interaction Stress: Gap between Naive and FE ranking signals")
plt.tight_layout()
plt.show()



# COMMAND ----------

# DBTITLE 1,Stress Testing 3 Sparcity
# ============================================
# Stress Test (Dimension 3): Sparsity (Missing SKU×Campus prices)
# Full PySpark implementation + visualization
# 4 campuses (J=4), 2 SKUs (I=2)
# Methods: Naive / Two-way FE + cost normalization / Convex common-weight (robust active-set)
# Diagnostic (top-journal): FE imputation RMSE on missing cells (NOT in-sample residual)
# Comments are in English
# ============================================

from pyspark.sql import functions as F
from pyspark.sql import types as T

import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------
# 0) Base setup: 2 SKUs, 4 campuses
# --------------------------------------------

campuses = [1, 2, 3, 4]
skus = ["A", "B"]
I, J = 2, 4

# Fixed product totals Q_i
Q = np.array([1000.0, 1000.0], dtype=float)  # [Q_A, Q_B]
sumQ = float(Q.sum())

# Fixed mix mismatch (moderate, constant across replications)
# Only campus 1 and 4 are used to keep the design interpretable.
eta = 0.80
wA = np.array([1.0-eta, 0.0, 0.0, eta], dtype=float)
wB = np.array([eta, 0.0, 0.0, 1.0-eta], dtype=float)
W = np.vstack([wA, wB])                     # shape (2,4)
q = (Q[:, None] * W).astype(float)          # q_ij = Q_i * w_ij, shape (2,4)

# Base (true) price matrix P_true (levels)
# This baseline keeps A cheaper than B in every campus (campuswise dominance),
# and increases across campuses to create location heterogeneity.
P_true = np.array([
    [ 90.0, 180.0, 270.0, 360.0],  # SKU A
    [100.0, 200.0, 300.0, 400.0],  # SKU B
], dtype=float)

# True total cost (assumed observable from accounting)
C_true = float(np.sum(P_true * q))

# Baseline campus weights for convex operator (uniform)
w0 = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)

# --------------------------------------------
# 1) Helper: robust two-way additive fit with missing cells (levels)
#    p_ij ≈ mu + a_i + b_j with sum(b_j)=0 for identification
#    Uses alternating updates on observed entries only.
# --------------------------------------------

def fit_two_way_additive(P_obs, mask_obs, max_iter=200, tol=1e-10):
    """
    Fit two-way additive model in levels with missing cells:
      P_obs[i,j] observed when mask_obs[i,j]==True
      model: p_ij = mu + a_i + b_j
    Returns mu, a (I,), b (J,), P_hat (I,J)
    """
    I, J = P_obs.shape
    mu = np.nanmean(P_obs)
    if np.isnan(mu):
        mu = 0.0

    a = np.zeros(I, dtype=float)
    b = np.zeros(J, dtype=float)

    obs_pairs = np.argwhere(mask_obs)

    for _ in range(max_iter):
        mu_old, a_old, b_old = mu, a.copy(), b.copy()

        # Update mu: mean over observed of (p_ij - a_i - b_j)
        if len(obs_pairs) > 0:
            mu = float(np.mean([P_obs[i, j] - a[i] - b[j] for (i, j) in obs_pairs]))
        else:
            mu = 0.0

        # Update a_i
        for i in range(I):
            js = np.where(mask_obs[i, :])[0]
            if len(js) == 0:
                a[i] = 0.0
            else:
                a[i] = float(np.mean([P_obs[i, j] - mu - b[j] for j in js]))

        # Update b_j
        for j in range(J):
            is_ = np.where(mask_obs[:, j])[0]
            if len(is_) == 0:
                b[j] = 0.0
            else:
                b[j] = float(np.mean([P_obs[i, j] - mu - a[i] for i in is_]))

        # Identification: enforce sum(b)=0 by shifting into mu
        b_mean = float(np.mean(b))
        b -= b_mean
        mu += b_mean

        # Convergence check
        delta = max(abs(mu - mu_old), np.max(np.abs(a - a_old)), np.max(np.abs(b - b_old)))
        if delta < tol:
            break

    P_hat = mu + a[:, None] + b[None, :]
    return mu, a, b, P_hat

# --------------------------------------------
# 2) Helper: FE operator world prices from a completed matrix (levels)
#    p0_i = row_mean_i - grand_mean, then choose kappa so cost is preserved
# --------------------------------------------

def fe_world_prices_from_completed(P_completed, Q, C):
    row_mean = P_completed.mean(axis=1)
    grand_mean = P_completed.mean()
    p0 = row_mean - grand_mean
    kappa = (C - float(np.sum(p0 * Q))) / float(np.sum(Q))
    return (p0 + kappa)  # shape (I,)

# --------------------------------------------
# 3) Helper: robust convex common-weight solver (active-set + feasibility clip)
#    Solve: min 0.5||w-w0||^2 s.t. 1'w=1, s'w=C, w>=0
# --------------------------------------------

def solve_common_weights(C, s, w0, tol=1e-12, max_iter=50):
    """
    Robust active-set. Includes feasibility clip + solve fallback.
    Returns w (J,)
    """
    s = np.array(s, dtype=float)
    w0 = np.array(w0, dtype=float)
    J = len(w0)

    # Feasibility under simplex: s'w in [min(s), max(s)]
    smin, smax = float(np.min(s)), float(np.max(s))
    if C <= smin + 1e-12:
        w = np.zeros(J, dtype=float); w[int(np.argmin(s))] = 1.0
        return w
    if C >= smax - 1e-12:
        w = np.zeros(J, dtype=float); w[int(np.argmax(s))] = 1.0
        return w

    free = np.ones(J, dtype=bool)
    w = np.zeros(J, dtype=float)

    for _ in range(max_iter):
        idx = np.where(free)[0]
        if len(idx) < 2:
            # Not enough DOF to satisfy 2 equalities -> fallback to closest-by-s vertex
            j = int(np.argmin(np.abs(s - C)))
            w = np.zeros(J, dtype=float); w[j] = 1.0
            return w

        A1 = np.ones(len(idx))
        A2 = s[idx]

        AA = np.array([[A1 @ A1, A1 @ A2],
                       [A2 @ A1, A2 @ A2]], dtype=float)
        rhs = np.array([A1 @ w0[idx] - 1.0,
                        A2 @ w0[idx] - C], dtype=float)

        # Solve with fallback if singular/ill-conditioned
        try:
            lam = np.linalg.solve(AA, rhs)
        except np.linalg.LinAlgError:
            lam = np.linalg.lstsq(AA, rhs, rcond=None)[0]

        wF = w0[idx] - (lam[0] * A1 + lam[1] * A2)

        w[:] = 0.0
        w[idx] = wF

        neg = (w < -tol) & free
        if not neg.any():
            w[w < 0] = 0.0
            # Renormalize to sum to 1 for numeric stability
            if abs(w.sum() - 1.0) > 1e-8 and w.sum() > 0:
                w = w / w.sum()
            return w

        free[neg] = False

    # Last-resort fallback
    w = np.maximum(w, 0.0)
    if w.sum() > 0:
        w = w / w.sum()
    else:
        w = np.array([1.0/J] * J, dtype=float)
    return w

# --------------------------------------------
# 4) Oracle benchmark (full matrix)
# --------------------------------------------

s_true = (Q[:, None] * P_true).sum(axis=0)  # s_j = Σ_i Q_i p_ij
w_oracle = solve_common_weights(C_true, s_true, w0)
p_oracle = P_true @ w_oracle
Delta_oracle = float(p_oracle[0] - p_oracle[1])

# --------------------------------------------
# 5) Sparsity settings
# --------------------------------------------

np.random.seed(7)

rho_grid = np.linspace(0.0, 0.75, 16)  # missing probability
R = 500                                # Monte Carlo reps per rho

# Ensure minimal identifiability:
# - each SKU has at least 2 observed campuses
# - each campus has at least 1 observed SKU
def draw_mask(I, J, rho, max_tries=3000):
    for _ in range(max_tries):
        mask = (np.random.rand(I, J) > rho)
        if np.all(mask.sum(axis=1) >= 2) and np.all(mask.sum(axis=0) >= 1):
            return mask
    return np.ones((I, J), dtype=bool)

# --------------------------------------------
# 6) Run Monte Carlo
# --------------------------------------------

rows = []
for rho in rho_grid:
    rho = float(rho)

    rev_naive = rev_fe = rev_cw = 0
    mae_delta_naive = mae_delta_fe = mae_delta_cw = 0.0

    # Top-journal diagnostic: FE imputation RMSE on missing cells
    imp_rmse_sum = 0.0

    for _ in range(R):
        mask_obs = draw_mask(I, J, rho)

        # Build observed price matrix with NaNs for missing entries
        P_obs = P_true.copy()
        P_obs[~mask_obs] = np.nan

        # Fit two-way additive FE on observed entries
        mu, a, b, P_hat = fit_two_way_additive(P_obs, mask_obs)

        # Diagnostic: imputation RMSE on missing cells (out-of-sample)
        miss_pairs = np.argwhere(~mask_obs)
        if len(miss_pairs) == 0:
            imp_rmse = 0.0
        else:
            err = np.array([P_hat[i, j] - P_true[i, j] for (i, j) in miss_pairs], dtype=float)
            imp_rmse = float(np.sqrt(np.mean(err**2)))
        imp_rmse_sum += imp_rmse

        # Complete missing prices via FE imputation
        P_completed = P_true.copy()
        P_completed[~mask_obs] = P_hat[~mask_obs]

        # --- Naive world prices using observed cells only (renormalize within observed set) ---
        p_naive = np.zeros(I, dtype=float)
        for i in range(I):
            obs_js = np.where(mask_obs[i, :])[0]
            w_obs = W[i, obs_js]
            if w_obs.sum() <= 0:
                # Fallback: if no mass lands on observed campuses, use completed average
                p_naive[i] = float(np.mean(P_completed[i, :]))
            else:
                w_obs = w_obs / w_obs.sum()
                p_naive[i] = float(np.sum(P_true[i, obs_js] * w_obs))

        # --- FE world prices (cost-preserving) ---
        p_fe = fe_world_prices_from_completed(P_completed, Q, C_true)

        # --- Convex common-weight world prices (cost-preserving) ---
        s_hat = (Q[:, None] * P_completed).sum(axis=0)
        w_hat = solve_common_weights(C_true, s_hat, w0)
        p_cw = P_completed @ w_hat

        # Deltas
        d_naive = float(p_naive[0] - p_naive[1])
        d_fe    = float(p_fe[0] - p_fe[1])
        d_cw    = float(p_cw[0] - p_cw[1])

        # Ranking reversal indicator relative to oracle sign
        def flipped(d_hat, d_true):
            return (d_hat > 0 and d_true <= 0) or (d_hat <= 0 and d_true > 0)

        if flipped(d_naive, Delta_oracle): rev_naive += 1
        if flipped(d_fe,    Delta_oracle): rev_fe    += 1
        if flipped(d_cw,    Delta_oracle): rev_cw    += 1

        # Δ error
        mae_delta_naive += abs(d_naive - Delta_oracle)
        mae_delta_fe    += abs(d_fe    - Delta_oracle)
        mae_delta_cw    += abs(d_cw    - Delta_oracle)

    rows.append({
        "rho": rho,
        "R": int(R),
        "reversal_rate_naive": rev_naive / R,
        "reversal_rate_fe":    rev_fe    / R,
        "reversal_rate_cw":    rev_cw    / R,
        "mae_delta_naive": mae_delta_naive / R,
        "mae_delta_fe":    mae_delta_fe    / R,
        "mae_delta_cw":    mae_delta_cw    / R,
        "fe_imputation_rmse": imp_rmse_sum / R
    })

schema = T.StructType([
    T.StructField("rho", T.DoubleType(), False),
    T.StructField("R", T.IntegerType(), False),
    T.StructField("reversal_rate_naive", T.DoubleType(), False),
    T.StructField("reversal_rate_fe", T.DoubleType(), False),
    T.StructField("reversal_rate_cw", T.DoubleType(), False),
    T.StructField("mae_delta_naive", T.DoubleType(), False),
    T.StructField("mae_delta_fe", T.DoubleType(), False),
    T.StructField("mae_delta_cw", T.DoubleType(), False),
    T.StructField("fe_imputation_rmse", T.DoubleType(), False),
])

results_df = spark.createDataFrame(rows, schema=schema).orderBy("rho")
display(results_df)

pdf = results_df.toPandas()

# --------------------------------------------
# 7) Figure 1: Reversal rate vs sparsity
# --------------------------------------------

plt.figure(figsize=(10, 4))
plt.plot(pdf["rho"], pdf["reversal_rate_naive"], marker="o", label="Naive (SKU-specific mix)")
plt.plot(pdf["rho"], pdf["reversal_rate_fe"],    marker="o", linestyle="--",
         label="Two-way FE + cost normalization")
plt.plot(pdf["rho"], pdf["reversal_rate_cw"],    marker="o", linestyle="-.",
         label="Convex common-weight")
plt.xlabel("Sparsity level ρ (missing probability)")
plt.ylabel("Ranking reversal rate (vs oracle)")
plt.title("Sparsity Stress: Ranking instability under missing SKU×Campus prices")
plt.ylim(-0.02, 1.02)
plt.legend(loc="best")
plt.tight_layout()
plt.show()

# --------------------------------------------
# 8) Figure 2: Δ MAE vs sparsity
# --------------------------------------------

plt.figure(figsize=(10, 4))
plt.plot(pdf["rho"], pdf["mae_delta_naive"], marker="o", label="Naive (Δ MAE)")
plt.plot(pdf["rho"], pdf["mae_delta_fe"],    marker="o", linestyle="--", label="FE (Δ MAE)")
plt.plot(pdf["rho"], pdf["mae_delta_cw"],    marker="o", linestyle="-.", label="CW (Δ MAE)")
plt.xlabel("Sparsity level ρ (missing probability)")
plt.ylabel("MAE of Δ(ρ) relative to oracle")
plt.title("Sparsity Stress: Δ estimation error vs missingness")
plt.legend(loc="best")
plt.tight_layout()
plt.show()

# --------------------------------------------
# 9) Figure 3 (Top-journal diagnostic): FE imputation RMSE on missing cells
# --------------------------------------------

plt.figure(figsize=(10, 4))
plt.plot(pdf["rho"], pdf["fe_imputation_rmse"], marker="o")
plt.xlabel("Sparsity level ρ (missing probability)")
plt.ylabel("FE imputation RMSE (missing cells)")
plt.title("Sparsity Stress: Two-way FE imputation error under missingness")
plt.tight_layout()
plt.show()

# --------------------------------------------
# 10) Print oracle reference for write-up
# --------------------------------------------

print(f"Oracle common weights w*: {w_oracle}")
print(f"Oracle world prices (A,B): {p_oracle}")
print(f"Oracle Delta = p_A - p_B: {Delta_oracle}")


# COMMAND ----------

# DBTITLE 1,Stress Testing 4 Noise
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import spearmanr

# ============================================================
# 0. Global settings
# ============================================================
SEED = 42
B = 500
SIGMAS = np.round(np.linspace(0.00, 0.15, 16), 2)


# ============================================================
# 1. Synthetic data generator
# ============================================================
def generate_synthetic_data(n_products=6, n_campuses=10, seed=SEED):
    rng = np.random.default_rng(seed)

    campus_base = np.array([1.34, 1.26, 1.18, 1.11, 1.03,
                            0.96, 0.89, 0.82, 0.76, 0.80])

    product_base = np.array([1.28, 1.20, 1.12, 1.04, 0.96, 0.88]) * 100.0
    P_clean = np.outer(product_base, campus_base)

    Q = np.zeros((n_products, n_campuses))
    centers = np.linspace(n_campuses - 2.0, 1.0, n_products)
    width = 1.0

    for i, c in enumerate(centers):
        campus_idx = np.arange(n_campuses)
        weights = np.exp(-0.5 * ((campus_idx - c) / width) ** 2)
        weights += 0.02
        weights /= weights.sum()
        Q[i, :] = weights * 1000.0

    return P_clean, Q


# ============================================================
# 2. Operators
# ============================================================
def op_naive(P, Q):
    Q_i = np.sum(Q, axis=1)
    return np.sum(P * Q, axis=1) / Q_i


def op_fe_cost_preserving(P, Q):
    I, J = P.shape
    y = P.reshape(-1)
    w = Q.reshape(-1)

    n_obs = I * J
    X = np.zeros((n_obs, I + (J - 1)))

    prod_idx = np.repeat(np.arange(I), J)
    camp_idx = np.tile(np.arange(J), I)

    X[np.arange(n_obs), prod_idx] = 1.0
    mask = camp_idx < (J - 1)
    X[mask, I + camp_idx[mask]] = 1.0

    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw

    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    alpha_hat = beta[:I]

    Q_i = np.sum(Q, axis=1)
    total_cost = np.sum(P * Q)
    delta = (total_cost - np.dot(alpha_hat, Q_i)) / np.sum(Q_i)

    return alpha_hat + delta


def solve_convex_common_weights(P, Q):
    I, J = P.shape

    w0 = np.sum(Q, axis=0) / np.sum(Q)
    Q_i = np.sum(Q, axis=1)
    s = np.sum(P * Q_i[:, None], axis=0)
    C = np.sum(P * Q)

    def obj(w):
        return 0.5 * np.sum((w - w0) ** 2)

    cons = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "eq", "fun": lambda w: np.dot(w, s) - C},
    ]

    res = minimize(
        obj,
        x0=w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * J,
        constraints=cons,
        options={"ftol": 1e-12, "maxiter": 2000},
    )

    w_opt = np.clip(res.x, 0.0, None)
    return w_opt / w_opt.sum()


def op_convex_common_weight(P, Q, return_weights=False):
    w = solve_convex_common_weights(P, Q)
    wp = P @ w
    return (wp, w) if return_weights else wp


# ============================================================
# 3. Metrics
# ============================================================
def get_clean_dominance_pairs(clean_P):
    I = clean_P.shape[0]
    pairs = []

    for i in range(I):
        for k in range(i + 1, I):
            if np.all(clean_P[i] <= clean_P[k]) and np.any(clean_P[i] < clean_P[k]):
                pairs.append((i, k))
            elif np.all(clean_P[k] <= clean_P[i]) and np.any(clean_P[k] < clean_P[i]):
                pairs.append((k, i))
    return pairs


def compute_ovr(wp, pairs):
    return sum(wp[c] > wp[e] for c, e in pairs) / len(pairs)


def compute_oracle_mae(wp, wp_clean):
    return np.mean(np.abs(wp - wp_clean))


def compute_rank_corr(wp, wp_clean):
    rho, _ = spearmanr(wp, wp_clean)
    return 1.0 if np.isnan(rho) else rho


# ============================================================
# 4. Simulation (unchanged)
# ============================================================
def run_simulation(seed=SEED):
    rng = np.random.default_rng(seed)
    P_clean, Q = generate_synthetic_data(seed=seed)
    pairs = get_clean_dominance_pairs(P_clean)

    operators = ["Naive", "FE", "Convex"]
    oracle = {
        "Naive": op_naive(P_clean, Q),
        "FE": op_fe_cost_preserving(P_clean, Q),
        "Convex": op_convex_common_weight(P_clean, Q),
    }

    results = {op: {m: [] for m in ["ovr", "mae", "rho"]} for op in operators}

    for sigma in SIGMAS:
        batch = {op: {m: [] for m in ["ovr", "mae", "rho"]} for op in operators}

        for _ in range(B):
            xi = rng.normal(size=P_clean.shape[1])
            eps = rng.normal(size=P_clean.shape)

            P_noisy = P_clean * np.exp(0.5 * sigma * xi + sigma * eps)

            wps = {
                "Naive": op_naive(P_noisy, Q),
                "FE": op_fe_cost_preserving(P_noisy, Q),
                "Convex": op_convex_common_weight(P_noisy, Q),
            }

            for op in operators:
                batch[op]["ovr"].append(compute_ovr(wps[op], pairs))
                batch[op]["mae"].append(compute_oracle_mae(wps[op], oracle[op]))
                batch[op]["rho"].append(compute_rank_corr(wps[op], oracle[op]))

        for op in operators:
            for m in ["ovr", "mae", "rho"]:
                arr = np.asarray(batch[op][m])
                results[op][m].append({
                    "mean": arr.mean(),
                    "lb": np.percentile(arr, 2.5),
                    "ub": np.percentile(arr, 97.5),
                })

    return results


# ============================================================
# 5. Plotting (LEGEND FIXED HERE)
# ============================================================
def plot_results(results, filename_prefix="noise_stress_test_figX"):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
    })

    operators = ["Naive", "FE", "Convex"]
    colors = {"Naive": "#d62728", "FE": "#1f77b4", "Convex": "#2ca02c"}
    markers = {"Naive": "o", "FE": "s", "Convex": "^"}
    linestyles = {"Naive": "-", "FE": "--", "Convex": "-."}

    metrics = ["ovr", "mae", "rho"]
    titles = [
        "(a) Ranking instability (OVR)",
        "(b) Oracle benchmark error (MAE)",
        "(c) Rank stability (Spearman's $\\rho$)"
    ]
    ylabels = ["Violation Rate", "Mean Absolute Error", "Rank Correlation"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), dpi=300)

    handles = []
    labels = []

    for ax, metric, title, ylabel in zip(axes, metrics, titles, ylabels):
        for op in operators:
            means = [x["mean"] for x in results[op][metric]]
            lbs = [x["lb"] for x in results[op][metric]]
            ubs = [x["ub"] for x in results[op][metric]]

            ax.fill_between(SIGMAS, lbs, ubs, color=colors[op], alpha=0.10)

            line, = ax.plot(
                SIGMAS, means,
                color=colors[op],
                marker=markers[op],
                linestyle=linestyles[op],
                linewidth=2.2,
                markersize=4.5,
                label=op,
            )

            if ax is axes[0]:
                handles.append(line)
                labels.append(op)

        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel(r"Noise level ($\sigma$)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.45)

    # ✅ ONE shared legend, centered at the bottom
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.08)
    )

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(f"{filename_prefix}.png", bbox_inches="tight")
    plt.savefig(f"{filename_prefix}.pdf", bbox_inches="tight")
    plt.show()


# ============================================================
# 6. Main
# ============================================================
if __name__ == "__main__":
    results = run_simulation()
    plot_results(results, filename_prefix="noise_stress_test_figX_corrected")
