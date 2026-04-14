"""
TrendPulse — Task 3: Analysis with Pandas & NumPy
--------------------------------------------------
Loads the cleaned CSV from Task 2, explores the data, computes statistics
using NumPy, engineers two new feature columns, and saves the result for
Task 4 visualisation.

Analysis pipeline
  1. Load & explore  — shape, head, basic averages
  2. NumPy stats     — mean, median, std, min/max, top category, top story
  3. New columns     — engagement ratio + is_popular flag
  4. Save            — write trends_analysed.csv
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. LOAD AND EXPLORE
# ---------------------------------------------------------------------------

CSV_PATH = "data/trends_clean.csv"

# Read the cleaned file produced by Task 2
df = pd.read_csv(CSV_PATH)

# --- Shape ---
# .shape returns (rows, columns) — quick sanity check on what we loaded
print(f"Loaded data: {df.shape}")
print()

# --- First 5 rows ---
# Lets us visually confirm column names and sample values look right
print("First 5 rows:")
print(df.head())
print()

# --- Basic averages via Pandas ---
# Round to nearest whole number so the printout stays readable
avg_score    = round(df["score"].mean())
avg_comments = round(df["num_comments"].mean())

print(f"Average score   : {avg_score:,}")
print(f"Average comments: {avg_comments:,}")
print()


# ---------------------------------------------------------------------------
# 2. BASIC ANALYSIS WITH NUMPY
# ---------------------------------------------------------------------------

print("--- NumPy Stats ---")

# Pull the score column into a plain NumPy array for fast vectorised maths
scores = df["score"].to_numpy()

# Central tendency and spread
mean_score   = np.mean(scores)
median_score = np.median(scores)
std_score    = np.std(scores)

# Extremes
max_score = np.max(scores)
min_score = np.min(scores)

print(f"Mean score   : {mean_score:,.0f}")
print(f"Median score : {median_score:,.0f}")
print(f"Std deviation: {std_score:,.0f}")
print(f"Max score    : {max_score:,}")
print(f"Min score    : {min_score:,}")
print()

# --- Category with the most stories ---
# value_counts() returns counts in descending order; idxmax() gives the label
top_category       = df["category"].value_counts().idxmax()
top_category_count = df["category"].value_counts().max()

print(f"Most stories in: {top_category} ({top_category_count} stories)")
print()

# --- Story with the most comments ---
# idxmax() returns the integer index of the row with the highest num_comments
most_commented_idx   = df["num_comments"].idxmax()
most_commented_title = df.loc[most_commented_idx, "title"]
most_commented_count = df.loc[most_commented_idx, "num_comments"]

print(f'Most commented story: "{most_commented_title}"  — {most_commented_count:,} comments')
print()


# ---------------------------------------------------------------------------
# 3. ADD NEW COLUMNS
# ---------------------------------------------------------------------------

# --- engagement ---
# Measures how much discussion a story generates relative to its upvotes.
# We add 1 to score to avoid division-by-zero for any edge-case score of 0.
# A higher value means the story sparked more conversation per upvote.
df["engagement"] = df["num_comments"] / (df["score"] + 1)

# Round to 4 decimal places so the CSV stays tidy
df["engagement"] = df["engagement"].round(4)

# --- is_popular ---
# Boolean flag: True if a story's score beats the overall average.
# Useful in Task 4 for colouring/filtering high-performing stories.
df["is_popular"] = df["score"] > df["score"].mean()


# ---------------------------------------------------------------------------
# 4. SAVE THE RESULT
# ---------------------------------------------------------------------------

OUTPUT_PATH = "data/trends_analysed.csv"

# index=False keeps the CSV clean — no extra Pandas row-number column
df.to_csv(OUTPUT_PATH, index=False)

print(f"Saved to {OUTPUT_PATH}")
