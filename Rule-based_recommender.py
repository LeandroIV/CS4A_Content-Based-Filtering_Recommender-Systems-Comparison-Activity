import pandas as pd
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Configuration
file_path = "netflix_titles.csv"
N_RECS = 10

# Load the dataset
netflix_df = pd.read_csv(file_path)

# Data Preparation for Rule-Based Model

# Prepare data
rule_df = netflix_df.dropna(subset=['date_added', 'rating']).copy()

# Convert 'date_added' to datetime for sorting
rule_df['date_added'] = pd.to_datetime(rule_df['date_added'], errors='coerce', format='mixed')

def recommend_rule_1(df, N):
    # Filter for Movies with specified ratings
    filtered_df = df[
        (df['type'] == 'Movie') &
        (df['rating'].isin(['PG-13', 'TV-MA']))
    ]

    # Sort by date_added (most recent first) and get top N titles
    recommendations = filtered_df.sort_values(by='date_added', ascending=False)['title'].head(N).tolist()
    return recommendations

def recommend_rule_2(df, N):
    # Filter for TV Shows containing "International TV Shows"
    filtered_df = df[
        (df['type'] == 'TV Show') &
        (df['listed_in'].str.contains('International TV Shows', case=False, na=False))
    ]

    # Sort by 'date_added' descending (most recent first) as a default tie-breaker
    recommendations = filtered_df.sort_values(by='date_added', ascending=False)['title'].head(N).tolist()
    return recommendations

# --- Execution and Output ---
top_10_rule_1 = recommend_rule_1(rule_df, N_RECS)
top_10_rule_2 = recommend_rule_2(rule_df, N_RECS)

print("--- Rule-Based Recommender Results ---")
print("Rule 1 (Top 10 Movies):", top_10_rule_1)
print("Rule 2 (Top 10 TV Shows):", top_10_rule_2)