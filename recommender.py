import argparse
import os
import sys
from typing import List, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import difflib


def read_dataset(csv_path: str) -> pd.DataFrame:
    # Read CSV with robust defaults
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        # Fallback for BOM or other encodings
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception as e:
        print(f"Failed to read CSV at {csv_path}: {e}", file=sys.stderr)
        raise

    # Normalize expected columns
    # Typical Netflix columns include: title, listed_in, description
    # Some variations may have 'show_id', 'type', etc.
    required_any = [["title"], ["listed_in"], ["description"]]
    for group in required_any:
        for col in group:
            if col not in df.columns:
                # Try case-insensitive match
                matches = [c for c in df.columns if c.lower() == col]
                if matches:
                    df.rename(columns={matches[0]: col}, inplace=True)
        if group[0] not in df.columns:
            # If missing, create empty column
            df[group[0]] = ""

    # Ensure string type and fill NaNs
    for c in ["title", "listed_in", "description"]:
        if c in df.columns:
            df[c] = df[c].astype(str).fillna("")

    # Drop rows without title
    df = df[df["title"].str.strip() != ""].reset_index(drop=True)

    return df


def make_corpus(df: pd.DataFrame) -> List[str]:
    # Combine relevant fields into one text field per item
    fields = []
    if "description" in df.columns:
        fields.append("description")
    if "listed_in" in df.columns:
        fields.append("listed_in")
    # Optional richer signals
    for optional in ["cast", "director"]:
        if optional in df.columns:
            fields.append(optional)

    def combine_row(row):
        parts = []
        for f in fields:
            val = str(row.get(f, ""))
            if val and val.lower() != "nan":
                parts.append(val)
        return " \n ".join(parts)

    return [combine_row(row) for _, row in df.iterrows()]


def build_tfidf(corpus: List[str]) -> Tuple[TfidfVectorizer, np.ndarray]:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
    )
    tfidf = vectorizer.fit_transform(corpus)
    return vectorizer, tfidf


def get_seed_index(df: pd.DataFrame, seed_title: str) -> Tuple[int, str]:
    # Try exact (case-insensitive) match first
    titles = df["title"].astype(str)
    mask = titles.str.lower() == seed_title.lower()
    if mask.any():
        idx = int(np.where(mask)[0][0])
        return idx, titles.iloc[idx]

    # Fallback: case-insensitive startswith
    starts = titles[titles.str.lower().str.startswith(seed_title.lower())]
    if not starts.empty:
        return int(starts.index[0]), starts.iloc[0]

    # Fallback: fuzzy match with difflib
    close = difflib.get_close_matches(seed_title, titles.tolist(), n=1, cutoff=0.6)
    if close:
        chosen = close[0]
        idx = int(titles[titles == chosen].index[0])
        return idx, chosen

    raise ValueError(f"Seed title '{seed_title}' not found in dataset.")


def top_n_similar(tfidf_matrix: np.ndarray, idx: int, n: int = 10) -> List[Tuple[int, float]]:
    sims = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).ravel()
    # Exclude the seed itself
    sims[idx] = -1.0
    # Get top n indices
    if n <= 0:
        return []
    top_idx = np.argpartition(-sims, range(min(n, len(sims) - 1)))[:n]
    # Sort properly by score desc
    top_sorted = sorted(((i, float(sims[i])) for i in top_idx), key=lambda x: x[1], reverse=True)
    return top_sorted


def run(csv_path: str, seed: str, top_k: int) -> None:
    df = read_dataset(csv_path)
    if df.empty:
        print("Dataset is empty after loading.", file=sys.stderr)
        sys.exit(1)

    corpus = make_corpus(df)
    vectorizer, tfidf = build_tfidf(corpus)

    try:
        idx, resolved_title = get_seed_index(df, seed)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        # Offer some suggestions
        titles = df["title"].astype(str).tolist()
        suggestions = difflib.get_close_matches(seed, titles, n=5, cutoff=0.4)
        if suggestions:
            print("Did you mean:")
            for s in suggestions:
                print(f"  - {s}")
        sys.exit(2)

    results = top_n_similar(tfidf, idx, n=top_k)

    print(f"Seed Title: {resolved_title}")
    print(f"Top {top_k} similar titles (content-based):")
    for rank, (i, score) in enumerate(results, start=1):
        title = df.loc[i, "title"]
        listed_in = df.loc[i, "listed_in"] if "listed_in" in df.columns else ""
        desc = df.loc[i, "description"] if "description" in df.columns else ""
        print(f"{rank:2d}. {title}  |  score={score:.4f}")
        if listed_in:
            print(f"    genres: {listed_in}")
        if desc:
            # Print a short snippet of description
            snippet = (desc[:180] + "…") if len(desc) > 180 else desc
            print(f"    desc: {snippet}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Content-Based Filtering Recommender for Netflix Titles")
    parser.add_argument("--csv", dest="csv_path", default=os.path.join(os.path.dirname(__file__), "Gica, Leandro IV O. - netflix_titles.csv"), help="Path to the Netflix titles CSV")
    parser.add_argument("--seed", dest="seed", default=None, help="Seed title to search similar items for (if omitted, you will be prompted)")
    parser.add_argument("--top", dest="top", type=int, default=10, help="Number of similar items to return")
    args = parser.parse_args()

    # Non-interactive: run once when --seed is provided
    if args.seed:
        run(args.csv_path, args.seed, args.top)
        sys.exit(0)

    # Interactive loop: prompt for seed, run, and ask to continue
    while True:
        try:
            seed_title = input("Enter seed title (blank to exit): ").strip()
        except EOFError:
            print("Input not available. Exiting.", file=sys.stderr)
            sys.exit(2)

        if not seed_title:
            print("Goodbye.")
            break

        run(args.csv_path, seed_title, args.top)
        print()
        try:
            again = input("Search again? [y/N]: ").strip().lower()
        except EOFError:
            break
        if again not in {"y", "yes"}:
            break
