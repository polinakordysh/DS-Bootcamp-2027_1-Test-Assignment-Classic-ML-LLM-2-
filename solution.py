#!/usr/bin/env python3
"""Text-aware LightGBM LambdaRank ensemble for the ad-ranking task.

Pipeline:
1. Query/title text features (hashed word/char cosine + lexical flags).
2. Numeric features plus within-search ranks of text scores.
3. Categorical regularization; location_id is dropped (it overfits days).
4. Three-seed LambdaRank ensemble with label_gain=[0,1,7] (more weight on contacts).
5. Rank-average over seeds, optional blend with pctr.

Text features are cached in --cache-dir: the first extraction on the full
train file takes several minutes, later runs reuse the cache.
"""
import argparse
import gc
import os
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

NUM_COLS = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
CAT_COLS = ["category", "location_id"]
USECOLS = ["search_id", "item_id", "day"] + NUM_COLS + CAT_COLS + ["target"]
TESTCOLS = [c for c in USECOLS if c != "target"]

DEFAULT_SEEDS = "2026,2027,2028"
DEFAULT_ROUNDS = "104,89,129"
DEFAULT_ALPHA = 0.0
TEXT_RANK_COLS = ["char_cos", "word_cos"]
CAT_SMOOTH = 50
CAT_L2 = 20
MAX_CAT_THRESHOLD = 32
DROP_COLS = {"location_id"}


# ---------------------------------------------------------------- text features

def _normalize_text(series):
    return (
        series.fillna("").astype(str)
        .str.replace(r"\[скрыто\]", " ", regex=True)
        .str.lower()
        .str.strip()
    )


def _text_features(chunk, word_vec, char_vec):
    q_raw = chunk["query"].fillna("").astype(str)
    t_raw = chunk["title"].fillna("").astype(str)
    hidden_q = q_raw.str.contains(r"\[скрыто\]", regex=True).to_numpy(np.int8)
    hidden_t = t_raw.str.contains(r"\[скрыто\]", regex=True).to_numpy(np.int8)
    q = _normalize_text(q_raw)
    t = _normalize_text(t_raw)

    feats = {
        "q_len": np.log1p(q.str.len().to_numpy(np.float32)).astype(np.float32),
        "t_len": np.log1p(t.str.len().to_numpy(np.float32)).astype(np.float32),
        "q_ntok": q.str.count(r"\w+").to_numpy(np.float32),
        "t_ntok": t.str.count(r"\w+").to_numpy(np.float32),
        "q_has_digit": q.str.contains(r"\d", regex=True).to_numpy(np.int8),
        "t_has_digit": t.str.contains(r"\d", regex=True).to_numpy(np.int8),
        "hidden_q": hidden_q,
        "hidden_t": hidden_t,
        "missing_q": (q_raw == "").to_numpy(np.int8),
        "missing_t": (t_raw == "").to_numpy(np.int8),
    }
    q_list = q.tolist()
    t_list = t.tolist()
    feats["q_in_t"] = np.fromiter(
        (1 if (a and a in b) else 0 for a, b in zip(q_list, t_list)),
        dtype=np.int8, count=len(q_list),
    )
    feats["t_in_q"] = np.fromiter(
        (1 if (b and b in a) else 0 for a, b in zip(q_list, t_list)),
        dtype=np.int8, count=len(q_list),
    )

    qw = word_vec.transform(q_list)
    tw = word_vec.transform(t_list)
    feats["word_cos"] = np.asarray(qw.multiply(tw).sum(axis=1)).ravel().astype(np.float32)
    del qw, tw
    qc = char_vec.transform(q_list)
    tc = char_vec.transform(t_list)
    feats["char_cos"] = np.asarray(qc.multiply(tc).sum(axis=1)).ravel().astype(np.float32)
    return pd.DataFrame(feats)


def load_text_features(path, cache_path, force, chunk_size):
    if not force and os.path.exists(cache_path):
        z = np.load(cache_path)
        return pd.DataFrame({k: z[k] for k in z.files})
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    word_vec = HashingVectorizer(
        analyzer="word", ngram_range=(1, 1), n_features=2**18,
        norm="l2", alternate_sign=False, lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    char_vec = HashingVectorizer(
        analyzer="char_wb", ngram_range=(3, 4), n_features=2**19,
        norm="l2", alternate_sign=False, lowercase=True,
    )
    t0 = time.time()
    frames = []
    reader = pd.read_csv(
        path, usecols=["query", "title"], dtype=str,
        chunksize=chunk_size, keep_default_na=False,
    )
    for i, chunk in enumerate(reader):
        frames.append(_text_features(chunk, word_vec, char_vec))
        print(f"  text chunk {i}: {len(chunk)} rows, {time.time() - t0:.1f}s", flush=True)
    out = pd.concat(frames, ignore_index=True)
    np.savez_compressed(cache_path, **{c: out[c].to_numpy(np.float32) for c in out.columns})
    print(f"  text cache saved: {cache_path} {out.shape}", flush=True)
    return out


# -------------------------------------------------------------------- features

def read_frame(path, is_train):
    cols = USECOLS if is_train else TESTCOLS
    dtypes = {c: "float32" for c in NUM_COLS}
    dtypes.update({"category": "int32", "location_id": "int32", "day": "int8"})
    df = pd.read_csv(path, usecols=cols, dtype=dtypes)
    df["gid"], _ = pd.factorize(df.pop("search_id"), sort=False)
    df["gid"] = df["gid"].astype("int32")
    if is_train:
        df["target"] = df["target"].astype("int8")
    return df


def add_numeric_features(df):
    for col in ["pctr", "price", "item_age_days"]:
        by_group = df.groupby("gid", sort=False)[col]
        df[col + "_gmean"] = by_group.transform("mean").astype("float32")
        df[col + "_gstd"] = by_group.transform("std").fillna(0).astype("float32")
        df[col + "_grank"] = df.groupby("gid", sort=False)[col].rank(pct=True).astype("float32")
    p = df["pctr"].clip(1e-6, 1 - 1e-6)
    df["pctr_logit"] = np.log(p / (1 - p)).astype("float32")
    df["price_log1p"] = np.log1p(df["price"].clip(lower=0)).astype("float32")
    df["age_log1p"] = np.log1p(df["item_age_days"].clip(lower=0)).astype("float32")
    return df


def add_rank_features(df):
    for col in TEXT_RANK_COLS:
        df[col + "_grank"] = df.groupby("gid", sort=False)[col].rank(pct=True).astype("float32")
    return df


def group_sizes(df):
    return df.groupby("gid", sort=False).size().to_numpy(dtype=np.int32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default="train_csv.gz")
    ap.add_argument("--test", default="test_csv.gz")
    ap.add_argument("--sample", default="sample_submission.csv")
    ap.add_argument("--output", default="submission.csv")
    ap.add_argument("--cache-dir", default="text_cache")
    ap.add_argument("--force-text", action="store_true", help="recompute text features")
    ap.add_argument("--chunk-size", type=int, default=100000)
    ap.add_argument("--seeds", default=DEFAULT_SEEDS)
    ap.add_argument("--rounds", default=DEFAULT_ROUNDS)
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="pctr blend weight, 0 = model only")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pack", action="store_true", help="run pack_submission.py after saving")
    ap.add_argument("--pack-output", default="submission-top10.txt")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    rounds = [int(x) for x in args.rounds.split(",")]
    if len(seeds) != len(rounds):
        raise ValueError("--seeds and --rounds must have the same length")

    t0 = time.time()
    print("reading train text...", flush=True)
    train_text = load_text_features(
        args.train, os.path.join(args.cache_dir, "train_text.npz"),
        args.force_text, args.chunk_size,
    )
    print("reading train numeric...", flush=True)
    train = add_numeric_features(read_frame(args.train, True))
    if len(train) != len(train_text):
        raise ValueError(f"text rows {len(train_text)} != numeric rows {len(train)}")
    train = pd.concat([train.reset_index(drop=True), train_text.reset_index(drop=True)], axis=1)
    del train_text
    gc.collect()
    train = add_rank_features(train)
    for c in CAT_COLS:
        train[c] = train[c].astype("category")

    features = [c for c in train.columns if c not in ("gid", "target", "day", "item_id")]
    features = [c for c in features if c not in DROP_COLS]
    cat_features = [c for c in CAT_COLS if c in features]
    cat_categories = {c: train[c].cat.categories for c in CAT_COLS}
    print(f"train rows {len(train)}, features {len(features)}, dropped {sorted(DROP_COLS)}", flush=True)

    labels = np.where(train["target"].to_numpy() == 3, 2, train["target"].to_numpy())
    train_set = lgb.Dataset(
        train[features], label=labels, group=group_sizes(train),
        categorical_feature=cat_features, free_raw_data=True,
    )
    del train, labels
    gc.collect()

    models = []
    for seed, n_rounds in zip(seeds, rounds):
        params = {
            "objective": "lambdarank",
            "metric": "None",
            "label_gain": [0, 1, 7],
            "lambdarank_truncation_level": 10,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 2.0,
            "cat_smooth": CAT_SMOOTH,
            "cat_l2": CAT_L2,
            "max_cat_threshold": MAX_CAT_THRESHOLD,
            "verbosity": -1,
            "num_threads": args.threads,
            "seed": seed,
        }
        print(f"training seed {seed}, rounds {n_rounds}...", flush=True)
        models.append(lgb.train(params, train_set, num_boost_round=n_rounds))
    del train_set
    gc.collect()
    print(f"trained {len(models)} models in {time.time() - t0:.1f}s", flush=True)

    print("reading test text...", flush=True)
    test_text = load_text_features(
        args.test, os.path.join(args.cache_dir, "test_text.npz"),
        args.force_text, args.chunk_size,
    )
    print("reading test numeric...", flush=True)
    test = add_numeric_features(read_frame(args.test, False))
    if len(test) != len(test_text):
        raise ValueError(f"text rows {len(test_text)} != numeric rows {len(test)}")
    test = pd.concat([test.reset_index(drop=True), test_text.reset_index(drop=True)], axis=1)
    del test_text
    gc.collect()
    test = add_rank_features(test)
    for c in CAT_COLS:
        test[c] = pd.Categorical(test[c], categories=cat_categories[c])
    test = test.sort_values("gid", kind="mergesort")
    print(f"test rows {len(test)}", flush=True)

    rank_cols = []
    for i, model in enumerate(models):
        preds = model.predict(test[features], num_threads=args.threads)
        col = f"pred_{i}"
        rcol = f"rank_{i}"
        test[col] = preds
        test[rcol] = test.groupby("gid")[col].rank(pct=True)
        rank_cols.append(rcol)
    ensemble = test[rank_cols].mean(axis=1).to_numpy()

    if args.alpha > 0:
        pctr_rank = test.groupby("gid")["pctr"].rank(pct=True).to_numpy()
        score = (1 - args.alpha) * ensemble + args.alpha * pctr_rank
    else:
        score = ensemble

    out = pd.DataFrame({"row_id": test.index.to_numpy(), "score": score})
    out = out.sort_values("row_id")
    sample = pd.read_csv(args.sample)
    if len(sample) != len(out):
        raise ValueError("sample_submission and test row counts differ")
    sample["score"] = out["score"].to_numpy()
    sample.to_csv(args.output, index=False, float_format="%.9g")
    print(f"saved {args.output} with {len(sample)} rows in {time.time() - t0:.1f}s", flush=True)

    if args.pack:
        pack_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pack_submission.py")
        if not os.path.exists(pack_script):
            raise FileNotFoundError(pack_script)
        if os.path.exists(args.pack_output):
            os.remove(args.pack_output)
            print(f"removed old {args.pack_output}", flush=True)
        subprocess.run(
            [sys.executable, pack_script, args.output,
             "--candidates", args.test, "--output", args.pack_output],
            check=True,
        )


if __name__ == "__main__":
    main()
