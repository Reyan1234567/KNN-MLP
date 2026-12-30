import numpy as np
import pandas as pd

IMPUTE_COLS=["RestingBP", "Cholesterol"]
NUM_COLS   =["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
CAT_COLS   =["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope", "FastingBS"]
TARGET     ="HeartDisease"
SEED       =42


def make_train_test_split(df, test_ratio=0.20, seed=SEED):
    df_0=df[df[TARGET]==0].sample(frac=1, random_state=seed)
    df_1=df[df[TARGET]==1].sample(frac=1, random_state=seed)

    n0_test=round(test_ratio * len(df_0))
    n1_test=round(test_ratio * len(df_1))

    test_df=(
        pd.concat([df_0.iloc[:n0_test], df_1.iloc[:n1_test]])
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    train_full_df=(
        pd.concat([df_0.iloc[n0_test:], df_1.iloc[n1_test:]])
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    return train_full_df, test_df


def make_cv_folds(train_full_df, n_folds=5, seed=SEED):
    tr_0=train_full_df[train_full_df[TARGET]==0].sample(frac=1, random_state=seed)
    tr_1=train_full_df[train_full_df[TARGET]==1].sample(frac=1, random_state=seed)

    n0, n1=len(tr_0), len(tr_1)
    c0=[round(i * n0 / n_folds) for i in range(n_folds + 1)]
    c1=[round(i * n1 / n_folds) for i in range(n_folds + 1)]

    chunks=[]
    for i in range(n_folds):
        fold=(
            pd.concat([tr_0.iloc[c0[i]:c0[i + 1]], tr_1.iloc[c1[i]:c1[i + 1]]])
            .sample(frac=1, random_state=seed)
            .reset_index(drop=True)
        )
        chunks.append(fold)
    return chunks


def fit_preprocessor(fold_train, impute=True, scaler="zscore"):
    X_df=fold_train.drop(columns=[TARGET])
    X_df[IMPUTE_COLS]=X_df[IMPUTE_COLS].replace(0, np.nan)
    medians=X_df[IMPUTE_COLS].median() if impute else pd.Series(0.0, index=IMPUTE_COLS)
    X_df[IMPUTE_COLS]=X_df[IMPUTE_COLS].fillna(medians)

    X_df=pd.get_dummies(X_df, columns=CAT_COLS, dtype=float)
    feature_cols=X_df.columns.tolist()

    if scaler=="zscore":
        offset=X_df[NUM_COLS].mean()
        scale=X_df[NUM_COLS].std(ddof=0).replace(0.0, 1.0)  # pyright: ignore[reportAttributeAccessIssue]
    elif scaler=="minmax":
        offset=X_df[NUM_COLS].min()
        scale=(X_df[NUM_COLS].max() - offset).replace(0.0, 1.0)
    elif scaler=="none":
        offset=pd.Series(0.0, index=NUM_COLS)
        scale=pd.Series(1.0, index=NUM_COLS)
    else:
        raise ValueError(f"Unknown scaler: {scaler}")

    return {
        "medians": medians,
        "feature_cols": feature_cols,
        "scaler": scaler,
        "offset": offset,
        "scale": scale,
    }


def transform_to_numpy(df_split, params):
    y=df_split[TARGET].to_numpy(dtype=np.float64)
    X_df=df_split.drop(columns=[TARGET])
    X_df[IMPUTE_COLS]=X_df[IMPUTE_COLS].replace(0, params["medians"])
    X_df=pd.get_dummies(X_df, columns=CAT_COLS, dtype=float)
    X_df=X_df.reindex(columns=params["feature_cols"], fill_value=0.0)
    if params["scaler"] != "none":
        X_df[NUM_COLS]=(X_df[NUM_COLS] - params["offset"]) / params["scale"]
    X=X_df.to_numpy(dtype=np.float64)
    return X, y


def confusion_counts(y_true, y_pred):
    y_true=np.asarray(y_true)
    y_pred=np.asarray(y_pred)
    assert y_true.shape==y_pred.shape, f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"

    yt=y_true.ravel()
    yp=y_pred.ravel()

    tp=int(np.sum((yt==1) & (yp==1)))
    tn=int(np.sum((yt==0) & (yp==0)))
    fp=int(np.sum((yt==0) & (yp==1)))
    fn=int(np.sum((yt==1) & (yp==0)))
    return tp, tn, fp, fn


def accuracy_score(y_true, y_pred):
    tp, tn, fp, fn=confusion_counts(y_true, y_pred)
    total=tp + tn + fp + fn
    return (tp + tn) / total if total > 0 else 0.0


def precision_score(y_true, y_pred):
    tp, _, fp, _=confusion_counts(y_true, y_pred)
    denom=tp + fp
    return tp / denom if denom > 0 else 0.0


def recall_score(y_true, y_pred):
    tp, _, _, fn=confusion_counts(y_true, y_pred)
    denom=tp + fn
    return tp / denom if denom > 0 else 0.0


def f1_score(y_true, y_pred):
    p=precision_score(y_true, y_pred)
    r=recall_score(y_true, y_pred)
    return (2 * p * r) / (p + r) if (p + r) > 0 else 0.0


def macro_f1_score(y_true, y_pred):
    tp, tn, fp, fn=confusion_counts(y_true, y_pred)
    denom_1=2 * tp + fp + fn
    f1_1=(2 * tp) / denom_1 if denom_1 > 0 else 0.0
    denom_0=2 * tn + fn + fp
    f1_0=(2 * tn) / denom_0 if denom_0 > 0 else 0.0
    return 0.5 * (f1_1 + f1_0)


def f2_score(y_true, y_pred):
    p=precision_score(y_true, y_pred)
    r=recall_score(y_true, y_pred)
    return (5 * p * r) / (4 * p + r) if (4 * p + r) > 0 else 0.0


def evaluate_all(y_true, y_pred):
    tp, tn, fp, fn=confusion_counts(y_true, y_pred)
    total=tp + tn + fp + fn

    p1=tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r1=tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_1=(2 * p1 * r1) / (p1 + r1) if (p1 + r1) > 0 else 0.0

    p0=tn / (tn + fn) if (tn + fn) > 0 else 0.0
    r0=tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_0=(2 * p0 * r0) / (p0 + r0) if (p0 + r0) > 0 else 0.0

    acc=(tp + tn) / total if total > 0 else 0.0
    f2=(5 * p1 * r1) / (4 * p1 + r1) if (4 * p1 + r1) > 0 else 0.0

    return {
        "accuracy": acc,
        "precision": p1,
        "recall": r1,
        "f1": f1_1,
        "macro_f1": 0.5 * (f1_1 + f1_0),
        "f2": f2,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
