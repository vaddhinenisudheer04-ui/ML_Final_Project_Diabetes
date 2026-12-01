"""Loading the raw data and the frozen train/test split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

TRAIN_FILE = C.DATA_PROCESSED / "train.csv"
TEST_FILE = C.DATA_PROCESSED / "test.csv"


def load_raw() -> pd.DataFrame:
    """Read the CDC BRFSS 2015 diabetes table and cast every column to int (all are coded)."""
    df = pd.read_csv(C.DATA_RAW)
    return df.astype(int)


def make_split(df: pd.DataFrame | None = None, overwrite: bool = False):
    """Create the stratified 80/20 split ONCE (milestone 1) and save it to disk.

    The test file is not read again until milestone 7.
    """
    if TRAIN_FILE.exists() and TEST_FILE.exists() and not overwrite:
        return pd.read_csv(TRAIN_FILE), pd.read_csv(TEST_FILE)
    df = load_raw() if df is None else df
    df = df.reset_index().rename(columns={"index": "row_id"})  # keep original row number
    train, test = train_test_split(df, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=C.SEED)
    train.to_csv(TRAIN_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)
    return train, test


def load_train():
    """X_train, y_train from the frozen split."""
    train = pd.read_csv(TRAIN_FILE)
    return train[C.RAW_FEATURES], train[C.TARGET]


def load_test():
    """X_test, y_test. Only to be called in milestone 7 (final, single evaluation)."""
    test = pd.read_csv(TEST_FILE)
    return test[C.RAW_FEATURES], test[C.TARGET]


def stratified_sample(X, y, n, seed=C.SEED):
    """Stratified sub-sample of the TRAINING data (keeps the 13.9 % positive rate)."""
    if n >= len(X):
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return Xs, ys
