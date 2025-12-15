import os
import numpy as np
import json
import re

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, StandardScaler, OneHotEncoder

def load_data(file_path):
    # Load data from a .npz file
    data = np.load(file_path)
    return data['X'], data['Y']

def load_data_1D_reg(folder_path):
    """
    Loads all .npy and .json data for 1D regression tasks.
    
    - Matches y_<suffix>.npy with corresponding *_<suffix>.npy (not necessarily X_*)
    - Ensures suffix-based pairing (train, val, test, etc.)
    - Concatenates all matched sets and returns X, Y
    """

    # Collect all .npy files
    npy_files = [f for f in os.listdir(folder_path) if f.endswith(".npy")]

    # Separate y files and input files
    y_files = {re.match(r"y_(\w+)\.npy", f).group(1): f
               for f in npy_files if re.match(r"y_(\w+)\.npy", f)}

    input_files = {re.match(r"(.+?)_(\w+)\.npy", f).group(2): f
                   for f in npy_files
                   if not f.startswith("y_") and re.match(r"(.+?)_(\w+)\.npy", f)}

    X_list, Y_list = [], []

    # Iterate over suffixes that exist in both input and target sets
    for suffix in sorted(set(input_files.keys()) & set(y_files.keys())):
        X_path = os.path.join(folder_path, input_files[suffix])
        y_path = os.path.join(folder_path, y_files[suffix])

        # Load safely (handles object arrays)
        try:
            X_data = np.load(X_path)
        except ValueError:
            X_data = np.load(X_path, allow_pickle=True)
            print(f"⚠️ Loaded {input_files[suffix]} with allow_pickle=True")

        try:
            y_data = np.load(y_path)
        except ValueError:
            y_data = np.load(y_path, allow_pickle=True)
            print(f"⚠️ Loaded {y_files[suffix]} with allow_pickle=True")

        # Verify shapes
        if len(X_data) != len(y_data):
            print(f"⚠️ Skipping '{suffix}' due to shape mismatch: X={X_data.shape}, y={y_data.shape}")
            continue

        print(f"✅ Loaded pair: {input_files[suffix]} + {y_files[suffix]} (n={len(X_data)})")

        X_list.append(X_data)
        Y_list.append(y_data)

    if not X_list or not Y_list:
        raise ValueError("No valid matching X/y pairs found in the folder.")

    # Concatenate along the first axis
    X = np.concatenate(X_list, axis=0)
    Y = np.concatenate(Y_list, axis=0)

    return X, Y

def clean(X, Y):
    """
    Cleans input (X, Y) for regression tasks.

    Steps:
      1. Ensures X and Y are numeric (tabular).
      2. Removes non-numeric or malformed rows.
      3. Replaces NaN and inf values with column means.

    Returns:
      X_clean, Y_clean
    """

    # --- Ensure numpy arrays ---
    X = np.array(X)
    Y = np.array(Y)

    # --- Basic shape assertions ---
    assert X.ndim == 2, f"X must be 2D (tabular), got shape {X.shape}"
    assert Y.ndim in (1, 2), f"Y must be 1D or 2D, got shape {Y.shape}"

    # --- Ensure numeric dtype ---
    if not np.issubdtype(X.dtype, np.number):
        print("⚠️ Converting X to numeric (non-numeric entries become NaN).")
        X = X.astype(float, copy=False)

    if not np.issubdtype(Y.dtype, np.number):
        print("⚠️ Converting Y to numeric (non-numeric entries become NaN).")
        Y = Y.astype(float, copy=False)

    # --- Remove rows with non-finite entries (inf or NaN) in both X and Y ---
    is_finite_X = np.isfinite(X).all(axis=1)
    is_finite_Y = np.isfinite(Y).all(axis=1) if Y.ndim == 2 else np.isfinite(Y)
    valid_mask = is_finite_X & is_finite_Y

    if not np.all(valid_mask):
        print(f"⚠️ Removing {np.sum(~valid_mask)} non-tabular or invalid rows.")
        X = X[valid_mask]
        Y = Y[valid_mask]

    # --- Replace remaining NaNs with column means ---
    if np.isnan(X).any():
        col_means = np.nanmean(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_means, inds[1])

    if np.isnan(Y).any():
        if Y.ndim == 1:
            Y = np.where(np.isnan(Y), np.nanmean(Y), Y)
        else:
            col_means = np.nanmean(Y, axis=0)
            inds = np.where(np.isnan(Y))
            Y[inds] = np.take(col_means, inds[1])

    if len(Y.shape) == 1:
        Y = Y.reshape(-1, 1)

    return X, Y

def split_and_preprocess(X, Y, splits=[0.7, 0.1, 0.1, 0.1], normalize=True, random_state=None, strategy="quantile"):
    """
    Splits the data according to the specified proportions and applies quantile normalization.

    Args:
        X (numpy.ndarray): The features.
        Y (numpy.ndarray): The labels.
        splits (list): List of data split percentages.
        random_state (int): Random seed for reproducibility.
        strategy (str): Normalization strategy, either "quantile" or "StandardScaler".

    Returns:
        dict: A dictionary containing the transformed datasets.
    """
    if not np.isclose(sum(splits), 1.0, atol=1e-10):
        raise ValueError("Proportions need to sum to 1.0.")
    
    n_samples = X.shape[0]
    split_sizes = [int(n_samples * p ) for p in splits]
    split_sizes[-1] = n_samples - sum(split_sizes[:-1])  
    
    if random_state is not None:
        np.random.seed(random_state)

    # Shuffle the data
    indices = np.random.permutation(n_samples)
    X, Y = X[indices], Y[indices]

    # Split the datasets according to the defined sizes
    start = 0
    subsets = {}
    if len(splits) == 4:
        subset_names = ["X_train", "X_stop", "X_calibration", "X_test"]
    elif len(splits) == 3:
        subset_names = ["X_train", "X_calibration", "X_test"]
    elif len(splits) == 5:
        subset_names = ["X_train", "X_rectification", "X_stop", "X_calibration", "X_test"]
    
    for i, name in enumerate(subset_names):
        end = start + split_sizes[i]
        subsets[name] = X[start:end]
        subsets[name.replace("X_", "Y_")] = Y[start:end]
        start = end
    
    if not normalize:
        return subsets
    
    if strategy == "StandardScaler":
        # StandardScaler normalization
        print("StandardScaler")
        scaler = StandardScaler()
        subsets["X_train"] = scaler.fit_transform(subsets["X_train"])
        for name in subset_names[1:]:
            subsets[name] = scaler.transform(subsets[name])
        Y_scaler = StandardScaler()
        subsets["Y_train"] = Y_scaler.fit_transform(subsets["Y_train"])
        for name in [n.replace("X_", "Y_") for n in subset_names[1:]]:
            subsets[name] = Y_scaler.transform(subsets[name])
        return subsets
    
    # Quantile normalization for X
    x_transformer = QuantileTransformer(output_distribution='normal')
    subsets["X_train"] = x_transformer.fit_transform(subsets["X_train"])
    for name in subset_names[1:]:  # Ne pas refitter, appliquer la même transformation aux autres sets
        subsets[name] = x_transformer.transform(subsets[name])

    # Quantile normalization for Y
    y_transformer = QuantileTransformer(output_distribution='normal')
    subsets["Y_train"] = y_transformer.fit_transform(subsets["Y_train"])
    for name in [n.replace("X_", "Y_") for n in subset_names[1:]]:
        subsets[name] = y_transformer.transform(subsets[name])

    return subsets

def split_and_preprocess_classif(X, Y, splits=[0.7, 0.1, 0.1, 0.1], normalize=True, random_state=None, strategy="quantile"):
    """
    Splits the data according to the specified proportions and applies quantile normalization.

    Args:
        X (numpy.ndarray): The features.
        Y (numpy.ndarray): The labels.
        splits (list): List of data split percentages.
        random_state (int): Random seed for reproducibility.
        strategy (str): Normalization strategy, either "quantile" or "StandardScaler".

    Returns:
        dict: A dictionary containing the transformed datasets.
    """
    if not np.isclose(sum(splits), 1.0, atol=1e-10):
        raise ValueError("Proportions need to sum to 1.0.")
    
    n_samples = X.shape[0]
    split_sizes = [int(n_samples * p ) for p in splits]
    split_sizes[-1] = n_samples - sum(split_sizes[:-1])  
    
    if random_state is not None:
        np.random.seed(random_state)

    # Shuffle the data
    indices = np.random.permutation(n_samples)
    X, Y = X[indices], Y[indices]

    Y_onehot = OneHotEncoder(sparse_output=False).fit_transform(Y.reshape(-1, 1))
    Y = np.argmax(Y_onehot, axis=1).reshape(-1, 1)

    # Split the datasets according to the defined sizes
    start = 0
    subsets = {}
    if len(splits) == 4:
        subset_names = ["X_train", "X_stop", "X_calibration", "X_test"]
    elif len(splits) == 3:
        subset_names = ["X_train", "X_calibration", "X_test"]
    elif len(splits) == 5:
        subset_names = ["X_train", "X_rectification", "X_stop", "X_calibration", "X_test"]
    
    for i, name in enumerate(subset_names):
        end = start + split_sizes[i]
        subsets[name] = X[start:end]
        subsets[name.replace("X_", "Y_")] = Y[start:end]
        start = end
    
    if not normalize:
        return subsets
    
    if strategy == "StandardScaler":
        # StandardScaler normalization
        print("StandardScaler")
        scaler = StandardScaler()
        subsets["X_train"] = scaler.fit_transform(subsets["X_train"])
        for name in subset_names[1:]:
            subsets[name] = scaler.transform(subsets[name])
        return subsets
    
    # Quantile normalization for X
    x_transformer = QuantileTransformer(output_distribution='normal')
    subsets["X_train"] = x_transformer.fit_transform(subsets["X_train"])
    for name in subset_names[1:]:  # Ne pas refitter, appliquer la même transformation aux autres sets
        subsets[name] = x_transformer.transform(subsets[name])

    return subsets

