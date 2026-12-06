"""Zero-zarr HDF5 (.h5ad) reader supporting AnnData v0.6 structured datasets, v0.7, and v0.8+ via h5py."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


def _decode_arr(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind in ("S", "O"):
        return np.array(
            [x.decode("utf-8", errors="replace") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]
        )
    return arr


def read_h5ad_table(group: h5py.Group | h5py.Dataset, parent: h5py.Group | None = None, name: str = "") -> pd.DataFrame:
    """Read an AnnData obs or var HDF5 Group or structured Dataset into a pandas DataFrame."""
    if isinstance(group, h5py.Dataset):
        # Legacy AnnData v0.6 structured array format (e.g. norman_2019_raw.h5ad)
        arr = group[:]
        names = list(arr.dtype.names or [])
        idx_col = group.attrs.get("_index", "index")
        if isinstance(idx_col, bytes):
            idx_col = idx_col.decode("utf-8")
        uns_cats = None
        if parent is not None and "uns" in parent:
            uns = parent["uns"]
            if isinstance(uns, h5py.Group):
                uns_cats = uns
        data: dict[str, Any] = {}
        index = None
        for col in names:
            vals = arr[col]
            matched_cat = None
            if uns_cats is not None and vals.dtype.kind in ("i", "u"):
                for ck in (f"{name}_{col}_categories", f"{col}_categories"):
                    if ck in uns_cats:
                        matched_cat = ck
                        break
            if matched_cat is not None:
                categories = _decode_arr(uns_cats[matched_cat][:])
                vals = np.where(vals >= 0, categories[np.maximum(vals, 0)], "")
            else:
                vals = _decode_arr(vals)
            if col == idx_col or (index is None and col in {"index", "_index"}):
                index = vals
            else:
                data[col] = vals
        return pd.DataFrame(data, index=index)

    idx_col = group.attrs.get("_index", "_index")
    if isinstance(idx_col, bytes):
        idx_col = idx_col.decode("utf-8")

    col_order = group.attrs.get("column-order", None)
    if col_order is not None:
        cols = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in col_order]
    else:
        cols = [k for k in group.keys() if k not in {idx_col, "__categories"}]

    cats_group = group.get("__categories", None)
    data = {}
    for col in cols:
        if col not in group:
            continue
        item = group[col]
        if isinstance(item, h5py.Group):
            codes = item["codes"][:]
            categories = _decode_arr(item["categories"][:])
            out = np.where(codes >= 0, categories[np.maximum(codes, 0)], "")
            data[col] = out
        elif isinstance(item, h5py.Dataset):
            vals = item[:]
            if cats_group is not None and col in cats_group:
                categories = _decode_arr(cats_group[col][:])
                out = np.where(vals >= 0, categories[np.maximum(vals, 0)], "")
                data[col] = out
            else:
                data[col] = _decode_arr(vals)

    if idx_col in group and isinstance(group[idx_col], h5py.Dataset):
        index = _decode_arr(group[idx_col][:])
    else:
        index = None
    return pd.DataFrame(data, index=index)


def get_h5ad_shape(f: h5py.File, matrix_path: str = "X") -> tuple[int, int]:
    obj = f[matrix_path]
    if isinstance(obj, h5py.Dataset):
        return int(obj.shape[0]), int(obj.shape[1])
    for attr_k in ("shape", "h5sparse_shape"):
        shape = obj.attrs.get(attr_k)
        if shape is not None:
            return int(shape[0]), int(shape[1])
    var_key = "raw/var" if matrix_path.startswith("raw/") else "var"
    obs_df = read_h5ad_table(f["obs"], parent=f, name="obs")
    var_df = read_h5ad_table(f[var_key], parent=f, name="var")
    return len(obs_df), len(var_df)


def load_h5ad_matrix(
    path: str | Path,
    matrix_path: str = "X",
    row_indices: np.ndarray | None = None,
    col_indices: np.ndarray | None = None,
) -> sp.csr_matrix | np.ndarray:
    """Load full or row/col-subsetted expression matrix from an .h5ad file."""
    with h5py.File(path, "r") as f:
        obj = f[matrix_path]
        n_rows, n_cols = get_h5ad_shape(f, matrix_path)
        if isinstance(obj, h5py.Dataset):
            if row_indices is not None:
                order = np.argsort(row_indices)
                sorted_rows = row_indices[order]
                mat = obj[sorted_rows, :]
                inv = np.argsort(order)
                mat = mat[inv]
            else:
                mat = obj[:]
            if col_indices is not None:
                mat = mat[:, col_indices]
            return np.asarray(mat, dtype=np.float32)

        fmt = obj.attrs.get("encoding-type", obj.attrs.get("h5sparse_format", b"csr_matrix"))
        if isinstance(fmt, bytes):
            fmt = fmt.decode("utf-8")
        is_csr = "csr" in fmt.lower()
        indptr = obj["indptr"][:]
        if is_csr:
            if row_indices is None:
                data = obj["data"][:].astype(np.float32, copy=False)
                indices = obj["indices"][:]
                csr = sp.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols))
            else:
                row_indices = np.asarray(row_indices, dtype=np.int64)
                if len(row_indices) > 0.35 * n_rows:
                    data = obj["data"][:].astype(np.float32, copy=False)
                    indices = obj["indices"][:]
                    csr = sp.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols))[row_indices]
                else:
                    datas, idxs, new_indptr = [], [], [0]
                    ds_data = obj["data"]
                    ds_idx = obj["indices"]
                    for r in row_indices:
                        s, e = int(indptr[r]), int(indptr[r + 1])
                        if e > s:
                            datas.append(ds_data[s:e].astype(np.float32, copy=False))
                            idxs.append(ds_idx[s:e])
                        new_indptr.append(new_indptr[-1] + (e - s))
                    flat_d = np.concatenate(datas) if datas else np.zeros(0, dtype=np.float32)
                    flat_i = np.concatenate(idxs) if idxs else np.zeros(0, dtype=np.int32)
                    csr = sp.csr_matrix(
                        (flat_d, flat_i, np.array(new_indptr, dtype=np.int64)),
                        shape=(len(row_indices), n_cols),
                    )
        else:
            data = obj["data"][:].astype(np.float32, copy=False)
            indices = obj["indices"][:]
            csc = sp.csc_matrix((data, indices, indptr), shape=(n_rows, n_cols))
            csr = csc.tocsr()
            if row_indices is not None:
                csr = csr[row_indices]
        if col_indices is not None:
            csr = csr[:, col_indices]
        return csr
