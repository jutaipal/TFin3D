"""Numbers-only .pfmc3 (29-row) and .admc3 (45-row) reader, writer, validator, and RC utilities.

Specification: pfmc2/PFMC3_ADMC3_SPEC.md (Revision 0.4).
No text headers, row names, or comments are written inside .pfmc3 or .admc3 motif files.
Row order of the 8-row base+modification block is strictly:
    0: A, 1: C, 2: G, 3: T, 4: mA, 5: TomA, 6: mC, 7: GomC
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

FORMAT_VERSION_C3 = "0.4"

ROW_NAMES_8 = ("A", "C", "G", "T", "mA", "TomA", "mC", "GomC")
RC_PERM_8 = (3, 2, 1, 0, 5, 4, 7, 6)

DINUC_ORDER_16 = (
    "AA", "AC", "AG", "AT",
    "CA", "CC", "CG", "CT",
    "GA", "GC", "GG", "GT",
    "TA", "TC", "TG", "TT",
)
_COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}
RC_PERM_16 = tuple(DINUC_ORDER_16.index(_COMP[d[1]] + _COMP[d[0]]) for d in DINUC_ORDER_16)

# 12 H-bond contact rows (Jolma et al. 2015): RC reverses columns and reverses the 12-row order
# (Fwd maj P <-> Rev maj P, Fwd min P <-> Rev min P, ..., Fwd min B <-> Rev min B).
RC_PERM_CONTACTS_12 = tuple(range(11, -1, -1))

PFMC3_NUM_ROWS = 29
ADMC3_NUM_ROWS = 45


def _fmt_val(v) -> str:
    if v is None:
        return "ND"
    if isinstance(v, str):
        return v
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "ND"
        # Clean compact numeric formatting (preserve exact integers cleanly)
        if abs(v - round(float(v))) < 1e-9 and abs(v) < 1e12:
            return str(int(round(float(v))))
        return f"{float(v):.6g}"
    return str(v)


def _parse_numeric_or_nd(tok: str) -> float | None:
    if tok == "ND":
        return None
    return float(tok)


def _read_raw_rows(path: Path) -> list[list[str]]:
    lines = [ln for ln in Path(path).read_text().splitlines() if ln != ""]
    return [ln.split("\t") for ln in lines]


def _read_pfmc2_raw(path: Path) -> dict:
    rows = _read_raw_rows(path)
    if len(rows) != 25:
        raise ValueError(f"Expected 25-row PFMC2 v0.3 file, got {len(rows)} rows in {path}")
    W = len(rows[0])
    pfm = np.array([[float(x) for x in rows[i]] for i in range(4)], dtype=np.float64)
    contacts = [rows[i] for i in range(4, 16)]
    meta_rows = [list(rows[i]) for i in range(16, 25)]  # 9 rows: 17..25
    return {
        "width": W,
        "pfm": pfm,
        "contacts": contacts,
        "meta_rows": meta_rows,
    }


def _normalize_mod_rows(mod_rows: np.ndarray | list | None, W: int) -> list[list[str]]:
    if mod_rows is None:
        return [["ND"] * W for _ in range(4)]
    arr = np.asarray(mod_rows, dtype=object)
    if arr.shape != (4, W):
        raise ValueError(f"Expected mod_rows shape (4, {W}), got {arr.shape}")
    return [[_fmt_val(arr[r, c]) for c in range(W)] for r in range(4)]


def _normalize_dinuc_rows(dinuc_rows: np.ndarray | list | None, W: int) -> list[list[str]]:
    wm1 = max(W - 1, 0)
    if dinuc_rows is None:
        return [["ND"] * wm1 for _ in range(16)]
    arr = np.asarray(dinuc_rows, dtype=object)
    if arr.shape != (16, wm1):
        raise ValueError(f"Expected dinuc_rows shape (16, {wm1}), got {arr.shape}")
    return [[_fmt_val(arr[r, c]) for c in range(wm1)] for r in range(16)]


def pfmc2_to_pfmc3_record(
    pfmc2_path: str | Path,
    *,
    mod_rows: np.ndarray | list | None = None,
) -> dict:
    """Convert an existing 25-row PFMC2 v0.3 file into a 29-row PFMC3 v0.4 record."""
    base = _read_pfmc2_raw(Path(pfmc2_path))
    W = base["width"]
    meta_rows = [list(r) for r in base["meta_rows"]]
    # Row 25 (index 4 inside meta_rows, corresponding to PFMC2 row 21) carries format version.
    meta_rows[4][0] = FORMAT_VERSION_C3
    return {
        "format": "pfmc3",
        "version": FORMAT_VERSION_C3,
        "width": W,
        "base_rows": [[_fmt_val(base["pfm"][r, c]) for c in range(W)] for r in range(4)],
        "mod_rows": _normalize_mod_rows(mod_rows, W),
        "contacts": [list(r) for r in base["contacts"]],
        "meta_rows": meta_rows,
    }


def pfmc2_to_admc3_record(
    pfmc2_path: str | Path,
    *,
    mod_rows: np.ndarray | list | None = None,
    dinuc_rows: np.ndarray | list | None = None,
) -> dict:
    """Convert an existing 25-row PFMC2 v0.3 file into a 45-row ADMC3 v0.4 record."""
    rec = pfmc2_to_pfmc3_record(pfmc2_path, mod_rows=mod_rows)
    W = rec["width"]
    rec["format"] = "admc3"
    rec["dinuc_rows"] = _normalize_dinuc_rows(dinuc_rows, W)
    return rec


def write_pfmc3(rec: dict, out_path: str | Path) -> Path:
    """Write a numbers-only 29-row .pfmc3 file (zero headers or text labels)."""
    if rec.get("format") != "pfmc3":
        raise ValueError(f"Expected format='pfmc3', got {rec.get('format')}")
    rows = rec["base_rows"] + rec["mod_rows"] + rec["contacts"] + rec["meta_rows"]
    if len(rows) != PFMC3_NUM_ROWS:
        raise ValueError(f"Expected {PFMC3_NUM_ROWS} rows, got {len(rows)}")
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join("\t".join(r) for r in rows) + "\n")
    return p


def write_admc3(rec: dict, out_path: str | Path) -> Path:
    """Write a numbers-only 45-row .admc3 file (zero headers or text labels)."""
    if rec.get("format") != "admc3":
        raise ValueError(f"Expected format='admc3', got {rec.get('format')}")
    rows = rec["base_rows"] + rec["mod_rows"] + rec["dinuc_rows"] + rec["contacts"] + rec["meta_rows"]
    if len(rows) != ADMC3_NUM_ROWS:
        raise ValueError(f"Expected {ADMC3_NUM_ROWS} rows, got {len(rows)}")
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join("\t".join(r) for r in rows) + "\n")
    return p


def read_pfmc3(path: str | Path) -> dict:
    rows = _read_raw_rows(Path(path))
    if len(rows) != PFMC3_NUM_ROWS:
        raise ValueError(f"Expected {PFMC3_NUM_ROWS} rows in .pfmc3, got {len(rows)}")
    W = len(rows[0])
    return {
        "format": "pfmc3",
        "version": rows[24][0],
        "width": W,
        "base_rows": rows[0:4],
        "mod_rows": rows[4:8],
        "contacts": rows[8:20],
        "meta_rows": rows[20:29],
    }


def read_admc3(path: str | Path) -> dict:
    rows = _read_raw_rows(Path(path))
    if len(rows) != ADMC3_NUM_ROWS:
        raise ValueError(f"Expected {ADMC3_NUM_ROWS} rows in .admc3, got {len(rows)}")
    W = len(rows[0])
    return {
        "format": "admc3",
        "version": rows[40][0],
        "width": W,
        "base_rows": rows[0:4],
        "mod_rows": rows[4:8],
        "dinuc_rows": rows[8:24],
        "contacts": rows[24:36],
        "meta_rows": rows[36:45],
    }


def validate_c3_file(path: str | Path) -> list[str]:
    """Validate a .pfmc3 or .admc3 file strictly against PFMC3_ADMC3_SPEC.md. Returns error list."""
    p = Path(path)
    rows = _read_raw_rows(p)
    errs: list[str] = []
    if len(rows) == PFMC3_NUM_ROWS:
        fmt = "pfmc3"
        contact_start, meta_start = 8, 20
    elif len(rows) == ADMC3_NUM_ROWS:
        fmt = "admc3"
        contact_start, meta_start = 24, 36
    else:
        return [f"Unexpected row count {len(rows)} (expected {PFMC3_NUM_ROWS} or {ADMC3_NUM_ROWS})"]

    W = len(rows[0])
    if W < 2:
        errs.append(f"Motif width {W} < 2")

    # Rows 1..8: must be pure numeric or ND (no text labels!)
    for r_idx in range(8):
        if len(rows[r_idx]) != W:
            errs.append(f"Row {r_idx + 1} width {len(rows[r_idx])} != {W}")
        for tok in rows[r_idx]:
            try:
                _parse_numeric_or_nd(tok)
            except ValueError:
                errs.append(f"Non-numeric token '{tok}' in row {r_idx + 1}")
                break

    if fmt == "admc3":
        for r_idx in range(8, 24):
            if len(rows[r_idx]) != W - 1:
                errs.append(f"Dinuc row {r_idx + 1} width {len(rows[r_idx])} != {W - 1}")
            for tok in rows[r_idx]:
                try:
                    _parse_numeric_or_nd(tok)
                except ValueError:
                    errs.append(f"Non-numeric token '{tok}' in dinuc row {r_idx + 1}")
                    break

    # 12 H-bond contact rows
    for k in range(12):
        r_idx = contact_start + k
        if len(rows[r_idx]) != W:
            errs.append(f"Contact row {r_idx + 1} width {len(rows[r_idx])} != {W}")
        for tok in rows[r_idx]:
            if tok != "ND":
                try:
                    int(tok)
                except ValueError:
                    errs.append(f"Invalid contact token '{tok}' in row {r_idx + 1}")
                    break

    # Version row (meta_start + 4)
    ver = rows[meta_start + 4][0]
    if ver != FORMAT_VERSION_C3:
        errs.append(f"Format version '{ver}' != '{FORMAT_VERSION_C3}'")

    # Envelope row (meta_start + 7): 8 tokens
    if len(rows[meta_start + 7]) != 8:
        errs.append(f"Envelope row {meta_start + 8} has {len(rows[meta_start + 7])} tokens != 8")

    # Footprint bitmask row (meta_start + 8): W tokens, each ND or int in 0..15
    mask_row = rows[meta_start + 8]
    if len(mask_row) != W:
        errs.append(f"Footprint bitmask row width {len(mask_row)} != {W}")
    for tok in mask_row:
        if tok != "ND":
            try:
                iv = int(tok)
                if not (0 <= iv <= 15):
                    errs.append(f"Bitmask {iv} out of range 0..15")
            except ValueError:
                errs.append(f"Invalid bitmask token '{tok}'")
                break
    return errs


def _swap_bitmask_strand(tok: str) -> str:
    if tok == "ND":
        return "ND"
    m = int(tok)
    b4 = (m & 4) >> 2
    b8 = (m & 8) >> 3
    return str((m & 3) | (b8 << 2) | (b4 << 3))


def rc_c3_record(rec: dict) -> dict:
    """Exact reverse-complement transform of a .pfmc3 or .admc3 record."""
    rows8 = rec["base_rows"] + rec["mod_rows"]
    rc8 = [list(reversed(rows8[src])) for src in RC_PERM_8]
    rc_contacts = [list(reversed(rec["contacts"][src])) for src in RC_PERM_CONTACTS_12]
    rc_meta = [list(r) for r in rec["meta_rows"]]
    # Reverse footprint bitmask columns and swap fwd/rev backbone bits (4 <-> 8)
    rc_meta[8] = [_swap_bitmask_strand(tok) for tok in reversed(rc_meta[8])]

    out = {
        "format": rec["format"],
        "version": rec["version"],
        "width": rec["width"],
        "base_rows": rc8[0:4],
        "mod_rows": rc8[4:8],
        "contacts": rc_contacts,
        "meta_rows": rc_meta,
    }
    if rec["format"] == "admc3":
        out["dinuc_rows"] = [list(reversed(rec["dinuc_rows"][src])) for src in RC_PERM_16]
    return out


def compute_empirical_dinuc_matrix(seqs: list[str] | np.ndarray, width: int) -> np.ndarray:
    """Compute exact 16 x (W-1) adjacent dinucleotide count matrix from aligned width-W motif strings."""
    counts = np.zeros((16, width - 1), dtype=np.float64)
    idx_map = {d: i for i, d in enumerate(DINUC_ORDER_16)}
    for s in seqs:
        if len(s) != width:
            continue
        su = s.upper()
        for j in range(width - 1):
            di = su[j : j + 2]
            di_idx = idx_map.get(di)
            if di_idx is not None:
                counts[di_idx, j] += 1.0
    return counts


def c3_record_to_arrays(rec_or_path: dict | str | Path) -> dict[str, np.ndarray | int | str | None]:
    """Decode a `.pfmc3` or `.admc3` record (or file path) into numeric NumPy arrays (`ND` -> `np.nan`)."""
    if isinstance(rec_or_path, (str, Path)):
        p = Path(rec_or_path)
        rows = _read_raw_rows(p)
        rec = read_admc3(p) if len(rows) == ADMC3_NUM_ROWS else read_pfmc3(p)
    else:
        rec = rec_or_path

    def _to_f64(mat: list[list[str]]) -> np.ndarray:
        return np.array(
            [[np.nan if tok == "ND" else float(tok) for tok in row] for row in mat],
            dtype=np.float64,
        )

    base = _to_f64(rec["base_rows"])  # [4, W]
    mod = _to_f64(rec["mod_rows"])    # [4, W]
    rows8 = np.concatenate([base, mod], axis=0)  # [8, W]
    dinuc = _to_f64(rec["dinuc_rows"]) if "dinuc_rows" in rec else None  # [16, W-1]
    contacts = _to_f64(rec["contacts"])  # [12, W]
    env = np.array([np.nan if tok == "ND" else float(tok) for tok in rec["meta_rows"][7]], dtype=np.float64)
    bitmask = np.array([-1 if tok == "ND" else int(tok) for tok in rec["meta_rows"][8]], dtype=np.int32)
    return {
        "format": rec["format"],
        "version": rec["version"],
        "width": int(rec["width"]),
        "rows8": rows8,
        "base_rows": base,
        "mod_rows": mod,
        "dinuc_rows": dinuc,
        "contacts": contacts,
        "envelope": env,
        "footprint_bitmask": bitmask,
    }
