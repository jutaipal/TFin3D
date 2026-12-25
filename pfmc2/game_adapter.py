"""Thin GAME-style Predictor/Evaluator adapter supporting Native and Local HTTP modes.

Separates predictors (raw DNA strings -> batched numeric predictions) from evaluators
(shared metrics across regimes, catastrophic errors, and signed sensitivity), so the
exact same model checkpoint and metric code run in:
  1. Native in-process mode (`predict_native`) — zero HTTP/JSON serialization overhead
     for training loops and checkpoint evaluation.
  2. Local HTTP mode (`predict_local_http`) — batched JSON `POST /predict` over
     `127.0.0.1` testing thin transport-layer API interoperability.

Note: This module implements a local GAME-style Predictor/Evaluator HTTP transport
interface for interoperability and overhead benchmarking; it does NOT claim external
containerized Apptainer GAME compliance until tested against the external GAME API.
"""
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}
RC_TRANS = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def rc_dna(seq):
    """Reverse complement a DNA string."""
    return seq.translate(RC_TRANS)[::-1]


def encode_dna_onehot(seqs, dtype=np.float32):
    """Encode equal-length DNA strings `list[str]` into one-hot array `[B, 4, L]`.

    Ambiguous bases (e.g. 'N') are encoded as uniform `[0.25, 0.25, 0.25, 0.25]`.
    """
    if not seqs:
        raise ValueError("seqs must be non-empty")
    L = len(seqs[0])
    arr = np.zeros((len(seqs), 4, L), dtype=dtype)
    for b, s in enumerate(seqs):
        if len(s) != L:
            raise ValueError(f"Sequence length mismatch: expected {L}, got {len(s)}")
        for i, ch in enumerate(s):
            idx = BASE_TO_IDX.get(ch)
            if idx is not None:
                arr[b, idx, i] = 1.0
            else:
                arr[b, :, i] = 0.25
    return arr


def pfm_to_log_odds_kernel(pfm, bg_floor=0.02):
    """Convert a `[4, W]` count/probability PFM into a biophysical log2-odds PWM kernel `[4, W]`."""
    mat = np.asarray(pfm, dtype=np.float64)
    if mat.shape[0] != 4:
        raise ValueError(f"Expected PFM shape (4, W), got {mat.shape}")
    col_sum = np.maximum(mat.sum(axis=0, keepdims=True), 1e-9)
    freq = mat / col_sum
    probs = (1.0 - 4.0 * bg_floor) * freq + bg_floor
    return np.log2(np.clip(probs, 1e-6, 1.0) / 0.25)


class TorchSeq2ExprPredictor:
    """Thin predictor wrapper mapping raw DNA strings -> scalar expression predictions."""

    def __init__(self, model, *, model_name="seq2expr_model", device="cpu", dtype=torch.float32):
        self.model = model
        self.model_name = str(model_name)
        self.device = torch.device(device)
        self.dtype = dtype

    def predict_batch(self, seqs):
        """Predict expression for a batch of DNA strings using the wrapped PyTorch model."""
        x_np = encode_dna_onehot(seqs, dtype=np.float32)
        x = torch.from_numpy(x_np).to(device=self.device, dtype=self.dtype)
        self.model.eval()
        with torch.no_grad():
            y = self.model(x)
            if isinstance(y, tuple):
                y = y[0]
            return y.detach().cpu().numpy().astype(np.float64).reshape(-1)


def predict_native(predictor, seqs, *, batch_size=128):
    """Native in-process batched prediction with zero HTTP/JSON overhead."""
    out = []
    for i in range(0, len(seqs), batch_size):
        out.append(predictor.predict_batch(seqs[i : i + batch_size]))
    return np.concatenate(out, axis=0) if out else np.zeros((0,), dtype=np.float64)


def _make_handler(predictor):
    class _PredictHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # Keep local server quiet during tests/benchmarks

        def do_GET(self):
            if self.path == "/health":
                payload = json.dumps({"status": "ok", "model_name": predictor.model_name}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_error(404, "Not found")

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404, "Not found")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seqs = body.get("sequences")
                if not isinstance(seqs, list) or not seqs:
                    raise ValueError("'sequences' must be a non-empty list of DNA strings")
                preds = predictor.predict_batch(seqs)
                payload = json.dumps({
                    "model_name": predictor.model_name,
                    "readout": body.get("readout", "expression"),
                    "n_sequences": len(seqs),
                    "predictions": [float(v) for v in preds],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)

    return _PredictHandler


def predict_local_http(predictor, seqs, *, batch_size=128, timeout=30.0):
    """Run batched JSON HTTP predictions against an ephemeral localhost GAME-style server."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(predictor))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}/predict"
    preds = []
    try:
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i : i + batch_size]
            req_bytes = json.dumps({"sequences": batch, "readout": "expression"}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=req_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} from {url}")
                data = json.loads(resp.read().decode("utf-8"))
                preds.extend(data["predictions"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
    return np.asarray(preds, dtype=np.float64)


def verify_native_vs_http(predictor, seqs, *, batch_size=64, atol=1e-6):
    """Compare Native vs Local HTTP predictions for numerical equivalence and runtime overhead."""
    # Warm up one native call so one-time PyTorch lazy init does not skew timings
    _ = predictor.predict_batch(seqs[: min(8, len(seqs))])

    t0 = time.perf_counter()
    y_native = predict_native(predictor, seqs, batch_size=batch_size)
    t_native_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_http = predict_local_http(predictor, seqs, batch_size=batch_size)
    t_http_ms = (time.perf_counter() - t1) * 1000.0

    diff = np.abs(y_native - y_http)
    max_diff = float(np.max(diff)) if len(diff) else 0.0
    mean_diff = float(np.mean(diff)) if len(diff) else 0.0
    n = max(1, len(seqs))
    return dict(
        n_sequences=len(seqs),
        batch_size=int(batch_size),
        max_abs_diff=max_diff,
        mean_abs_diff=mean_diff,
        atol=float(atol),
        equivalent=bool(max_diff <= atol),
        native_ms=round(t_native_ms, 3),
        http_ms=round(t_http_ms, 3),
        native_seqs_per_s=round(n / max(1e-9, t_native_ms / 1000.0), 1),
        http_seqs_per_s=round(n / max(1e-9, t_http_ms / 1000.0), 1),
        http_overhead_ratio=round(t_http_ms / max(1e-9, t_native_ms), 2),
    )


def evaluate_seq2expr_predictions(y_true, y_pred, regimes, *, catastrophic_thresh=1.0):
    """Shared scientific evaluator for sequence-to-expression benchmarks.

    Reports overall R2/RMSE/correlations, per-regime RMSE (including rare opposite-groove
    cooperativity and steric clashes), signed sensitivity on interacting vs additive pairs,
    and catastrophic error rate & severity (`|err| > catastrophic_thresh`).
    """
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    regs = np.asarray(regimes)
    err = yp - yt
    abs_err = np.abs(err)

    var = float(np.var(yt))
    mse = float(np.mean(err ** 2))
    r2 = 1.0 - mse / max(var, 1e-12)
    rmse = float(np.sqrt(mse))
    pr = float(pearsonr(yt, yp)[0]) if np.std(yt) > 1e-12 and np.std(yp) > 1e-12 else 0.0
    sr = float(spearmanr(yt, yp)[0]) if np.std(yt) > 1e-12 and np.std(yp) > 1e-12 else 0.0

    cat_mask = abs_err > float(catastrophic_thresh)
    cat_rate = float(np.mean(cat_mask))
    cat_severity = float(np.mean(abs_err[cat_mask])) if np.any(cat_mask) else 0.0

    per_regime = {}
    for rname in sorted(set(regs.tolist())):
        m = regs == rname
        per_regime[rname] = dict(
            n=int(np.sum(m)),
            rmse=round(float(np.sqrt(np.mean(err[m] ** 2))), 4),
            mean_bias=round(float(np.mean(err[m])), 4),
            cat_rate=round(float(np.mean(cat_mask[m])), 4),
        )

    # Signed sensitivity: mean prediction gap between opposite-groove coop and steric clash
    # relative to ground-truth gap (1.0 = exact signed contrast recovery, 0.0 = blind to 3D sign)
    signed_sens = None
    if "opp_groove_coop" in per_regime and "same_groove_clash" in per_regime:
        m_op = regs == "opp_groove_coop"
        m_cl = regs == "same_groove_clash"
        true_gap = float(np.mean(yt[m_op]) - np.mean(yt[m_cl]))
        pred_gap = float(np.mean(yp[m_op]) - np.mean(yp[m_cl]))
        signed_sens = dict(
            true_opp_minus_clash=round(true_gap, 4),
            pred_opp_minus_clash=round(pred_gap, 4),
            signed_recovery_ratio=round(pred_gap / true_gap, 4) if abs(true_gap) > 1e-6 else 0.0,
        )

    return dict(
        n=int(len(yt)),
        r2=round(r2, 4),
        rmse=round(rmse, 4),
        pearson_r=round(pr, 4),
        spearman_rho=round(sr, 4),
        catastrophic_thresh=float(catastrophic_thresh),
        catastrophic_rate=round(cat_rate, 4),
        catastrophic_severity=round(cat_severity, 4),
        per_regime=per_regime,
        signed_sensitivity=signed_sens,
    )
