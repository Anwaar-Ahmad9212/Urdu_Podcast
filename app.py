import json
import os
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from transformers import AutoModel, AutoTokenizer

st.set_page_config(page_title="Urdu Podcast Emotion & Trend Analyzer", layout="wide")


class EmotionMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden: int = 256, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class ContextAttentionEmotionModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        mode: str = "bigru_attn",
        win_len: int = 7,
        d_model: int = 192,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.mode = mode
        self.center = win_len // 2
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if mode != "no_ctx":
            self.pos_emb = nn.Embedding(win_len, d_model)
            self.spk_emb = nn.Embedding(2, d_model)
        if mode in {"bigru_only", "bigru_attn"}:
            self.gru = nn.GRU(d_model, d_model // 2, batch_first=True, bidirectional=True)
            self.gru_norm = nn.LayerNorm(d_model)
        if mode == "bigru_attn":
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.scale = d_model ** -0.5

        head_in = d_model if mode == "no_ctx" else d_model * 2
        self.head = nn.Sequential(
            nn.Linear(head_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x_win, mask_win, spk_win):
        h = self.proj(x_win)
        pos_ids = torch.arange(x_win.size(1), device=x_win.device).unsqueeze(0)
        h = h + self.pos_emb(pos_ids) + self.spk_emb(spk_win)
        h_seq, _ = self.gru(h)
        h_seq = self.gru_norm(h_seq + h)
        h_center_seq = h_seq[:, self.center, :]

        q = self.q_proj(h_center_seq).unsqueeze(1)
        k = self.k_proj(h_seq)
        v = self.v_proj(h_seq)
        scores = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale
        scores = scores.masked_fill(mask_win <= 0.0, -1e9)
        attn_weights = torch.softmax(scores, dim=-1)
        ctx = torch.bmm(attn_weights.unsqueeze(1), v).squeeze(1)
        feat = torch.cat([h_center_seq, ctx], dim=-1)
        return self.head(feat), attn_weights


@st.cache_resource(show_spinner="Loading text encoder and best trained emotion model (cached once)...")
def load_models(weights_dir: str = "weights"):
    config_path = os.path.join(weights_dir, "model_config.json")
    ctx_ckpt_path = os.path.join(weights_dir, "context_emotion_model.pt")
    mlp_ckpt_path = os.path.join(weights_dir, "emotion_classifier.pt")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing 'model_config.json' in '{weights_dir}/'.")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if os.path.exists(ctx_ckpt_path):
        ckpt_path = ctx_ckpt_path
        model_kind = "context"
    elif os.path.exists(mlp_ckpt_path):
        ckpt_path = mlp_ckpt_path
        model_kind = "mlp"
    else:
        raise FileNotFoundError(
            f"No model checkpoint found in '{weights_dir}/'. Place 'context_emotion_model.pt' (or 'emotion_classifier.pt') there."
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if model_kind == "context":
        clf = ContextAttentionEmotionModel(
            in_dim=int(ckpt["in_dim"]),
            num_classes=int(ckpt["num_classes"]),
            mode="bigru_attn",
            win_len=int(ckpt.get("win_len", 7)),
            d_model=192,
            dropout=0.35,
        )
    else:
        clf = EmotionMLP(
            in_dim=int(ckpt["in_dim"]),
            num_classes=int(ckpt["num_classes"]),
            hidden=int(ckpt.get("hidden", 256)),
            dropout=float(ckpt.get("dropout", 0.35)),
        )
    clf.load_state_dict(ckpt["state_dict"])
    clf.eval()

    tokenizer = AutoTokenizer.from_pretrained(cfg["encoder_name"])
    encoder = AutoModel.from_pretrained(cfg["encoder_name"])
    encoder.eval()

    return {
        "cfg": cfg,
        "clf": clf,
        "model_kind": model_kind,
        "win_len": int(ckpt.get("win_len", 7)),
        "tokenizer": tokenizer,
        "encoder": encoder,
        "scaler_mean": ckpt["scaler_mean"].numpy(),
        "scaler_scale": ckpt["scaler_scale"].numpy(),
    }


def build_episode_windows(n: int, speakers: np.ndarray, win_len: int = 7):
    w = win_len // 2
    win_idx = np.zeros((n, win_len), dtype=np.int64)
    win_mask = np.zeros((n, win_len), dtype=np.float32)
    win_spk = np.zeros((n, win_len), dtype=np.int64)
    for i in range(n):
        c_spk = speakers[i]
        for off in range(-w, w + 1):
            c = off + w
            j = i + off
            if 0 <= j < n:
                win_idx[i, c] = j
                win_mask[i, c] = 1.0
                win_spk[i, c] = 1 if speakers[j] == c_spk else 0
            else:
                win_idx[i, c] = i
                win_mask[i, c] = 0.0
                win_spk[i, c] = 0
    return win_idx, win_mask, win_spk


def predict_episode(df_in: pd.DataFrame, bundle: dict, batch_size: int = 16) -> pd.DataFrame:
    tokenizer = bundle["tokenizer"]
    encoder = bundle["encoder"]
    clf = bundle["clf"]
    cfg = bundle["cfg"]
    max_len = int(cfg.get("max_length", 256))
    id2label = {int(k): v for k, v in cfg["id2label"].items()}

    # Sort temporally by start_s for accurate sequence context, keeping original row index
    work_df = df_in.copy()
    work_df["_orig_idx"] = np.arange(len(work_df))
    work_df["_start_num"] = pd.to_numeric(work_df["start_s"], errors="coerce").fillna(0.0)
    work_df = work_df.sort_values("_start_num", kind="mergesort").reset_index(drop=True)

    texts = work_df["transcript"].fillna("").astype(str).tolist()
    non_empty = np.array([len(t.strip()) > 0 for t in texts], dtype=bool)
    n = len(texts)
    embs = np.zeros((n, int(encoder.config.hidden_size)), dtype=np.float32)

    progress = st.progress(0.0, text="Extracting text embeddings & predicting emotions on CPU...")
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            enc = tokenizer(
                texts[start:end],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            out = encoder(**enc).last_hidden_state
            if cfg.get("pooling", "mean") == "cls":
                vec = out[:, 0, :]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).type_as(out)
                vec = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            embs[start:end] = vec.numpy()
            progress.progress(end / n, text=f"Processed {end}/{n} clips...")

        scale = np.where(bundle["scaler_scale"] == 0, 1.0, bundle["scaler_scale"])
        scaled = ((embs - bundle["scaler_mean"]) / scale).astype(np.float32)
        scaled[~non_empty] = 0.0

        if bundle["model_kind"] == "context":
            if "speaker" in work_df.columns:
                speakers = work_df["speaker"].fillna("SPEAKER_00").astype(str).str.strip().values
            else:
                speakers = np.full(n, "SPEAKER_00", dtype=object)
            w_idx, w_mask, w_spk = build_episode_windows(n, speakers, bundle["win_len"])
            x_t = torch.from_numpy(scaled)
            logits, _ = clf(x_t[torch.from_numpy(w_idx)], torch.from_numpy(w_mask), torch.from_numpy(w_spk))
        else:
            logits = clf(torch.from_numpy(scaled))

        probs = torch.softmax(logits, dim=1).numpy()
        pred_ids = probs.argmax(axis=1)
        pred_conf = probs.max(axis=1)

    progress.empty()
    work_df["predicted_emotion"] = [id2label[int(i)] for i in pred_ids]
    work_df["confidence"] = np.round(pred_conf, 4)
    work_df["minute"] = work_df["_start_num"] / 60.0
    work_df["time_bin_5m"] = (work_df["minute"] // 5).astype(int)
    work_df = work_df.sort_values("_orig_idx").drop(columns=["_orig_idx", "_start_num"]).reset_index(drop=True)
    return work_df


st.title("Urdu Podcast Emotion & Temporal Trend Analyzer")
st.caption("Upload a transcribed podcast episode CSV (`start_s` and `transcript` required) to predict clip emotions and visualize 5-minute trends.")

try:
    model_bundle = load_models("weights")
    model_tag = "Context+Attention (BiGRU + Query Attn)" if model_bundle["model_kind"] == "context" else "Single-Clip MLP"
    st.caption(f"Active model: `{model_tag}` | Encoder: `{model_bundle['cfg']['encoder_name']}`")
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

uploaded = st.file_uploader("Upload Podcast Episode CSV", type=["csv"])
if uploaded is None:
    st.info("Waiting for an episode CSV upload. Required columns: `start_s`, `transcript`.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded, encoding="utf-8-sig")
except Exception as exc:
    st.error(f"Failed to parse CSV file: {exc}")
    st.stop()

required_cols = ["start_s", "transcript"]
missing_cols = [c for c in required_cols if c not in raw_df.columns]
if missing_cols:
    st.error(f"Missing required column(s): {', '.join(missing_cols)}. Your CSV must include `start_s` and `transcript`.")
    st.stop()

if len(raw_df) == 0:
    st.error("Uploaded CSV has 0 rows.")
    st.stop()

raw_df["start_s"] = pd.to_numeric(raw_df["start_s"], errors="coerce")
if raw_df["start_s"].isna().all():
    st.error("Column `start_s` contains no valid numeric timestamps.")
    st.stop()

result_df = predict_episode(raw_df, model_bundle)
st.success(f"Completed inference for {len(result_df)} clips.")

# 1. Predicted Emotions Table + CSV Download
st.subheader("1. Predicted Emotions per Clip")
display_cols = [c for c in ["segment_id", "speaker", "start_s", "minute", "transcript", "predicted_emotion", "confidence"] if c in result_df.columns]
st.dataframe(result_df[display_cols], use_container_width=True, height=320)

csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    label="Download Predictions CSV",
    data=csv_bytes,
    file_name="predicted_emotions.csv",
    mime="text/csv",
)

# 2. 5-Minute Bin Emotion Trends Graph
col1, col2 = st.columns(2)
with col1:
    st.subheader("2. Emotion Share Trends (5-Minute Bins)")
    bin_counts = result_df.groupby(["time_bin_5m", "predicted_emotion"]).size().unstack(fill_value=0)
    bin_shares = bin_counts.div(bin_counts.sum(axis=1), axis=0)
    bin_shares.index = bin_shares.index * 5
    fig1, ax1 = plt.subplots(figsize=(7, 4.5))
    bin_shares.plot(kind="line", marker="o", ax=ax1)
    ax1.set_xlabel("Minutes from Start (5-min bins)")
    ax1.set_ylabel("Emotion Share")
    ax1.set_ylim(0, 1.05)
    ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig1)

# 3. Per-Clip Emotion Timeline
with col2:
    st.subheader("3. Per-Clip Emotion Timeline")
    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    emotions_present = sorted(result_df["predicted_emotion"].unique().tolist())
    emo_to_y = {e: idx for idx, e in enumerate(emotions_present)}
    y_vals = result_df["predicted_emotion"].map(emo_to_y)
    ax2.scatter(result_df["minute"], y_vals, c=y_vals, cmap="tab20", s=28, alpha=0.85)
    ax2.set_yticks(range(len(emotions_present)))
    ax2.set_yticklabels(emotions_present)
    ax2.set_xlabel("Time in Episode (minutes)")
    ax2.set_title("Clip-by-Clip Emotion Progression")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    st.pyplot(fig2)
