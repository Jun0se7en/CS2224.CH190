import streamlit as st
import numpy as np
import faiss, torch, open_clip
from PIL import Image
from pathlib import Path
import pandas as pd

# ----------------------- CONFIG -----------------------------------------

RRF_K0_DEFAULT = 60  # hằng số khuyến nghị cho RRF

# ------------------------------------------------------------------------

@st.cache_resource(show_spinner="🔄 Đang nạp FAISS index & CLIP…")
def load_resources():
    DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
    MODEL_TAG    = ("ViT-B-32", "openai")

    # CLIP model + preprocess + tokenizer
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_TAG[0], pretrained=MODEL_TAG[1]
    )
    model = model.eval().to(DEVICE)
    tokenizer = open_clip.get_tokenizer(MODEL_TAG[0])

    # FAISS index + gallery paths
    index = faiss.read_index("./database.index")
    gallery_df = pd.read_csv("./train.csv")
    g_paths = np.array(gallery_df["path"])

    return model, preprocess, tokenizer, index, g_paths


@torch.no_grad()
def encode_image(img: Image.Image, model, preprocess) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tensor = preprocess(img).unsqueeze(0).to(device)
    feat = model.encode_image(tensor).float()
    feat /= feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()  # (1, d)


@torch.no_grad()
def encode_text(prompts: list[str], model, tokenizer) -> np.ndarray:
    """
    Nhiều prompt -> trung bình (ensemble prompt).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    toks = tokenizer(prompts).to(device)
    z = model.encode_text(toks).float()
    z /= z.norm(dim=-1, keepdim=True)
    z = z.mean(dim=0, keepdim=True)              # (1, d) mean-ensemble
    z /= z.norm(dim=-1, keepdim=True)
    return z.cpu().numpy()


def search_index(index, q_vec: np.ndarray, top_k: int):
    """
    Tìm kiếm FAISS. q_vec shape (1, d), đã L2-norm.
    """
    D, I = index.search(q_vec.astype(np.float32, copy=False), top_k)
    return D[0], I[0]


def rrf_fusion(index, z_img: np.ndarray, z_txt: np.ndarray, top_k: int, top_m: int, k0: int = RRF_K0_DEFAULT):
    """
    Late fusion: chạy 2 truy vấn độc lập rồi hợp nhất bằng RRF.
    Trả về (scores_sorted, idx_sorted) đã cắt còn top_k.
    """
    # đảm bảo top_m >= top_k để fusion có đủ ứng viên
    top_m = max(top_m, top_k)

    _, idx_img = search_index(index, z_img, top_m)
    _, idx_txt = search_index(index, z_txt, top_m)

    ranks_img = {idx: r for r, idx in enumerate(idx_img, start=1)}
    ranks_txt = {idx: r for r, idx in enumerate(idx_txt, start=1)}

    # tập ứng viên = hợp hai danh sách
    candidates = set(idx_img.tolist()) | set(idx_txt.tolist())

    scores = {}
    for d in candidates:
        s = 0.0
        if d in ranks_img:
            s += 1.0 / (k0 + ranks_img[d])
        if d in ranks_txt:
            s += 1.0 / (k0 + ranks_txt[d])
        scores[d] = s

    # sắp xếp theo điểm RRF giảm dần
    sorted_idx = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
    sorted_scores = np.array([scores[i] for i in sorted_idx], dtype=np.float32)
    return sorted_scores, np.array(sorted_idx, dtype=np.int64)


# ----------------------- UI ---------------------------------------------
st.set_page_config(page_title="Image Retrieval Demo", layout="wide")
st.title("🔍 Multimodal Image Retrieval (CLIP)")

model, preprocess, tokenizer, index, g_paths = load_resources()

# Query uploader + options
col_query, col_opts = st.columns([2, 1])
with col_query:
    uploaded = st.file_uploader("📤 Tải ảnh truy vấn", type=["jpg", "jpeg", "png"])
with col_opts:
    top_k = st.slider("Top-K kết quả", 1, 100, 10, 1)

# Text query
with st.expander("📝 Text description (tùy chọn)"):
    text_query = st.text_input(
        "Mô tả (có thể nhập nhiều prompt, ngăn cách bằng dấu ';')",
        value="",
        help="Ví dụ: 'a product photo of black running shoes; front view; studio background'"
    )
    fusion_mode = st.selectbox("Fusion mode", ["Early (α-blend)", "Late (RRF)"])
    alpha = st.slider("α (ảnh ↔ text) [Early only]", 0.0, 1.0, 0.5, 0.05)
    top_m_rrf = st.slider("Top-M (ứng viên) [RRF only]", 50, 1000, 200, 50)
    k0_rrf = st.slider("k0 (RRF)", 10, 200, RRF_K0_DEFAULT, 10)

st.markdown("---")

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Ảnh truy vấn", use_column_width=True)

    # Encode image
    z_img = encode_image(img, model, preprocess)  # (1, d)

    # Nếu có text, encode và kết hợp theo mode
    has_text = (len(text_query.strip()) > 0)
    if has_text:
        prompts = [p.strip() for p in text_query.split(";") if p.strip()]
        z_txt = encode_text(prompts, model, tokenizer)  # (1, d)
    else:
        z_txt = None

    # Tạo truy vấn cuối cùng
    if has_text and fusion_mode.startswith("Early"):
        # Early fusion: q = norm( α*z_img + (1-α)*z_txt )
        q = alpha * z_img + (1.0 - alpha) * z_txt
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        sims, idxs = search_index(index, q, top_k)
        scores_shown = sims
    elif has_text and fusion_mode.startswith("Late"):
        # Late fusion: RRF
        scores_shown, idxs = rrf_fusion(index, z_img, z_txt, top_k=top_k, top_m=top_m_rrf, k0=k0_rrf)
    else:
        # Chỉ ảnh
        sims, idxs = search_index(index, z_img, top_k)
        scores_shown = sims

    # Hiển thị kết quả
    st.subheader(f"Kết quả Top-{top_k}")
    cols = st.columns(min(top_k, 6))
    for rank, (idx, sc) in enumerate(zip(idxs, scores_shown), 1):
        path = Path(g_paths[idx])
        try:
            thumb = Image.open(path).convert("RGB")
        except Exception:
            thumb = Image.new("RGB", (224, 224), (200, 200, 200))
        with cols[(rank-1) % len(cols)]:
            st.image(thumb, use_column_width=True, caption=f"#{rank}  |  score={sc:.3f}")

# ----------------------- FOOTER -----------------------------------------
st.caption(
    f"⚙️ Model: ViT-B-32–openai | Index: database.index "
    f"({index.ntotal:,} vectors) | Fusion: {fusion_mode} "
    + (f"α={alpha:.2f}" if fusion_mode.startswith("Early") else f"RRF k0={k0_rrf}, M={top_m_rrf}")
)
