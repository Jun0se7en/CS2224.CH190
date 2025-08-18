import faiss
import os
import numpy as np
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from typing import Tuple, Dict
from collections import Counter

def evaluate_retrieval(
    index: faiss.Index,
    gallery_labels: np.ndarray,
    query_vecs: np.ndarray,
    query_labels: np.ndarray,
    k: int = 10,
    batch_size: int = 256,
    top: int = 0,                 # None/0 ⇒ search toàn bộ để tính mAP chuẩn
    exclude_self: bool = True,    # loại chính query nếu nó nằm trong gallery
    recall_mode: str = "ratio",   # "ratio" hoặc "hit-any"
    no_relevant_policy: str = "skip", # "skip", "zero", "one"
) -> Dict[str, float]:
    """
    Evaluate retrieval system:
      - Precision@K = TP / K
      - Recall@K:
          * "ratio"   : TP / |relevant|
          * "hit-any" : 1 nếu có ≥ 1 ảnh đúng trong top-K, else 0
      - mAP = mean(AP), AP tính dựa trên toàn bộ ranking.
      - F1@K = 2PR / (P+R).
    """
    assert recall_mode in ("ratio", "hit-any")
    assert no_relevant_policy in ("skip", "zero", "one")

    gallery_labels = np.asarray(gallery_labels)
    query_labels   = np.asarray(query_labels)

    N = index.ntotal
    Q = len(query_vecs)

    # Nếu top = 0/None thì lấy full
    top = (N if (top is None or top == 0) else min(int(top), N))
    shift = 1 if exclude_self else 0
    search_k = min(top + shift, N)

    class_freq = Counter(gallery_labels.tolist())

    sum_P, sum_R, sum_AP = 0.0, 0.0, 0.0
    valid_queries = 0

    for s in tqdm(range(0, Q, batch_size), desc="Evaluating query features"):
        e = min(s + batch_size, Q)
        q_batch = query_vecs[s:e].astype(np.float32, copy=False)

        _, I = index.search(q_batch, search_k)   # (b, search_k)

        for i in range(e - s):
            row = I[i]
            if exclude_self and row[0] == (s + i):
                row = row[1:]
            else:
                row = row[:search_k]

            q_label = query_labels[s + i]
            retrieved_lbl = gallery_labels[row]

            # số relevant trong gallery
            num_rel_total = class_freq.get(q_label, 0)
            if exclude_self and (s+i) < N and gallery_labels[s+i] == q_label:
                num_rel = max(0, num_rel_total - 1)
            else:
                num_rel = num_rel_total

            # Precision@K
            tp_k = int((retrieved_lbl[:k] == q_label).sum())
            sum_P += tp_k / float(k)

            # Recall@K
            if num_rel > 0:
                if recall_mode == "ratio":
                    Rk_query = tp_k / float(num_rel)
                else:  # hit-any
                    Rk_query = 1.0 if tp_k > 0 else 0.0
                sum_R += Rk_query
                valid_queries += 1
            else:
                if no_relevant_policy == "skip":
                    pass
                elif no_relevant_policy == "zero":
                    sum_R += 0.0
                    valid_queries += 1
                elif no_relevant_policy == "one":
                    sum_R += 1.0
                    valid_queries += 1

            # AP
            correct_full = (retrieved_lbl == q_label).astype(np.int32)
            rel_count = correct_full.sum()
            if rel_count > 0:
                prec_cum = np.cumsum(correct_full) / (np.arange(len(correct_full)) + 1)
                AP = (prec_cum * correct_full).sum() / rel_count
                sum_AP += AP
            else:
                if no_relevant_policy == "skip":
                    pass
                else:
                    sum_AP += 0.0

    Q_eff = valid_queries if no_relevant_policy == "skip" else Q
    mAP = sum_AP / (Q_eff if Q_eff > 0 else 1)
    Pk  = sum_P / Q
    Rk  = sum_R / (Q_eff if Q_eff > 0 else 1)
    F1k = 2 * Pk * Rk / (Pk + Rk + 1e-12)

    return {"mAP": mAP, f"P@{k}": Pk, f"R@{k}": Rk, f"F1@{k}": F1k}

# ----------------------------------------------------------------------
# 3. VÍ DỤ SỬ DỤNG
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # đường dẫn tùy chỉnh
    K      = [1, 10, 100, 1000]
    query_df = pd.read_csv("./test.csv")
    
    index = faiss.read_index("database.index")
    g_lbl = np.load("./train_labels.npy")
    # q_feat = []
    # q_lbl = []
    # for i in tqdm(os.listdir("./test_features/"), desc="Loading query features"):
    #     if i.endswith(".npy"):
    #         feature = np.load(os.path.join("./test_features/", i))
    #         feature = feature.astype(np.float32)
    #         q_feat.append(feature)
    #         q_lbl.append(i.split(".")[0].split("_")[-1])
    # q_feat = np.array(q_feat)
    # q_lbl = np.array(q_lbl)
    q_feat = np.load("test_features.npy")
    q_lbl = np.load("test_labels.npy")
    
    # results = {
    #     "mAP": [],
    #     "P@k": [],
    #     "R@k": [],
    #     "F1@k": [],
    # }
    for k in K:
        print(f"----------------------------TOP-{k}----------------------------")
        metrics = evaluate_retrieval(index, g_lbl, q_feat, q_lbl, k=k, recall_mode="hit-any", exclude_self=True)
        print("Hit-any")
        for k_, v in metrics.items():
            print(f"{k_:6s}: {v:.4f}")
        # metrics = evaluate_retrieval(index, g_lbl, q_feat, q_lbl, k=k, recall_mode="ratio", exclude_self=True)
        # print("Ratio")
        # for k_, v in metrics.items():
        #     print(f"{k_:6s}: {v:.4f}")
        print("----------------------------------------------------------------")