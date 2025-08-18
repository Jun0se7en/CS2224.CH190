from tqdm import tqdm
import os
import pandas as pd
import numpy as np
import csv
import faiss
import torch
import open_clip
from PIL import Image
from pathlib import Path

# 1) Khởi tạo (chỉ chạy 1 lần ở đầu chương trình) ------------------------------
def load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    model = model.eval().to(device)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return model, preprocess, tokenizer, device

TEMPLATES = [
    "a product photo of {}",
    "a studio shot of {}",
    "a close-up photo of {}",
    "a high quality product image of {}"
]

@torch.no_grad()
def encode_image(img_path: str, model, preprocess, device) -> np.ndarray:
    img = Image.open(img_path).convert("RGB") if isinstance(img_path, str) else img_path
    t = preprocess(img).unsqueeze(0).to(device)
    z = model.encode_image(t).float()
    z /= z.norm(dim=-1, keepdim=True)
    return z.squeeze(0).cpu().numpy()   # (512,)

@torch.no_grad()
def encode_text(prompts: list[str], model, tokenizer, device) -> np.ndarray:
    toks = tokenizer(prompts).to(device)
    zt = model.encode_text(toks).float()
    zt /= zt.norm(dim=-1, keepdim=True)
    zt = zt.mean(dim=0, keepdim=True)   # ensemble nhiều prompt
    zt /= zt.norm(dim=-1, keepdim=True)
    return zt.squeeze(0).cpu().numpy()  # (512,)

def fuse_img_text(z_img: np.ndarray, z_txt: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    q = alpha * z_img + (1.0 - alpha) * z_txt
    q = q / (np.linalg.norm(q) + 1e-12)
    return q.astype(np.float32)

def make_prompts_from_label(label_text: str) -> list[str]:
    label_text = label_text.strip()
    return [tpl.format(label_text) for tpl in TEMPLATES]

if __name__ == "__main__":
    # 2) Tải mô hình CLIP
    model, preprocess, tokenizer, device = load_clip()
    database_df = pd.read_csv("./train.csv")
    target_dir = Path(r"./train_features/")
    target_dir.mkdir(parents=True, exist_ok=True)
    ### Database Indexing with FAISS ###
    train_labels = []
    train_features = []
    # cache text-embed theo class_name (tiết kiệm thời gian)
    txt_cache: dict[str, np.ndarray] = {}
    for i, img_path in tqdm(enumerate(database_df["path"]), total=len(database_df), desc="Processing database images"):
        # 3) Trích đặc trưng ảnh
        image_feature = encode_image(img_path, model, preprocess, device)
        
        raw_label = img_path.split('/')[2]
        label = ""
        for tmp in raw_label.split('_')[:-1]:
            if label == "":
                label += tmp
            else:
                label += " " + tmp
        
        if label not in txt_cache:
            prompts = make_prompts_from_label(label)
            txt_cache[label] = encode_text(prompts, model, tokenizer, device)
        
        text_feature = txt_cache[label]

        feature = fuse_img_text(image_feature, text_feature, alpha=0.5)

        # 4) Lưu vào file .npy
        save_dir = os.path.join(target_dir, img_path.split("/")[-1].split(".")[0] + f"_{database_df['super_class_id'][i]}.npy")
        np.save(save_dir, feature)
        train_labels.append(database_df["super_class_id"][i])
        train_features.append(feature)
    
    train_features = np.array(train_features)
    train_labels = np.array(train_labels)
    
    d = train_features.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(train_features)                # N vectors
    faiss.write_index(index, "database.index")
    print("Đã lưu index → database.index ✅")
    # Lưu nhãn vào file
    np.save("train_labels.npy", train_labels)
    print("Đã lưu nhãn → train_labels.npy ✅")
    np.save("train_features.npy", train_features)
    print("Đã lưu đặc trưng → train_features.npy ✅")
    
    test_labels = []
    test_features = []
    
    test_df = pd.read_csv("./test.csv")
    target_dir = Path(r"./test_features/")
    target_dir.mkdir(parents=True, exist_ok=True)
    for i, img_path in tqdm(enumerate(test_df["path"]), total=len(test_df), desc="Processing query images"):
        # 3) Trích đặc trưng ảnh
        image_feature = encode_image(img_path, model, preprocess, device)
        
        raw_label = img_path.split('/')[2]
        label = ""
        for tmp in raw_label.split('_')[:-1]:
            if label == "":
                label += tmp
            else:
                label += " " + tmp
        
        if label not in txt_cache:
            prompts = make_prompts_from_label(label)
            txt_cache[label] = encode_text(prompts, model, tokenizer, device)
        
        text_feature = txt_cache[label]

        feature = fuse_img_text(image_feature, text_feature, alpha=0.5)
        
        # 4) Lưu vào file .npy
        save_dir = os.path.join(target_dir, img_path.split("/")[-1].split(".")[0] + f"_{test_df['super_class_id'][i]}.npy")
        np.save(save_dir, feature)
        
        test_labels.append(test_df["super_class_id"][i])
        test_features.append(feature)
    
    test_labels = np.array(test_labels)
    test_features = np.array(test_features)
    np.save("test_labels.npy", test_labels)
    print("Đã lưu nhãn → test_labels.npy ✅")
    np.save("test_features.npy", test_features)
    print("Đã lưu đặc trưng → test_features.npy ✅")

    