import os
import numpy as np
import csv
import pandas as pd

DATASET = "./Stanford_Online_Products/"

check_sum = 0

check_sum += len(os.listdir(os.path.join(DATASET, "bicycle_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "cabinet_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "chair_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "coffee_maker_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "fan_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "kettle_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "lamp_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "mug_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "sofa_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "stapler_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "table_final")))
check_sum += len(os.listdir(os.path.join(DATASET, "toaster_final")))

print("Total number of images:", check_sum)

categories = [
    "bicycle_final", "cabinet_final", "chair_final", "coffee_maker_final",
    "fan_final", "kettle_final", "lamp_final", "mug_final",
    "sofa_final", "stapler_final", "table_final", "toaster_final"
]

count = 0
for category in categories:
    with open(os.path.join(DATASET, f"{category}.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")  # bỏ ký tự xuống dòng cuối
            count += 1               # hoặc xử lý line ở đây

print(count, "lines in the text files")

train_set = {
    "image_id": [],
    "class_id": [],
    "super_class_id": [],
    "path": [],
}

test_set = {
    "image_id": [],
    "class_id": [],
    "super_class_id": [],
    "path": [],
}

count = 0
with open(os.path.join(DATASET, "Ebay_train.txt"), "r") as f:
    for line in f:
        line = line.rstrip("\n")
        if count != 0:
            parts = line.split(" ")
            train_set["image_id"].append(parts[0])
            train_set["class_id"].append(int(parts[1]))
            train_set["super_class_id"].append(int(parts[2]))
            train_set["path"].append(os.path.join(DATASET, parts[3]))
        count += 1
print(count, "lines in Ebay_train.txt")

count = 0
with open(os.path.join(DATASET, "Ebay_test.txt"), "r") as f:
    for line in f:
        line = line.rstrip("\n")
        if count != 0:
            parts = line.split(" ")
            test_set["image_id"].append(parts[0])
            test_set["class_id"].append(int(parts[1]))
            test_set["super_class_id"].append(int(parts[2]))
            test_set["path"].append(os.path.join(DATASET, parts[3]))
        count += 1
print(count, "lines in Ebay_test.txt")

train_df = pd.DataFrame(train_set)
test_df = pd.DataFrame(test_set)
print(train_df.shape[0] + test_df.shape[0], "total images in train and test sets")
train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)
