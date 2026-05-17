import json
import os

# =====================
# 配置
# =====================
INPUT_DIR = r"**************"
OUTPUT_PATH = r"***********************"

# 要合并的文件列表（按顺序）
batch_files = [
    "genealogy_records1.json",
    "genealogy_records2.json",
    "genealogy_records3.json",
    "genealogy_records4.json",
    "genealogy_records5.json",
    "genealogy_records6.json",
    "genealogy_records7.json",
]

# =====================
# 合并
# =====================
all_records = []

for file_name in batch_files:
    file_path = os.path.join(INPUT_DIR, file_name)
    
    if not os.path.exists(file_path):
        print(f"⚠️ 文件不存在，跳过: {file_name}")
        continue
    
    with open(file_path, 'r', encoding='utf-8') as f:
        records = json.load(f)
        all_records.extend(records)
        print(f"✅ 已合并: {file_name} ({len(records)} 条记录)")

# 保存合并后的文件
with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
    json.dump(all_records, f, ensure_ascii=False, indent=2)

print(f"\n📦 合并完成！共 {len(all_records)} 条记录")
print(f"📁 保存到: {OUTPUT_PATH}")