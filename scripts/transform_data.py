"""
将 genealogy_records_all.json 从自然语言格式转换为结构化键值对格式。

改前:
  "奠君的曾祖是正明，祖父是乾丰，父亲是坤兴。行传：坤兴【P41】之子..."

改后:
  "本人: 奠君 | 父亲: 坤兴 | 祖父: 乾丰 | 曾祖: 正明 | 配偶: 雷志琼 | 子女: 宇婷 | 行传: 坤兴【P41】之子..."
"""
import json
import re
import os


INPUT_PATH = r"D:\genealogy_rag\族谱数据识别后\genealogy_records_all.json"
OUTPUT_PATH = r"D:\genealogy_rag\族谱数据识别后\genealogy_records_all_structured.json"


def extract_spouse(bio: str) -> str:
    """从行传中提取配偶姓名"""
    spouses = []
    for m in re.finditer(r'妻([^，。,\d]{2,15})', bio):
        name = m.group(1).strip()
        if name and '妻' not in name:
            spouses.append(name)
    return '、'.join(spouses)


def extract_children(bio: str) -> str:
    """从行传中提取子女姓名"""
    children = []
    # 生X子：XX、XX
    for m in re.finditer(r'生(?:\d+|[一二三四五六七八九]+)子[：:，、\s]*([^。]+)', bio):
        children.append(m.group(1).strip())
    # 生X女：XX
    for m in re.finditer(r'生(?:\d+|[一二三四五六七八九]+)女[：:，、\s]*([^。]+)', bio):
        children.append('女: ' + m.group(1).strip())
    return '；'.join(children)


def clean_name(name: str) -> str:
    """清理人名中的【P41】等页码标记"""
    return re.sub(r'【[^】]*】', '', name).strip()


def build_structured_text(meta: dict) -> str:
    """用 metadata 构建结构化 text 字段"""
    person = meta.get('本人', '') or ''
    father = meta.get('父亲', '') or ''
    grandfather = meta.get('祖父', '') or ''
    great_gf = meta.get('曾祖', '') or ''
    bio = meta.get('行传', '') or ''

    spouse = extract_spouse(bio)
    children = extract_children(bio)

    parts = []
    if person:
        parts.append(f"本人: {person}")
    if father:
        parts.append(f"父亲: {father}")
    if grandfather:
        parts.append(f"祖父: {grandfather}")
    if great_gf:
        parts.append(f"曾祖: {great_gf}")
    if spouse:
        parts.append(f"配偶: {spouse}")
    if children:
        parts.append(f"子女: {children}")
    parts.append(f"行传: {bio}")

    return ' | '.join(parts)


def main():
    print(f"读取: {INPUT_PATH}")
    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"共 {len(data)} 条记录")

    transformed = []
    for i, item in enumerate(data):
        new_text = build_structured_text(item['metadata'])
        transformed.append({
            'text': new_text,
            'metadata': item['metadata']  # metadata 保持不变
        })
        if (i + 1) % 1000 == 0:
            print(f"  已处理 {i + 1}/{len(data)}...")

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(transformed, f, ensure_ascii=False, indent=2)

    print(f"完成 → {OUTPUT_PATH}")

    # 打印几条对比
    print("\n=== 改前改后对比（前3条）===")
    for i in range(min(3, len(data))):
        print(f"\n--- 记录 {i+1} ---")
        print(f"改前: {data[i]['text'][:120]}...")
        print(f"改后: {transformed[i]['text'][:200]}...")


if __name__ == '__main__':
    main()
