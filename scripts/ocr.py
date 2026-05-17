import base64
import os
import json
import requests
from bs4 import BeautifulSoup

# =====================
# API 配置
# =====================
API_URL = "https://xen8pcxac7o56dyf.aistudio-app.com/layout-parsing"
TOKEN = "********************"

PDF_PATH = r"*************"
OUTPUT_DIR = r"************"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================
# 调用 API 识别 PDF
# =====================
def parse_pdf_with_api(pdf_path):
    print(f"读取文件: {pdf_path}")
    
    with open(pdf_path, "rb") as file:
        file_bytes = file.read()
        file_data = base64.b64encode(file_bytes).decode("ascii")
    
    headers = {
        "Authorization": f"token {TOKEN}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "file": file_data,
        "fileType": 0,  # 0: PDF, 1: 图片
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "useTextlineOrientation": False,
        "useChartRecognition": False,
    }
    
    print("正在调用 API 进行识别...")
    response = requests.post(API_URL, json=payload, headers=headers)
    
    print(f"响应状态码: {response.status_code}")
    assert response.status_code == 200, f"API 调用失败: {response.status_code}"
    
    result = response.json()["result"]
    print(f"识别完成！共 {len(result['layoutParsingResults'])} 页")
    
    return result

# =====================
# 从 HTML 中提取表格
# =====================
def extract_tables_from_html(html_content):
    """从 HTML 内容中提取所有表格"""
    soup = BeautifulSoup(html_content, 'html.parser')
    tables = soup.find_all('table')
    
    result_tables = []
    for table in tables:
        # 解析表格为二维列表
        rows_data = []
        for tr in table.find_all('tr'):
            row = []
            for cell in tr.find_all(['td', 'th']):
                text = cell.get_text(strip=True)
                row.append(text)
            if row:  # 只添加非空行
                rows_data.append(row)
        if rows_data:
            result_tables.append(rows_data)
    
    return result_tables

# =====================
# 识别表头并生成族谱记录
# =====================
def generate_records_from_table(rows):
    """从表格行生成族谱记录"""
    if len(rows) < 2:
        return []
    
    # 第一行作为表头，识别列索引
    header = rows[0]
    col_index = identify_columns(header)
    
    records = []
    
    # 从第二行开始提取数据
    for row_idx, row in enumerate(rows[1:], 2):
        # 补齐列数
        while len(row) < 5:
            row.append("")
        
        # 提取各列数据
        great_grandfather = row[col_index.get('great_grandfather', 0)] if col_index.get('great_grandfather', 0) < len(row) else ""
        grandfather = row[col_index.get('grandfather', 1)] if col_index.get('grandfather', 1) < len(row) else ""
        father = row[col_index.get('father', 2)] if col_index.get('father', 2) < len(row) else ""
        person = row[col_index.get('person', 3)] if col_index.get('person', 3) < len(row) else ""
        bio = row[col_index.get('bio', 4)] if col_index.get('bio', 4) < len(row) else ""
        
        # 跳过本人为空的记录
        if not person or not person.strip():
            continue
        
        records.append({
            'great_grandfather': great_grandfather,
            'grandfather': grandfather,
            'father': father,
            'person': person,
            'bio': bio,
            'row': row_idx
        })
    
    return records

def identify_columns(header):
    """识别表头对应的列索引"""
    mapping = {}
    
    keywords = {
        'great_grandfather': ['曾祖', '曾祖父', '高祖', '曾祖名'],
        'grandfather': ['祖父', '祖父名', '爷爷'],
        'father': ['父亲', '父', '父亲名', '爸爸'],
        'person': ['本人', '姓名', '名', '名字', '人名'],
        'bio': ['行传', '简介', '生平', '事迹', '备注']
    }
    
    for idx, cell in enumerate(header):
        for role, kws in keywords.items():
            for kw in kws:
                if kw in cell:
                    mapping[role] = idx
                    break
            if role in mapping:
                break
    
    # 如果没有识别到表头，使用默认顺序
    if not mapping:
        mapping = {
            'great_grandfather': 0,
            'grandfather': 1,
            'father': 2,
            'person': 3,
            'bio': 4
        }
    
    return mapping

# =====================
# 生成自然语言文本
# =====================
def generate_natural_language(record):
    bio = record['bio'] if record['bio'] else '无'
    return f"{record['person']}的曾祖是{record['great_grandfather']}，祖父是{record['grandfather']}，父亲是{record['father']}。行传：{record['person']}是{bio}"

# =====================
# 保存结果
# =====================
def save_results(all_records, raw_html_list):
    """保存识别结果"""
    
    # 1. 保存 JSON
    json_path = os.path.join(OUTPUT_DIR, "genealogy_records1.json")
    output_data = []
    for r in all_records:
        output_data.append({
            'text': generate_natural_language(r),
            'metadata': {
                'page': r.get('page', 0),
                'row': r.get('row', 0),
                '曾祖': r['great_grandfather'],
                '祖父': r['grandfather'],
                '父亲': r['father'],
                '本人': r['person'],
                '行传': r['bio']
            }
        })
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"JSON 已保存: {json_path}")
    
    # 2. 保存纯文本
    txt_path = os.path.join(OUTPUT_DIR, "genealogy_records1.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        for r in all_records:
            f.write(generate_natural_language(r) + "\n")
    print(f"文本已保存: {txt_path}")
    
    # 3. 保存原始 HTML（便于调试）
    html_path = os.path.join(OUTPUT_DIR, "raw_html1.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        for page_num, html in raw_html_list:
            f.write(f"\n{'='*60}\n")
            f.write(f"第 {page_num} 页\n")
            f.write(f"{'='*60}\n\n")
            f.write(html)
            f.write("\n\n")
    print(f"原始 HTML 已保存: {html_path}")

# =====================
# 主流程
# =====================
def main():
    print("=" * 60)
    print("PaddleOCR-VL 族谱表格识别")
    print("=" * 60)
    
    # 1. 调用 API 识别 PDF
    result = parse_pdf_with_api(PDF_PATH)
    
    # 2. 解析每页的结果
    all_records = []
    raw_html_list = []
    
    for i, page_result in enumerate(result["layoutParsingResults"]):
        page_num = i + 1
        print(f"\n处理第 {page_num} 页...")
        
        # 获取 HTML 内容（API 返回的是 HTML 格式）
        html_content = page_result["markdown"]["text"]
        raw_html_list.append((page_num, html_content))
        
        # 打印前500字符用于调试
        print(f"  HTML 预览: {html_content[:200]}...")
        
        # 提取表格
        tables = extract_tables_from_html(html_content)
        
        if not tables:
            print(f"  未检测到表格")
            continue
        
        print(f"  检测到 {len(tables)} 个表格")
        
        for table_idx, table_rows in enumerate(tables):
            print(f"    表格 {table_idx + 1}: {len(table_rows)} 行 x {len(table_rows[0]) if table_rows else 0} 列")
            
            # 打印表头
            if table_rows:
                print(f"    表头: {table_rows[0]}")
            
            # 生成族谱记录
            records = generate_records_from_table(table_rows)
            
            # 添加页码信息
            for r in records:
                r['page'] = page_num
            
            all_records.extend(records)
            print(f"    生成 {len(records)} 条记录")
    
    # 3. 保存结果
    print("\n" + "=" * 60)
    if all_records:
        save_results(all_records, raw_html_list)
        print(f"\n✅ 识别完成！共 {len(all_records)} 条记录")
        
        # 打印前5条预览
        print("\n前5条记录预览：")
        for i, r in enumerate(all_records[:5], 1):
            text = generate_natural_language(r)
            print(f"{i}. {text}")
    else:
        print("\n❌ 未识别到任何族谱记录")
        print("请查看 raw_html.html 文件分析问题")

if __name__ == "__main__":
    main()