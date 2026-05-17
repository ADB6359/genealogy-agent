"""
族谱智能问答系统 - Flask 网页版
不修改原有 genealogy_agent.py，直接复用 GenealogyBot 类
"""
import os
import sys

# 添加项目路径
sys.path.insert(0, r"D:\genealogy_rag")

# 强制使用本地缓存，不联网验证
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

from flask import Flask, render_template, request, jsonify
from genealogy_rag.genealogy_react_agent import GenealogyBot
import threading
import time

app = Flask(__name__)

# 全局变量存储机器人实例
bot_instance = None
init_error = None

def init_bot():
    """初始化机器人（耗时操作在线程中执行）"""
    global bot_instance, init_error
    try:
        print("[INFO] 正在初始化族谱问答机器人...")
        bot_instance = GenealogyBot(config_path="config.py")
        bot_instance.load_data(r"D:\genealogy_rag\族谱数据识别后\genealogy_records_all.json")
        print("[INFO] 机器人初始化完成!")
    except Exception as e:
        init_error = str(e)
        print(f"[ERROR] 机器人初始化失败: {e}")

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/api/status')
def status():
    """检查服务状态"""
    global bot_instance, init_error
    if init_error:
        return jsonify({"status": "error", "message": init_error})
    elif bot_instance is None:
        return jsonify({"status": "loading", "message": "正在初始化..."})
    else:
        return jsonify({"status": "ready", "message": "服务就绪"})

@app.route('/api/ask', methods=['POST'])
def ask():
    """处理问答请求"""
    global bot_instance, init_error

    if init_error:
        return jsonify({"error": f"服务初始化失败: {init_error}"}), 500
    if bot_instance is None:
        return jsonify({"error": "服务正在初始化中，请稍后再试..."}), 503

    data = request.get_json()
    query = data.get('query', '').strip()

    if not query:
        return jsonify({"error": "问题不能为空"}), 400

    try:
        answer = bot_instance.ask(query)
        return jsonify({
            "answer": answer,
            "query": query
        })
    except Exception as e:
        return jsonify({"error": f"处理失败: {str(e)}"}), 500

if __name__ == '__main__':
    # 启动时在后台线程初始化机器人
    init_thread = threading.Thread(target=init_bot, daemon=True)
    init_thread.start()

    # 启动 Flask 服务
    print("=" * 50)
    print("族谱智能问答系统 - 网页版")
    print("=" * 50)
    print("请在浏览器中打开: http://127.0.0.1:5000")
    print("按 Ctrl+C 停止服务")
    print("=" * 50)

    app.run(host='0.0.0.0', port=5000, debug=False)
