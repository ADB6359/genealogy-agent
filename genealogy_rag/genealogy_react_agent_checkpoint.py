"""
LangGraph Checkpointing 记忆管理方案

核心思想：利用 LangGraph 内置的 checkpointer 机制，自动持久化 State。
每次 invoke 时，LangGraph 会自动加载该 thread 的历史 state，执行完后存回去。

学习要点：
1. checkpointer 是什么——LangGraph 的状态持久化层
2. thread_id 的作用——标识一个会话，不同用户的对话互不干扰
3. State 自动持久化——不需要手动管理 history，LangGraph 帮你存
4. 需要注意的问题——scratchpad 等检索状态不应该跨轮保留，需要手动清理

和方案1（手动管理 history）的区别：
- 方案1：自己存 chat_history list，手动注入 prompt
- 方案2：LangGraph 自动存整个 State，通过 thread_id 恢复

适用场景：需要跨轮保留复杂状态的场景，比如多步任务、中断恢复等。
"""

import json
import operator
import os
import re
from typing import Optional, Annotated, Literal
from pathlib import Path

os.environ["HF_HOME"] = "D:/genealogy_rag/hf_cache"

from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from langgraph.graph import StateGraph, END

# ---- 新增：导入 checkpointer ----
# MemorySaver 是内存版 checkpointer，适合学习和测试
# 生产环境可以用 SqliteSaver（持久化到文件）或 PostgresSaver
from langgraph.checkpoint.memory import MemorySaver

from genealogy_rag.retriever import HybridRetriever


# ==============================
# State 定义（新增 chat_history 字段）
# ==============================

class AgentState(TypedDict):
    question: str
    scratchpad: Annotated[list[str], operator.add]
    visited_queries: Annotated[list[str], operator.add]
    last_thought: str
    iteration: int
    # ---- 新增：对话历史直接放在 State 里 ----
    # LangGraph 会自动持久化整个 State，包括这个字段
    # 格式：[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    chat_history: list[dict]


# ==============================
# GenealogyBot（LangGraph Checkpointing 版）
# ==============================

class GenealogyBotCheckpoint:
    """使用 LangGraph Checkpointing 管理对话历史的族谱智能体"""

    MAX_ITERATIONS = 8
    MAX_SCRATCHPAD = 5
    MAX_HISTORY_TURNS = 5

    def __init__(self, config_path: str = "config.py"):
        self.llm = self._load_llm(config_path)
        self.retriever: Optional[HybridRetriever] = None
        self.graph = None

        # ---- 新增：checkpointer ----
        # MemorySaver 把 state 存在内存中，进程重启后丢失
        # 如果需要持久化，可以用 SqliteSaver.from_conn_string("checkpoints.db")
        self.checkpointer = MemorySaver()

        # ---- 新增：当前会话的 thread_id ----
        # 不同用户/会话用不同的 thread_id，彼此隔离
        self.thread_id = "default"

    def _load_llm(self, config_path: str) -> ChatOpenAI:
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("config", config_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"无法在路径 {config_path} 找到配置文件")
            config_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(config_module)
            return ChatOpenAI(
                model=getattr(config_module, 'MODEL_NAME', 'gpt-3.5-turbo'),
                temperature=0,
                openai_api_key=getattr(config_module, 'LLM_API_KEY'),
                openai_api_base=getattr(config_module, 'BASE_URL')
            )
        except Exception as e:
            raise RuntimeError(f"加载配置失败: {str(e)}")

    def load_data(self, file_path: str):
        if not Path(file_path).exists():
            raise FileNotFoundError(f"找不到文件: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        documents = [
            Document(page_content=item["text"], metadata=item.get("metadata", {}))
            for item in data
        ]
        print(f"成功加载 {len(documents)} 个文档")
        self.retriever = HybridRetriever(
            documents=documents,
            hybrid_retriever_k=10,
            hybrid_top_k=10,
            rrf_k=20
        )
        self._setup_graph()

    # ------------------------------------------------------------------
    # 对话历史：从 State 中读取，格式化成消息列表
    # ------------------------------------------------------------------

    def _build_history_messages(self, chat_history: list[dict]) -> list:
        """
        从 State 的 chat_history 字段构建消息列表。

        注意：这里 chat_history 是从 State 里读的，不是从 self 属性读的。
        因为 Checkpointing 模式下，历史存在 State 里，由 LangGraph 自动管理。
        """
        if not chat_history:
            return []

        max_messages = self.MAX_HISTORY_TURNS * 2
        recent = chat_history[-max_messages:]

        messages = []
        for msg in recent:
            content = msg["content"][:500]
            if msg["role"] == "user":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))
        return messages

    # ------------------------------------------------------------------
    # LangGraph 构建
    # ------------------------------------------------------------------

    def _setup_graph(self):
        if not self.retriever:
            return

        retriever = self.retriever
        llm = self.llm
        max_iterations = self.MAX_ITERATIONS
        max_scratchpad = self.MAX_SCRATCHPAD

        def search_genealogy(query: str) -> str:
            docs = retriever.hybrid_search(query, retriever_k=12, top_k=8)
            if not docs:
                return "【无结果】未找到匹配记录。建议换用同义表述重试。"
            lines = []
            for i, d in enumerate(docs, 1):
                meta = d.metadata
                spouse = meta.get('配偶', '')
                children = meta.get('子女', '')
                xingzhuan = meta.get('行传', d.page_content[:60])
                parts = [
                    f"■ {i}.{meta.get('本人', '?')}",
                    f"父:{meta.get('父亲', '?')}",
                    f"祖:{meta.get('祖父', '?')}",
                    f"曾祖:{meta.get('曾祖', '?')}",
                ]
                if spouse:
                    parts.append(f"配偶:{spouse}")
                if children:
                    parts.append(f"子女:{children}")
                parts.append(xingzhuan)
                lines.append(" ".join(parts))
            return "\n".join(lines)

        THINK_PROMPT = """你是检索决策模块。仅允许两种输出，禁止输出检索结果。

1. 还需检索：
Thought: <缺什么>
Action: search_genealogy("查询词")

2. 信息已足够：
Thought: 信息已足够

规则：
- **数据结构认知：每条记录只有纵向链（父→祖→曾祖），无横向关系字段。问"X和Y什么关系"不能直接搜答案——必须分别搜X、Y的纵向链，再比对共同祖先来推断。**
- 问亲属关系（兄弟姐妹/子女/伯父）→ 搜本人只是第一步，必须追父系链：本人→父亲→父亲的子女
- "XX第N子/三子" → XX有其他子女，必须搜XX
- 同名不同人看P编号区分，用"XX + 祖父名"定位
- 问"几个"必须找全所有人才停
- 前 2 轮检索结果几乎总是不够的"""

        ANSWER_PROMPT = """你是族谱研究专家。基于检索结果回答，禁止编造。信息不足时说"暂无记录"。涉及多人用列表。

## 祖先链推断关系（核心）
**族谱数据只有纵向链（父→祖→曾祖），没有横向关系字段。所有横向关系（兄弟、堂兄弟等）必须靠比对不同人的纵向祖先链来推断。**
检索结果给出每个人的 父/祖/曾祖，这就是关系证据。**只要两条记录的祖先链有共同祖先，就已构成亲属关系，必须明确指出，禁止再说"暂无记录"。**
- 同一父亲 → 亲兄弟/亲兄妹
- 同一祖父（父亲是亲兄弟）→ 堂兄弟/堂兄妹
- 同一曾祖（祖父是亲兄弟）→ 同曾祖堂兄弟（远房堂兄弟）
- 关系路径写法示例："东升的祖父坤尧与红云的祖父坤银均为乾凤之子，故两人为同曾祖堂兄弟"

## 注意
- 全族同姓"幸"，记录常省略姓。"生一子：东升"即"幸东升"
- 每条记录的"子女:"字段直接列出该人的子女，不要漏读
- 同一人名可能对应不同世系的人，靠父/祖/P编号区分
- 如检索结果中已出现某人，其子女必然在"子女:"字段中，仔细看"""

        # ---- Think 节点 ----
        def think_node(state: AgentState) -> dict:
            recent = state["scratchpad"][-max_scratchpad:]
            scratchpad_text = "\n\n".join(recent) if recent else "（尚无检索结果）"

            system_prompt = f"{THINK_PROMPT}\n\n## 当前检索结果\n{scratchpad_text}"

            if len(state["scratchpad"]) == 0:
                system_prompt += "\n\n**当前无任何数据。直接输出 Thought: 信息已足够 是错误。必须输出 Action 检索。**"

            # ---- 从 State 读取对话历史 ----
            messages = [SystemMessage(content=system_prompt)]
            messages.extend(self._build_history_messages(state.get("chat_history", [])))
            messages.append(HumanMessage(content=state["question"]))

            response = llm.invoke(messages)
            return {
                "last_thought": response.content,
                "iteration": state["iteration"] + 1,
            }

        self._action_re = re.compile(
            r'Action\s*[：:]\s*search_genealogy\((.+)\)',
            re.IGNORECASE
        )
        self._has_action_re = re.compile(r'Action\s*[：:]\s*search_genealogy', re.IGNORECASE)

        @staticmethod
        def _unquote(s: str) -> str:
            s = s.strip()
            if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
                return s[1:-1]
            return s

        def search_node(state: AgentState) -> dict:
            content = state["last_thought"]
            m = self._action_re.search(content)
            if not m:
                obs = "[格式错误] 请按 Action: search_genealogy(\"查询词\") 格式输出。"
                return {"scratchpad": [obs]}
            query = self._unquote(m.group(1))
            if query in state["visited_queries"]:
                obs = f"[重复查询] \"{query}\" 已搜索过，请换一个方向或使用不同关键词。"
                return {"scratchpad": [obs]}
            try:
                result = search_genealogy(query)
            except Exception as e:
                result = f"[检索异常] {e}"
            obs = f"Observation: {query}\n{result}"
            if len(state["scratchpad"]) <= 1:
                obs += "\n\n（请继续检索。查亲属需追溯父系链：本人→父亲→父亲的子女。看到'XX第N子'说明XX有其他子女必须搜。不要在此轮停止。）"
            return {
                "scratchpad": [obs],
                "visited_queries": [query],
            }

        def answer_node(state: AgentState) -> dict:
            context = "\n\n".join(state["scratchpad"]) if state["scratchpad"] else "(无检索结果)"

            messages = [SystemMessage(content=ANSWER_PROMPT)]
            messages.extend(self._build_history_messages(state.get("chat_history", [])))
            messages.append(HumanMessage(content=f"## 检索结果\n{context}\n\n## 用户问题\n{state['question']}\n\n请给出最终回答："))

            response = llm.invoke(messages)
            return {"last_thought": response.content}

        def synthesize_node(state: AgentState) -> dict:
            context = "\n\n".join(state["scratchpad"]) if state["scratchpad"] else "(无检索结果)"

            messages = [SystemMessage(content=ANSWER_PROMPT)]
            messages.extend(self._build_history_messages(state.get("chat_history", [])))
            messages.append(HumanMessage(content="你已完成多轮检索。请尽最大努力回答，信息不足处请明确指出。"
                                f"\n\n## 检索结果\n{context}\n\n## 用户问题\n{state['question']}"))

            response = llm.invoke(messages)
            return {"last_thought": response.content}

        def should_continue(state: AgentState) -> Literal["search", "answer", "synthesize"]:
            if state["iteration"] >= max_iterations:
                return "synthesize"
            has_action = self._has_action_re.search(state["last_thought"])
            if has_action:
                return "search"
            if len(state["scratchpad"]) == 0:
                return "synthesize"
            return "answer"

        # ---- 组装 Graph ----
        workflow = StateGraph(AgentState)
        workflow.add_node("think", think_node)
        workflow.add_node("search", search_node)
        workflow.add_node("answer", answer_node)
        workflow.add_node("synthesize", synthesize_node)
        workflow.set_entry_point("think")
        workflow.add_conditional_edges("think", should_continue, {
            "search": "search",
            "answer": "answer",
            "synthesize": "synthesize",
        })
        workflow.add_edge("search", "think")
        workflow.add_edge("answer", END)
        workflow.add_edge("synthesize", END)

        # ---- 关键：compile 时传入 checkpointer ----
        # 这样每次 invoke/update 后，LangGraph 会自动把 State 存到 checkpointer
        self.graph = workflow.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def set_thread(self, thread_id: str):
        """
        切换会话线程。不同 thread_id 对应独立的对话历史。
        类似聊天应用里的"切换会话"功能。
        """
        self.thread_id = thread_id

    def clear_history(self):
        """
        清空当前线程的对话历史。

        Checkpointing 模式下，不能简单地把 State 里的 chat_history 清空，
        因为 State 是由 LangGraph 管理的。正确做法是：
        重新 invoke 一个初始 state，覆盖掉 checkpointer 里的旧 state。
        """
        initial_state = {
            "question": "",
            "scratchpad": [],
            "visited_queries": [],
            "last_thought": "",
            "iteration": 0,
            "chat_history": [],
        }
        config = {"configurable": {"thread_id": self.thread_id}}
        self.graph.invoke(initial_state, config=config)

    def ask(self, query: str, verbose: bool = True) -> str:
        if self.graph is None:
            return "系统未初始化，请先调用 load_data() 加载数据。"

        # ---- 关键：通过 thread_id 构建 config ----
        # LangGraph 会用这个 thread_id 去 checkpointer 加载历史 state
        config = {"configurable": {"thread_id": self.thread_id}}

        # ---- 关键：只提供"增量"的初始 state ----
        # scratchpad、visited_queries、iteration 每次查询都要重置（检索状态不跨轮）
        # chat_history 不在这里设置——它由 checkpointer 自动恢复
        initial_state = {
            "question": query,
            "scratchpad": [],
            "visited_queries": [],
            "last_thought": "",
            "iteration": 0,
        }

        if not verbose:
            try:
                # ---- 关键：传入 config ----
                result = self.graph.invoke(initial_state, config=config)
                answer = result["last_thought"]

                # ---- 把本轮对话写入 State 的 chat_history ----
                # 用 update_state 而不是重新 invoke，直接追加到已有 state
                if answer:
                    current_history = result.get("chat_history", [])
                    new_history = current_history + [
                        {"role": "user", "content": query},
                        {"role": "assistant", "content": answer},
                    ]
                    self.graph.update_state(config, {"chat_history": new_history})

                return answer
            except Exception as e:
                return f"查询出错: {str(e)}"

        # ---- verbose 模式 ----
        try:
            round_num = 0
            final_answer = ""

            for step in self.graph.stream(initial_state, config=config, stream_mode="updates"):
                node_name = list(step.keys())[0]
                node_output = step[node_name]

                if node_name == "think":
                    content = node_output.get("last_thought", "")
                    if not content:
                        continue
                    if self._has_action_re.search(content):
                        round_num += 1
                        thought_m = re.search(r'Thought:\s*(.+?)(?=Action|$)', content, re.DOTALL)
                        action_m = self._action_re.search(content)
                        print(f"\n{'-' * 50}")
                        print(f"[Round {round_num} 轮检索")
                        print(f"{'-' * 50}")
                        if thought_m:
                            print(f"Thought: {thought_m.group(1).strip()[:300]}")
                        if action_m:
                            query_raw = self._unquote(action_m.group(1))
                            print(f"Action: search_genealogy(\"{query_raw}\")")
                    else:
                        thought_m = re.search(r'Thought:\s*(.+)', content, re.DOTALL)
                        if thought_m:
                            print(f"\n[Think 判定信息已足够] {thought_m.group(1).strip()[:300]}")
                        else:
                            print(f"\n[Think 停止] {content[:300]}")

                elif node_name == "search":
                    scratch_entries = node_output.get("scratchpad", [])
                    for obs in scratch_entries:
                        lines = obs.split("\n", 1)
                        if len(lines) > 1:
                            body = lines[1]
                        else:
                            body = obs
                        hit_count = body.count("■ ")
                        preview = body[:200].replace("\n", " ")
                        print(f"Result: {hit_count} hits -> {preview}...")

                elif node_name in ("answer", "synthesize"):
                    final_answer = node_output.get("last_thought", "")

            print(f"\n{'=' * 50}")
            print(f"Final Answer:")
            print(f"{'=' * 50}")
            if final_answer:
                print(final_answer.strip())

                # ---- 存储对话历史到 State ----
                # update_state 会把新数据合并到 checkpointer 里的已有 state
                snapshot = self.graph.get_state(config)
                current_history = snapshot.values.get("chat_history", [])
                new_history = current_history + [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": final_answer.strip()},
                ]
                self.graph.update_state(config, {"chat_history": new_history})

                return final_answer.strip()
            else:
                print("(未能生成回答)")
                return ""

        except Exception as e:
            return f"查询出错: {str(e)}"


# ==============================
# 主程序
# ==============================
if __name__ == "__main__":
    try:
        bot = GenealogyBotCheckpoint(config_path="config.py")
        bot.load_data(r"D:\genealogy_rag\族谱数据识别后\genealogy_records_all_structured.json")

        print("\n" + "=" * 50)
        print("ReAct 族谱智能体（LangGraph Checkpointing 版）")
        print("输入 'exit' 退出 | 输入 'clear' 清空对话历史")
        print("输入 'switch <id>' 切换会话线程")
        print("=" * 50)

        while True:
            query = input("\n用户: ").strip()
            if query.lower() in ["exit", "quit"]:
                break
            if query.lower() == "clear":
                bot.clear_history()
                print(f"[线程 {bot.thread_id} 对话历史已清空]")
                continue
            if query.lower().startswith("switch "):
                new_thread = query[7:].strip()
                bot.set_thread(new_thread)
                print(f"[已切换到线程: {new_thread}]")
                continue
            if not query:
                continue
            bot.ask(query, verbose=True)

    except Exception as e:
        print(f"程序崩溃: {e}")
        import traceback
        traceback.print_exc()
