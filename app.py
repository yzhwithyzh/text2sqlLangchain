"""
Text-to-SQL Web 界面
启动: streamlit run app.py
"""

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

import streamlit as st
import pyodbc
import yaml
from dotenv import load_dotenv

# 项目目录
PROJECT_DIR = Path(__file__).parent
load_dotenv(PROJECT_DIR / ".env")

# Windows + Streamlit 下 suppress_stderr 与 tqdm 冲突，禁用进度条避免 WinError 1
os.environ.setdefault("TQDM_DISABLE", "1")

# --- 页面配置 ---
st.set_page_config(
    page_title="信动AI问数系统",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- 全局工具函数 ---

@st.cache_resource
def get_memory():
    from wren.memory import WrenMemory
    return WrenMemory(path=str(PROJECT_DIR / ".wren" / "memory"))


def get_db_connection():
    """通过 profiles.yml 获取数据库连接（优先项目本地，回退全局）"""
    local_profiles_file = PROJECT_DIR / "profiles.yml"
    global_profiles_file = Path.home() / ".wren" / "profiles.yml"
    project_cfg = yaml.safe_load((PROJECT_DIR / "wren_project.yml").read_text(encoding="utf-8"))
    profile_name = project_cfg.get("profile")

    profiles_file = local_profiles_file if local_profiles_file.exists() else global_profiles_file
    profiles = yaml.safe_load(profiles_file.read_text(encoding="utf-8"))
    profile = profiles["profiles"][profile_name]

    kwargs = profile.get("kwargs", {})
    trust_cert = kwargs.get("TrustServerCertificate", "yes")
    conn_str = (
        f"DRIVER={{{profile.get('driver', 'ODBC Driver 17 for SQL Server')}}};"
        f"SERVER={profile['host']},{profile.get('port', 1433)};"
        f"DATABASE={profile['database']};"
        f"UID={profile['user']};"
        f"PWD={profile['password']};"
        f"TrustServerCertificate={trust_cert};"
    )
    return pyodbc.connect(conn_str)


def get_db_views() -> dict[str, list[dict]]:
    """从数据库拉取所有视图的列信息。返回 {视图名: [列信息...]}"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT c.TABLE_SCHEMA, c.TABLE_NAME, c.COLUMN_NAME, c.DATA_TYPE,
               c.IS_NULLABLE, c.CHARACTER_MAXIMUM_LENGTH,
               c.NUMERIC_PRECISION, c.NUMERIC_SCALE
        FROM INFORMATION_SCHEMA.COLUMNS c
        JOIN INFORMATION_SCHEMA.VIEWS v
          ON c.TABLE_SCHEMA = v.TABLE_SCHEMA AND c.TABLE_NAME = v.TABLE_NAME
        ORDER BY c.TABLE_SCHEMA, c.TABLE_NAME, c.ORDINAL_POSITION
    """)
    columns_map: dict[str, list[dict]] = {}
    for row in cursor.fetchall():
        vname = row[1]
        schema = row[0]
        if vname not in columns_map:
            columns_map[vname] = []

        raw_type = row[3].upper()
        char_len = row[5]
        num_prec = row[6]
        num_scale = row[7]
        if char_len is not None and raw_type in ("VARCHAR", "NVARCHAR", "CHAR", "NCHAR", "VARBINARY"):
            len_str = "MAX" if char_len == -1 else str(char_len)
            raw_type = f"{raw_type}({len_str})"
        elif num_prec is not None and raw_type in ("DECIMAL", "NUMERIC"):
            raw_type = f"{raw_type}({num_prec}, {num_scale or 0})"

        columns_map[vname].append({
            "name": row[2],
            "raw_type": raw_type,
            "nullable": row[4] == "YES",
            "schema": schema,
        })
    conn.close()
    return columns_map


def generate_model_metadata(view_name: str, columns: list[dict]) -> dict:
    """根据视图列信息生成 metadata.yml 的字典结构"""
    schema = columns[0]["schema"] if columns else "dbo"
    metadata = {
        "name": view_name,
        "table_reference": {
            "catalog": "",
            "schema": schema,
            "table": view_name,
        },
        "columns": [],
        "cached": False,
        "properties": {
            "description": view_name,
        },
    }
    for col in columns:
        metadata["columns"].append({
            "name": col["name"],
            "type": col["raw_type"],
            "is_calculated": False,
            "not_null": not col["nullable"],
            "is_primary_key": False,
            "properties": {
                "description": col["name"],
            },
        })
    return metadata


def to_safe_dirname(name: str) -> str:
    """视图名转为文件系统安全的目录名"""
    safe = re.sub(r'[<>:"/\\|?*]', '_', name)
    return safe.strip()


def get_local_model_names() -> list[str]:
    """获取 models/ 下已有的模型名列表"""
    models_dir = PROJECT_DIR / "models"
    if not models_dir.exists():
        return []
    return [d.name for d in models_dir.iterdir() if d.is_dir() and (d / "metadata.yml").exists()]


def rebuild_index():
    """重建 wren context + memory 索引"""
    # 1. wren context build → 生成 target/mdl.json
    wren_exe = PROJECT_DIR / ".venv" / "Scripts" / "wren.exe"
    if not wren_exe.exists():
        wren_exe = "wren"
    env = {**os.environ, "PYTHONUTF8": "1"}
    result = subprocess.run(
        [str(wren_exe), "context", "build"],
        cwd=str(PROJECT_DIR),
        capture_output=True, text=True, env=env,
    )
    if result.returncode != 0:
        return False, f"wren context build 失败: {result.stderr}"

    # 2. 读取 mdl.json 并索引到 LanceDB
    mdl_path = PROJECT_DIR / "target" / "mdl.json"
    if not mdl_path.exists():
        return False, "target/mdl.json 未生成"
    manifest = json.loads(mdl_path.read_text(encoding="utf-8"))
    memory = get_memory()
    stats = memory.index_manifest(manifest)
    return True, f"索引完成: {stats['schema_items']} 个 schema 项, {stats['seed_queries']} 个种子查询"


@st.cache_resource
def get_llm_client():
    """获取共享的 LLM 客户端"""
    from openai import OpenAI
    return OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        base_url=os.environ.get("OPENAI_BASE_URL", None),
    )


@st.cache_resource
def get_toolkit():
    """初始化 WrenToolkit（缓存，只加载一次）"""
    from wren_langchain_local import WrenToolkit
    return WrenToolkit.from_project(str(PROJECT_DIR))


@st.cache_resource
def get_checkpointer():
    """获取持久化 checkpointer（SQLite），重启后按 thread_id 恢复会话"""
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    db_path = PROJECT_DIR / ".wren" / "checkpoints.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)


@st.cache_resource
def get_agent():
    """构建带多轮记忆的 Agent（缓存，只创建一次）

    - checkpointer: MemorySaver 保存对话状态，按 thread_id 区分会话
    - SummarizationMiddleware: 30 条消息触发压缩，保留最近 10 条原文
    - wren_fetch_context: 已增强，同时返回 schema + instructions
    """
    from langchain.agents import create_agent
    from langchain.agents.middleware.summarization import SummarizationMiddleware

    toolkit = get_toolkit()
    tools = toolkit.get_tools()

    model_name = os.environ.get("LLM_MODEL", "gpt-5.4")
    model_str = f"openai:{model_name}" if ":" not in model_name else model_name

    system_prompt = toolkit.system_prompt(tools=tools)

    return create_agent(
        model=model_str,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=get_checkpointer(),
        middleware=[
            SummarizationMiddleware(
                model=model_str,
                trigger=("messages", 30),
                keep=("messages", 10),
            ),
        ],
    )


# --- 侧边栏 ---
with st.sidebar:
    st.title("🛣️ 信动AI问数系统")
    st.markdown("---")

    page = st.radio(
        "功能导航",
        ["💬 智能问数", "📊 语义层管理", "🧠 RAG 训练数据", "⚙️ 系统配置"],
        index=0,
    )

    st.markdown("---")
    st.caption(f"模型: {os.environ.get('LLM_MODEL', '未配置')}")
    st.caption(f"数据库: XinDongAI_Test")


# === 页面1: 智能问数 ===
if page == "💬 智能问数":
    col_header, col_btn = st.columns([4, 1])
    with col_header:
        st.header("💬 智能问数")
    with col_btn:
        st.markdown("")  # 垂直对齐
        if st.button("🔄 新建对话", key="new_conversation"):
            st.session_state.messages = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()
    st.markdown("输入自然语言问题，AI Agent 自动规划并执行查询")

    # 初始化聊天历史和 thread_id
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    # 显示历史消息
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 输入框
    question = st.chat_input("请输入你的问题，例如：福建省2025年通车里程是多少？")

    if question:
        # 显示用户消息
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # 提前触发 Agent 初始化（确保 instruction index 被创建）
        agent = get_agent()
        toolkit = get_toolkit()

        # 展示 Agent 使用的上下文（instructions / views / relationships）
        with st.expander("🔍 Agent 上下文预览", expanded=False):
            try:
                # 筛选的知识库指令
                instr_index = toolkit._instruction_index_cache
                if instr_index is not None:
                    matched_instructions = instr_index.retrieve(question, top_k=5)
                    if matched_instructions:
                        st.markdown("**📝 匹配的知识库指令**")
                        for idx_i, instr in enumerate(matched_instructions, 1):
                            st.markdown(f"{idx_i}. {instr}")
                    else:
                        st.caption("未匹配到知识库指令")
                else:
                    st.caption("知识库索引未初始化")

                # 视图和关系 — 直接从 manifest 读取，不依赖检索策略
                manifest = toolkit._mdl_source.load_manifest()
                views = manifest.get("views", [])
                rels = manifest.get("relationships", [])

                st.markdown("**📐 视图（全量注入 Agent 上下文）**")
                if views:
                    for v in views:
                        stmt = v.get("statement", "")
                        truncated = stmt[:120] + "…" if len(stmt) > 120 else stmt
                        st.markdown(f"- **{v.get('name', '')}**: {truncated}")
                else:
                    st.caption("无视图定义")

                st.markdown("**🔗 关系（全量注入 Agent 上下文）**")
                if rels:
                    for r in rels:
                        models = r.get("models", [])
                        left = models[0] if len(models) > 0 else "?"
                        right = models[1] if len(models) > 1 else "?"
                        st.markdown(f"- **{r.get('name', '')}**: {left} → {right} ({r.get('joinType', '')})")
                else:
                    st.caption("无关系定义")
            except Exception as e:
                st.caption(f"上下文预览加载失败: {e}")

        # Agent 流式执行
        with st.chat_message("assistant"):
            try:
                inputs = {"messages": [
                    {"role": "user", "content": question}
                ]}

                final_content = ""

                # 工具名称中文映射
                _TOOL_NAME_ZH = {
                    "wren_query": "执行SQL查询",
                    "wren_dry_plan": "SQL计划预览",
                    "wren_list_models": "列出所有模型",
                    "wren_fetch_context": "获取语义上下文",
                    "wren_recall_queries": "召回相似查询",
                    "wren_store_query": "保存查询训练对",
                }

                agent_config = {"configurable": {"thread_id": st.session_state.thread_id}}
                for chunk in agent.stream(inputs, config=agent_config, stream_mode="updates"):
                    for node_name, node_output in chunk.items():
                        if node_output is None:
                            continue
                        with st.expander(f"[{node_name}]", expanded=True):
                            for msg in node_output.get("messages", []):
                                st.caption(f"类型: {type(msg).__name__}")
                                if hasattr(msg, "tool_calls") and msg.tool_calls:
                                    for tc in msg.tool_calls:
                                        tool_zh = _TOOL_NAME_ZH.get(tc['name'], tc['name'])
                                        st.markdown(f"**调用工具:** `{tool_zh}`")
                                        st.json(tc["args"])
                                if hasattr(msg, "content") and msg.content:
                                    st.markdown(msg.content)
                                    if node_name == "model" and not (hasattr(msg, "tool_calls") and msg.tool_calls):
                                        final_content = msg.content

                if final_content:
                    st.markdown("---")
                    st.markdown(final_content)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_content or "Agent 未生成回答",
                })

            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                st.error(f"执行出错: {e}")
                st.code(tb, language="text")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"执行出错: {e}",
                })


# === 页面2: 语义层管理 ===
elif page == "📊 语义层管理":
    st.header("📊 语义层管理")

    memory = get_memory()
    mem_status = memory.status()

    # 索引概览 + 重建按钮
    col_m1, col_m2, col_m3 = st.columns([1, 1, 2])
    with col_m1:
        st.metric("Schema 项", mem_status.get("tables", {}).get("schema_items", 0))
    with col_m2:
        st.metric("训练对", mem_status.get("tables", {}).get("query_history", 0))
    with col_m3:
        st.markdown("")
        if st.button("🔄 重建索引（修改后需重建才生效）"):
            with st.spinner("正在重建索引..."):
                ok, msg = rebuild_index()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
                st.rerun()

    st.markdown("---")

    # ===== 顶级标签页 =====
    tab_model, tab_rel, tab_view, tab_instr = st.tabs([
        "📋 表模型", "🔗 关系", "📐 视图", "📝 知识库"
    ])

    # ----- Tab 1: 表模型 (CRUD) -----
    with tab_model:
        st.caption("管理 models/ 目录下的表定义")
        models_dir = PROJECT_DIR / "models"
        if not models_dir.exists():
            models_dir.mkdir(parents=True)

        local_models = get_local_model_names()

        # --- 从数据库导入新表 ---
        with st.expander("➕ 从数据库导入表", expanded=False):
            if st.button("刷新数据库视图列表", key="refresh_db_views"):
                st.session_state["_db_views"] = None

            try:
                if "_db_views" not in st.session_state or st.session_state["_db_views"] is None:
                    st.session_state["_db_views"] = get_db_views()
                db_views = st.session_state["_db_views"]
                # 只显示尚未导入的视图
                new_views = [v for v in db_views if to_safe_dirname(v) not in local_models]

                if new_views:
                    selected_imports = st.multiselect(
                        f"选择要导入的视图（共 {len(new_views)} 个未导入）",
                        new_views,
                        key="import_views_select",
                    )
                    if st.button("导入选中视图", key="do_import") and selected_imports:
                        imported = 0
                        for vname in selected_imports:
                            safe_name = to_safe_dirname(vname)
                            model_dir = models_dir / safe_name
                            model_dir.mkdir(parents=True, exist_ok=True)
                            metadata = generate_model_metadata(vname, db_views[vname])
                            meta_path = model_dir / "metadata.yml"
                            meta_path.write_text(
                                yaml.dump(metadata, default_flow_style=False, allow_unicode=True, sort_keys=False),
                                encoding="utf-8",
                            )
                            imported += 1
                        st.success(f"已导入 {imported} 个表。点击「重建索引」使其生效。")
                        st.rerun()
                else:
                    st.info("数据库中所有视图已全部导入")
            except Exception as e:
                st.error(f"连接数据库失败: {e}")

        # --- 查看/编辑/删除已有表 ---
        if local_models:
            selected_model = st.selectbox("选择表", sorted(local_models), key="model_select")

            if selected_model:
                meta_path = models_dir / selected_model / "metadata.yml"
                if meta_path.exists():
                    meta_content = meta_path.read_text(encoding="utf-8")
                    meta_data = yaml.safe_load(meta_content)

                    st.markdown(f"### {meta_data.get('name', selected_model)}")
                    if meta_data.get("properties", {}).get("description"):
                        st.info(meta_data["properties"]["description"])
                    st.caption(f"列数: {len(meta_data.get('columns', []))}")

                    # 编辑
                    st.markdown("#### ✏️ 编辑 metadata.yml")
                    edited = st.text_area("metadata.yml", value=meta_content, height=500, key=f"edit_{selected_model}")

                    col_save, col_del = st.columns([1, 1])
                    with col_save:
                        if st.button("💾 保存", key=f"save_{selected_model}"):
                            try:
                                yaml.safe_load(edited)
                                meta_path.write_text(edited, encoding="utf-8")
                                st.success("保存成功！点击「重建索引」使其生效。")
                            except yaml.YAMLError as e:
                                st.error(f"YAML 语法错误: {e}")
                    with col_del:
                        if st.button("🗑️ 删除此表", key=f"del_{selected_model}", type="secondary"):
                            st.session_state[f"confirm_del_model_{selected_model}"] = True

                    # 删除确认
                    if st.session_state.get(f"confirm_del_model_{selected_model}", False):
                        st.warning(f"确定要删除表 **{selected_model}** 吗？将删除整个 models/{selected_model}/ 目录。")
                        col_yes, col_no = st.columns([1, 1])
                        with col_yes:
                            if st.button("确认删除", key=f"confirm_yes_model_{selected_model}", type="primary"):
                                shutil.rmtree(models_dir / selected_model)
                                st.session_state.pop(f"confirm_del_model_{selected_model}", None)
                                st.success(f"表 '{selected_model}' 已删除！点击「重建索引」使其生效。")
                                st.rerun()
                        with col_no:
                            if st.button("取消", key=f"confirm_no_model_{selected_model}"):
                                st.session_state.pop(f"confirm_del_model_{selected_model}", None)
                                st.rerun()
        else:
            st.warning("models/ 目录下暂无表定义，请先从数据库导入。")

    # ----- Tab 2: 关系 (CRUD 表单式) -----
    with tab_rel:
        st.caption("管理 relationships.yml — 定义表之间的 JOIN 关系")
        rel_path = PROJECT_DIR / "relationships.yml"
        if not rel_path.exists():
            rel_path.write_text(yaml.dump({"relationships": []}, allow_unicode=True), encoding="utf-8")

        rel_content = rel_path.read_text(encoding="utf-8")
        rel_data = yaml.safe_load(rel_content) or {}
        relationships = rel_data.get("relationships", [])

        # --- 新增关系（表单式） ---
        with st.expander("➕ 新增关系", expanded=False):
            local_models_for_rel = get_local_model_names()
            if len(local_models_for_rel) < 2:
                st.info("至少需要 2 个表才能创建关系")
            else:
                with st.form("add_relationship"):
                    rel_name = st.text_input("关系名称", placeholder="例如：桥梁_行政区划")
                    rel_desc = st.text_input("描述", placeholder="例如：桥梁信息通过行政区划代码关联行政区划代码表")

                    col_from, col_to = st.columns(2)
                    with col_from:
                        st.markdown("**主表**")
                        from_model = st.selectbox("主表", local_models_for_rel, key="rel_from_model")
                        from_column = st.text_input("主表列名", placeholder="例如：行政区划代码", key="rel_from_col")
                    with col_to:
                        st.markdown("**关联表**")
                        to_model = st.selectbox("关联表", local_models_for_rel, key="rel_to_model")
                        to_column = st.text_input("关联表列名", placeholder="例如：行政区划代码", key="rel_to_col")

                    rel_type = st.selectbox("关系类型", ["many_to_one", "one_to_many", "one_to_one", "many_to_many"], key="rel_type")
                    join_hint = st.text_input("JOIN 提示 (可选)", placeholder="例如：LEFT JOIN", key="rel_join_hint")

                    if st.form_submit_button("添加关系"):
                        if not rel_name or not from_column or not to_column:
                            st.error("请填写关系名称和列名")
                        else:
                            new_rel = {
                                "name": rel_name,
                                "description": rel_desc,
                                "from_model": from_model,
                                "from_column": from_column,
                                "to_model": to_model,
                                "to_column": to_column,
                                "type": rel_type,
                            }
                            if join_hint:
                                new_rel["join_hint"] = join_hint
                            relationships.append(new_rel)
                            rel_path.write_text(
                                yaml.dump({"relationships": relationships}, default_flow_style=False, allow_unicode=True, sort_keys=False),
                                encoding="utf-8",
                            )
                            st.success(f"关系 '{rel_name}' 已添加！点击「重建索引」使其生效。")
                            st.rerun()

        # --- 已有关系列表（含删除） ---
        if relationships:
            for i, rel in enumerate(relationships):
                col_info, col_action = st.columns([4, 1])
                with col_info:
                    with st.expander(f"**{rel.get('name', '未命名')}** — {rel.get('description', '')}", expanded=False):
                        col_l, col_r = st.columns(2)
                        with col_l:
                            st.markdown(f"**主表:** `{rel.get('from_model', '')}`.`{rel.get('from_column', '')}`")
                        with col_r:
                            st.markdown(f"**关联表:** `{rel.get('to_model', '')}`.`{rel.get('to_column', '')}`")
                        st.markdown(f"**类型:** `{rel.get('type', '')}`")
                        if rel.get("join_hint"):
                            st.code(rel["join_hint"], language="sql")
                with col_action:
                    if st.button("🗑️", key=f"del_rel_{i}", help=f"删除关系: {rel.get('name', '')}"):
                        relationships.pop(i)
                        rel_path.write_text(
                            yaml.dump({"relationships": relationships}, default_flow_style=False, allow_unicode=True, sort_keys=False),
                            encoding="utf-8",
                        )
                        st.success(f"关系已删除！点击「重建索引」使其生效。")
                        st.rerun()

            # 原始 YAML 编辑器（高级用户）
            with st.expander("📝 直接编辑 YAML（高级）", expanded=False):
                edited_rel = st.text_area("relationships.yml", value=rel_path.read_text(encoding="utf-8"), height=400, key="edit_relationships")
                if st.button("💾 保存关系", key="save_relationships"):
                    try:
                        yaml.safe_load(edited_rel)
                        rel_path.write_text(edited_rel, encoding="utf-8")
                        st.success("保存成功！点击「重建索引」使其生效。")
                    except yaml.YAMLError as e:
                        st.error(f"YAML 语法错误: {e}")
        else:
            st.info("暂无关系定义，点击上方「新增关系」添加")

    # ----- Tab 3: 视图 (CRUD) -----
    with tab_view:
        st.caption("管理 views/ 目录下的预定义 SQL 视图模板")
        views_dir = PROJECT_DIR / "views"
        if not views_dir.exists():
            views_dir.mkdir(parents=True)

        view_names = sorted([
            d.name for d in views_dir.iterdir()
            if d.is_dir() and (d / "metadata.yml").exists()
        ])

        # --- 新建视图 ---
        with st.expander("➕ 新建视图", expanded=False):
            new_view_name = st.text_input("视图名称", placeholder="例如：各地市桥梁统计", key="new_view_name")
            new_view_template = (
                'name: \n'
                'description: ""\n'
                'base_table: \n'
                'statement: |\n'
                '  SELECT ...\n'
                '  FROM [dbo].[表名]\n'
                '  WHERE [省] LIKE \'福建%\'\n'
                'usage_hint: ""\n'
            )
            new_view_content = st.text_area("YAML 内容", value=new_view_template, height=300, key="new_view_content")
            if st.button("✅ 创建视图", key="create_view"):
                if not new_view_name or not new_view_name.strip():
                    st.error("请输入视图名称")
                elif (views_dir / new_view_name.strip()).exists():
                    st.error(f"视图 '{new_view_name.strip()}' 已存在")
                else:
                    try:
                        yaml.safe_load(new_view_content)
                        view_dir = views_dir / new_view_name.strip()
                        view_dir.mkdir(parents=True, exist_ok=True)
                        (view_dir / "metadata.yml").write_text(new_view_content, encoding="utf-8")
                        st.success(f"视图 '{new_view_name.strip()}' 已创建！点击「重建索引」使其生效。")
                        st.rerun()
                    except yaml.YAMLError as e:
                        st.error(f"YAML 语法错误: {e}")

        # --- 查看/编辑/删除已有视图 ---
        if view_names:
            selected_view = st.selectbox("选择视图", view_names, key="view_select")

            if selected_view:
                view_path = views_dir / selected_view / "metadata.yml"
                view_content = view_path.read_text(encoding="utf-8")
                view_data = yaml.safe_load(view_content)

                st.markdown(f"**名称:** {view_data.get('name', '')}")
                st.markdown(f"**描述:** {view_data.get('description', '')}")
                st.markdown(f"**基表:** `{view_data.get('base_table', '')}`")
                if view_data.get("usage_hint"):
                    st.info(f"用法提示: {view_data['usage_hint']}")
                st.markdown("**SQL 语句:**")
                st.code(view_data.get("statement", ""), language="sql")

                st.markdown("#### ✏️ 编辑视图")
                edited_view = st.text_area("YAML 内容", value=view_content, height=400, key=f"edit_view_{selected_view}")
                col_save, col_delete = st.columns([1, 1])
                with col_save:
                    if st.button("💾 保存视图", key=f"save_view_{selected_view}"):
                        try:
                            yaml.safe_load(edited_view)
                            view_path.write_text(edited_view, encoding="utf-8")
                            st.success("视图已保存！点击「重建索引」使其生效。")
                        except yaml.YAMLError as e:
                            st.error(f"YAML 语法错误: {e}")
                with col_delete:
                    if st.button("🗑️ 删除视图", key=f"delete_view_{selected_view}", type="secondary"):
                        st.session_state[f"confirm_delete_view_{selected_view}"] = True

                if st.session_state.get(f"confirm_delete_view_{selected_view}", False):
                    st.warning(f"确定要删除视图 **{selected_view}** 吗？将删除整个 views/{selected_view}/ 目录。")
                    col_yes, col_no = st.columns([1, 1])
                    with col_yes:
                        if st.button("确认删除", key=f"confirm_yes_{selected_view}", type="primary"):
                            shutil.rmtree(views_dir / selected_view)
                            st.session_state.pop(f"confirm_delete_view_{selected_view}", None)
                            st.success(f"视图 '{selected_view}' 已删除！点击「重建索引」使其生效。")
                            st.rerun()
                    with col_no:
                        if st.button("取消", key=f"confirm_no_{selected_view}"):
                            st.session_state.pop(f"confirm_delete_view_{selected_view}", None)
                            st.rerun()
        else:
            st.info("views/ 目录下暂无视图文件，点击上方「新建视图」添加")

    # ----- Tab 4: 指令 -----
    with tab_instr:
        st.caption("管理 instructions.yml — 自定义知识库规则（支持混合检索）")
        instr_path = PROJECT_DIR / "instructions.yml"

        if not instr_path.exists():
            instr_path.write_text("version: 2\ninstructions: []\n", encoding="utf-8")

        instr_content = instr_path.read_text(encoding="utf-8")
        edited_instr = st.text_area("instructions.yml", value=instr_content, height=500, key="edit_instructions")

        if st.button("💾 保存知识库并重建索引", key="save_instructions"):
            # Validate YAML before writing
            try:
                import yaml
                yaml.safe_load(edited_instr)
            except Exception as e:
                st.error(f"YAML 格式错误，未保存：{e}")
                st.stop()

            instr_path.write_text(edited_instr, encoding="utf-8")
            try:
                from wren_langchain_local._instructions import InstructionIndex
                index = InstructionIndex(PROJECT_DIR, auto_index=False)
                index.rebuild()
                # Invalidate toolkit + agent cache so next query picks up new index
                get_toolkit.clear()
                get_agent.clear()
                st.success("保存成功！指令索引已重建。")
            except Exception as e:
                st.error(f"保存成功但索引重建失败：{e}")


# === 页面3: RAG 训练数据 ===
elif page == "🧠 RAG 训练数据":
    st.header("🧠 RAG 训练数据管理")
    st.markdown("查看、添加和管理 NL→SQL 训练对")

    memory = get_memory()
    mem_status = memory.status()

    # 统计
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Schema 项", mem_status.get("tables", {}).get("schema_items", 0))
    with col2:
        query_count = mem_status.get("tables", {}).get("query_history", 0)
        st.metric("训练 Q&A 对", query_count)

    st.markdown("---")

    # --- 添加新训练数据 ---
    st.subheader("➕ 添加训练数据")
    with st.form("add_pair"):
        nl_input = st.text_input("自然语言问题", placeholder="例如：福建省2025年通车里程")
        sql_input = st.text_area("对应 SQL", placeholder="SELECT ...", height=100)
        submitted = st.form_submit_button("添加")
        if submitted and nl_input and sql_input:
            memory.store_query(nl_query=nl_input, sql_query=sql_input, tags="source:user")
            st.success(f"已添加: {nl_input}")
            st.rerun()

    st.markdown("---")

    # --- 查看/删除训练数据（分页列表） ---
    st.subheader("📋 训练数据列表")

    # 分页参数
    page_size = 20
    current_page = st.session_state.get("query_page", 0)

    store = memory._store
    rows, total = store.list_queries(limit=page_size, offset=current_page * page_size)

    if total > 0:
        st.caption(f"共 {total} 条，第 {current_page + 1}/{(total - 1) // page_size + 1} 页")

        # 批量删除
        to_delete = []
        for i, item in enumerate(rows):
            row_id = item["_row_id"]
            col_check, col_content = st.columns([0.5, 9.5])
            with col_check:
                checked = st.checkbox("", key=f"chk_{row_id}", label_visibility="collapsed")
                if checked:
                    to_delete.append(row_id)
            with col_content:
                with st.expander(f"**{item['nl_query']}**", expanded=False):
                    st.code(item["sql_query"], language="sql")
                    created = item.get("created_at", "")
                    if hasattr(created, "strftime"):
                        created = created.strftime("%Y-%m-%d %H:%M")
                    st.caption(f"来源: {item.get('tags', '')} | 创建: {created}")

                    # 编辑功能
                    edit_key = f"editing_{row_id}"
                    if st.button("✏️ 编辑", key=f"btn_edit_{row_id}"):
                        st.session_state[edit_key] = True

                    if st.session_state.get(edit_key, False):
                        edited_nl = st.text_input("问题", value=item["nl_query"], key=f"edit_nl_{row_id}")
                        edited_sql = st.text_area("SQL", value=item["sql_query"], height=100, key=f"edit_sql_{row_id}")
                        col_save, col_cancel = st.columns([1, 1])
                        with col_save:
                            if st.button("💾 保存", key=f"save_{row_id}"):
                                if edited_nl and edited_sql:
                                    store.forget_queries_by_ids([row_id])
                                    memory.store_query(nl_query=edited_nl, sql_query=edited_sql, tags=item.get("tags", "source:user"))
                                    st.session_state.pop(edit_key, None)
                                    st.success("已更新")
                                    st.rerun()
                                else:
                                    st.error("问题和 SQL 不能为空")
                        with col_cancel:
                            if st.button("取消", key=f"cancel_{row_id}"):
                                st.session_state.pop(edit_key, None)
                                st.rerun()

        # 操作按钮
        col_del_btn, col_prev, col_next = st.columns([2, 1, 1])
        with col_del_btn:
            if to_delete and st.button(f"🗑️ 删除选中 ({len(to_delete)} 条)", type="primary"):
                deleted = store.forget_queries_by_ids(to_delete)
                st.success(f"已删除 {deleted} 条")
                st.rerun()
        with col_prev:
            if current_page > 0 and st.button("⬅️ 上一页"):
                st.session_state["query_page"] = current_page - 1
                st.rerun()
        with col_next:
            if (current_page + 1) * page_size < total and st.button("➡️ 下一页"):
                st.session_state["query_page"] = current_page + 1
                st.rerun()
    else:
        st.info("暂无训练数据")

    st.markdown("---")

    # --- 语义搜索测试 ---
    st.subheader("🔍 语义搜索测试")
    search_q = st.text_input("搜索（语义匹配）", placeholder="输入问题测试匹配效果...")
    if search_q:
        results = memory.recall_queries(search_q, limit=10) or []
        if results:
            for item in results:
                with st.expander(f"**{item['nl_query']}** — 距离: {item.get('_distance', 0):.3f}", expanded=False):
                    st.code(item["sql_query"], language="sql")
        else:
            st.info("未匹配到相关训练数据")


# === 页面4: 系统配置 ===
elif page == "⚙️ 系统配置":
    st.header("⚙️ 系统配置")

    # LLM 配置
    st.subheader("LLM 配置")
    env_path = PROJECT_DIR / ".env"
    env_content = env_path.read_text(encoding="utf-8") if env_path.exists() else ""

    current_api_key = os.environ.get("OPENAI_API_KEY", "")
    api_key_mask = "***" if current_api_key else ""

    with st.form("llm_config"):
        api_key_input = st.text_input("API Key", value=api_key_mask, help="当前值已隐藏为 ***，输入新值可修改")
        base_url = st.text_input("Base URL", value=os.environ.get("OPENAI_BASE_URL", ""))
        model = st.text_input("模型名称", value=os.environ.get("LLM_MODEL", ""))

        if st.form_submit_button("保存配置"):
            final_api_key = current_api_key if api_key_input == "***" else api_key_input
            new_env = f"OPENAI_API_KEY={final_api_key}\nOPENAI_BASE_URL={base_url}\nLLM_MODEL={model}\n"
            env_path.write_text(new_env, encoding="utf-8")

            os.environ["OPENAI_API_KEY"] = final_api_key
            if base_url:
                os.environ["OPENAI_BASE_URL"] = base_url
            else:
                os.environ.pop("OPENAI_BASE_URL", None)
            os.environ["LLM_MODEL"] = model

            get_llm_client.clear()
            get_toolkit.clear()
            get_agent.clear()
            get_checkpointer.clear()

            st.success("配置已保存并生效！")

    st.markdown("---")

    # 数据库连接
    st.subheader("数据库连接")
    try:
        local_profiles_file = PROJECT_DIR / "profiles.yml"
        global_profiles_file = Path.home() / ".wren" / "profiles.yml"
        profiles_file = local_profiles_file if local_profiles_file.exists() else global_profiles_file
        project_cfg = yaml.safe_load((PROJECT_DIR / "wren_project.yml").read_text(encoding="utf-8"))
        profile_name = project_cfg.get("profile")
        profiles = yaml.safe_load(profiles_file.read_text(encoding="utf-8"))
        profile = profiles["profiles"][profile_name]
        # 隐藏密码显示
        display_profile = {k: ("***" if k == "password" else v) for k, v in profile.items()}
        st.json(display_profile)

        if st.button("测试连接"):
            try:
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                conn.close()
                st.success("连接成功！")
            except Exception as e:
                st.error(f"连接失败: {e}")
    except Exception as e:
        st.error(f"读取配置失败: {e}")

    st.markdown("---")

    # Memory 状态
    st.subheader("Memory / 索引状态")
    if st.button("刷新状态"):
        memory = get_memory()
        st.json(memory.status())

    st.markdown("---")

    # 错误查询日志
    st.subheader("错误查询日志")
    incorrect_path = PROJECT_DIR / "incorrect_queries.json"
    if incorrect_path.exists():
        try:
            records = json.loads(incorrect_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError):
            records = []
        if records:
            st.caption(f"共 {len(records)} 条错误记录")
            for i, rec in enumerate(reversed(records)):
                has_correct = bool(rec.get("correct_sql"))
                label = f"{'[OK]' if has_correct else '[!]'} **{rec.get('question', '')}** — {rec.get('timestamp', '')[:16]}"
                with st.expander(label, expanded=False):
                    st.markdown("**错误 SQL:**")
                    st.code(rec.get("incorrect_sql", rec.get("sql", "")), language="sql")
                    if has_correct:
                        st.markdown("**正确 SQL:**")
                        st.code(rec["correct_sql"], language="sql")
            if st.button("清空错误日志"):
                incorrect_path.write_text("[]", encoding="utf-8")
                st.success("已清空")
                st.rerun()
        else:
            st.info("暂无错误记录")
    else:
        st.info("暂无错误记录")
