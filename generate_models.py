"""
从 MSSQL 数据库视图自动生成 Wren 模型文件。

用法:
    python generate_models.py

功能:
    1. 读取 wren_project.yml 和 ~/.wren/profiles.yml 获取连接信息
    2. 连接 MSSQL，读取所有视图的结构（列名、类型）
    3. 生成 models/<view>/metadata.yml（视图名作为模型名）
    4. 清理旧模型目录
    5. 执行 wren context build
"""

import re
import sys
import shutil
import subprocess
from pathlib import Path

import pyodbc
import yaml


# ---------------------------------------------------------------------------
# 1. 读取配置
# ---------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).parent
WREN_PROJECT = PROJECT_DIR / "wren_project.yml"
_local_profiles = PROJECT_DIR / "profiles.yml"
_global_profiles = Path.home() / ".wren" / "profiles.yml"
PROFILES_FILE = _local_profiles if _local_profiles.exists() else _global_profiles

with open(WREN_PROJECT, encoding="utf-8") as f:
    project_cfg = yaml.safe_load(f)

profile_name = project_cfg.get("profile")
data_source = project_cfg.get("data_source", "mssql")

with open(PROFILES_FILE, encoding="utf-8") as f:
    profiles = yaml.safe_load(f)

profile = profiles["profiles"][profile_name]
host = profile["host"]
port = profile.get("port", 1433)
database = profile["database"]
user = profile["user"]
password = profile["password"]
driver = profile.get("driver", "ODBC Driver 17 for SQL Server")
kwargs = profile.get("kwargs", {})
trust_cert = kwargs.get("TrustServerCertificate", "yes")

conn_str = (
    f"DRIVER={{{driver}}};SERVER={host},{port};DATABASE={database};"
    f"UID={user};PWD={password};TrustServerCertificate={trust_cert}"
)

# ---------------------------------------------------------------------------
# 2. 连接数据库，读取视图元数据
# ---------------------------------------------------------------------------

conn = pyodbc.connect(conn_str)
cursor = conn.cursor()

# 2a. 获取所有视图
cursor.execute("""
    SELECT TABLE_SCHEMA, TABLE_NAME
    FROM INFORMATION_SCHEMA.VIEWS
    ORDER BY TABLE_SCHEMA, TABLE_NAME
""")
views = [(row[0], row[1]) for row in cursor.fetchall()]
print(f"发现 {len(views)} 个视图")

# 2b. 获取视图列信息
view_names = [v[1] for v in views]
cursor.execute("""
    SELECT c.TABLE_SCHEMA, c.TABLE_NAME, c.COLUMN_NAME, c.DATA_TYPE,
           c.IS_NULLABLE, c.CHARACTER_MAXIMUM_LENGTH,
           c.NUMERIC_PRECISION, c.NUMERIC_SCALE
    FROM INFORMATION_SCHEMA.COLUMNS c
    JOIN INFORMATION_SCHEMA.VIEWS v
      ON c.TABLE_SCHEMA = v.TABLE_SCHEMA AND c.TABLE_NAME = v.TABLE_NAME
    ORDER BY c.TABLE_SCHEMA, c.TABLE_NAME, c.ORDINAL_POSITION
""")
columns_map: dict[tuple[str, str], list[dict]] = {}
for row in cursor.fetchall():
    key = (row[0], row[1])
    if key not in columns_map:
        columns_map[key] = []
    # 构造原始类型字符串
    raw_type = row[3].upper()
    char_len = row[5]
    num_prec = row[6]
    num_scale = row[7]
    if char_len is not None and raw_type in (
        "VARCHAR", "NVARCHAR", "CHAR", "NCHAR", "VARBINARY",
    ):
        len_str = "MAX" if char_len == -1 else str(char_len)
        raw_type = f"{raw_type}({len_str})"
    elif num_prec is not None and raw_type in ("DECIMAL", "NUMERIC"):
        raw_type = f"{raw_type}({num_prec}, {num_scale or 0})"

    columns_map[key].append({
        "name": row[2],
        "raw_type": raw_type,
        "nullable": row[4] == "YES",
    })

# 2c. 获取视图的 SQL 定义
view_sql_map: dict[str, str] = {}
for schema, vname in views:
    cursor.execute("""
        SELECT definition
        FROM sys.sql_modules
        WHERE object_id = OBJECT_ID(?)
    """, f"{schema}.{vname}")
    row = cursor.fetchone()
    if row and row[0]:
        view_sql_map[vname] = row[0].strip()

conn.close()

# ---------------------------------------------------------------------------
# 3. 类型标准化 (通过 wren utils parse-type)
# ---------------------------------------------------------------------------

def normalize_type(raw_type: str) -> str:
    """调用 wren utils parse-type 标准化 SQL 类型。"""
    try:
        wren_exe = PROJECT_DIR / ".venv" / "Scripts" / "wren.exe"
        if not wren_exe.exists():
            wren_exe = "wren"
        result = subprocess.run(
            [str(wren_exe), "utils", "parse-type",
             "--type", raw_type, "--dialect", "tsql"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except Exception:
        pass
    return raw_type


# 收集所有唯一的原始类型，批量标准化
all_raw_types = set()
for cols in columns_map.values():
    for c in cols:
        all_raw_types.add(c["raw_type"])

print(f"标准化 {len(all_raw_types)} 种数据类型...")
type_cache: dict[str, str] = {}
for rt in sorted(all_raw_types):
    type_cache[rt] = normalize_type(rt)
    if type_cache[rt] != rt:
        print(f"  {rt} -> {type_cache[rt]}")

# ---------------------------------------------------------------------------
# 4. 中文视图名 -> 安全目录名映射
# ---------------------------------------------------------------------------

def to_safe_dirname(name: str) -> str:
    """把中文视图名转为文件系统安全的目录名（保留中文）。"""
    # 替换文件系统不允许的字符
    safe = re.sub(r'[<>:"/\\|?*]', '_', name)
    # 去掉前后空格
    return safe.strip()


# ---------------------------------------------------------------------------
# 5. 清理旧模型目录，生成新模型
# ---------------------------------------------------------------------------

models_dir = PROJECT_DIR / "models"
views_dir = PROJECT_DIR / "views"

# 清理 models/ 下所有旧目录
if models_dir.exists():
    for child in models_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
    print("已清理 models/ 目录")

# 清理 views/ 下所有旧目录
if views_dir.exists():
    for child in views_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
    print("已清理 views/ 目录")

for (vschema, vname), cols in columns_map.items():
    safe_name = to_safe_dirname(vname)
    model_dir = models_dir / safe_name
    model_dir.mkdir(parents=True, exist_ok=True)

    # 视图列名本身就是中文描述，将其作为 description
    metadata = {
        "name": safe_name,
        "table_reference": {
            "catalog": "",
            "schema": vschema,
            "table": vname,  # 指向实际的数据库视图名
        },
        "columns": [],
        "cached": False,
        "properties": {
            "description": vname,  # 视图中文名作为模型描述
        },
    }

    for col in cols:
        col_def = {
            "name": col["name"],
            "type": type_cache.get(col["raw_type"], col["raw_type"]),
            "is_calculated": False,
            "not_null": not col["nullable"],
            "is_primary_key": False,
            "properties": {
                "description": col["name"],  # 中文列名自带语义
            },
        }
        metadata["columns"].append(col_def)

    metadata_path = model_dir / "metadata.yml"
    with open(metadata_path, "w", encoding="utf-8") as f:
        yaml.dump(metadata, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    print(f"  生成 models/{safe_name}/metadata.yml ({len(cols)} 列)")

# ---------------------------------------------------------------------------
# 6. 生成空 relationships.yml（视图之间无外键约束）
# ---------------------------------------------------------------------------

rel_path = PROJECT_DIR / "relationships.yml"
with open(rel_path, "w", encoding="utf-8") as f:
    yaml.dump({"relationships": []}, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

print("\n生成 relationships.yml (视图无外键，后续可手动添加)")

# ---------------------------------------------------------------------------
# 7. 执行 wren context build
# ---------------------------------------------------------------------------

print("\n执行 wren context build ...")
wren_exe = PROJECT_DIR / ".venv" / "Scripts" / "wren.exe"
if not wren_exe.exists():
    wren_exe = "wren"
# Windows 下需要 PYTHONUTF8=1 确保 wren 正确读取 UTF-8 文件
env = {**__import__("os").environ, "PYTHONUTF8": "1"}
result = subprocess.run(
    [str(wren_exe), "context", "build"],
    cwd=str(PROJECT_DIR),
    capture_output=True, text=True,
    env=env,
)
print(result.stdout)
if result.stderr:
    print(result.stderr, file=sys.stderr)

if result.returncode == 0:
    print("完成! 语义层已生成到 target/mdl.json")
else:
    print("构建失败，请检查上面的错误信息", file=sys.stderr)
    sys.exit(1)
