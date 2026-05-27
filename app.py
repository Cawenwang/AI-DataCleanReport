import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO
from openai import OpenAI
import json
import hashlib
import os

# ---------- 配置 ----------
st.set_page_config(page_title="AI数据清洗助手", layout="wide")
st.title("🧹 AI数据清洗 + 智能报告生成")

# ---------- 缓存工具 ----------
CACHE_FILE = "api_cache.json"

def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_cache(cache):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

def cache_key(sample, col_info, instruction):
    raw = f"{sample}|{col_info}|{instruction}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()

# ---------- 合并单元格处理工具 ----------
@st.cache_data(show_spinner=False)
def detect_merged_columns(_df):
    merged_cols = []
    for col in _df.columns:
        series = _df[col].astype(str).str.strip()
        is_empty = series.eq("") | series.eq("nan") | series.eq("None")
        if is_empty.any() and (~is_empty).any():
            transitions = is_empty.astype(int).diff().fillna(0).abs()
            if transitions.sum() >= 2:
                merged_cols.append(col)
    return merged_cols

def auto_fill_all_merged(_df):
    df = _df.copy()
    df = df.replace(r'^\s*$', pd.NA, regex=True)
    df = df.replace('nan', pd.NA).replace('None', pd.NA)
    df = df.replace('', pd.NA)
    df = df.ffill()
    df = df.fillna("")
    return df

def merge_rows_by_group(_df, group_col, value_col, sep=" / "):
    df = _df.copy()
    grouped = df.groupby(group_col, as_index=False)[value_col].apply(
        lambda x: sep.join(x.dropna().astype(str).unique())
    )
    grouped.columns = [group_col, f"{value_col}_汇总"]
    return grouped

# ---------- API 服务商选择 ----------
TRIAL_FILE = "trial_count.json"
TRIAL_LIMIT = 5
DEFAULT_DEEPSEEK_KEY = "sk-694ce320f72347cab4bc0e3b86cbf43d"

def get_trial_count():
    if os.path.exists(TRIAL_FILE):
        with open(TRIAL_FILE, "r", encoding="utf-8") as f:
            return json.load(f).get("count", 0)
    return 0

def increment_trial():
    count = get_trial_count() + 1
    with open(TRIAL_FILE, "w", encoding="utf-8") as f:
        json.dump({"count": count}, f)

st.sidebar.header("⚙️ API 设置")
api_choice = st.sidebar.selectbox("选择 API 服务商", ["DeepSeek", "OpenAI"], index=0)

if api_choice == "DeepSeek":
    trial_used = get_trial_count()
    remaining = max(0, TRIAL_LIMIT - trial_used)
    st.sidebar.caption(f"试用额度：剩余 {remaining}/{TRIAL_LIMIT} 次（不填 Key 则使用系统试用额度）")
    user_key = st.sidebar.text_input(
        "DeepSeek API Key（可选，填自己的 Key 不限次数）",
        value="",
        type="password",
        key="ds_key",
        help="留空使用系统默认试用 Key（最多 5 次）"
    )
    # 用户填了用用户的，否则用系统默认（服务端持有，不暴露到前端）
    api_key = user_key if user_key.strip() else DEFAULT_DEEPSEEK_KEY
    base_url = "https://api.deepseek.com"
    model = "deepseek-chat"
else:
    api_key = st.sidebar.text_input("OpenAI API Key", type="password", key="oa_key")
    base_url = None
    model = "gpt-4o-mini"

# ---------- 侧边栏：上传与基础操作 ----------
st.sidebar.header("1️⃣ 上传数据")
uploaded_file = st.sidebar.file_uploader("上传CSV或Excel文件", type=["csv", "xlsx"])

if uploaded_file is not None:
    # 读取文件
    if uploaded_file.name.endswith('.csv'):
        for enc in ['utf-8', 'gbk', 'gb2312', 'latin-1']:
            try:
                df = pd.read_csv(uploaded_file, encoding=enc)
                break
            except (UnicodeDecodeError, UnicodeError):
                uploaded_file.seek(0)
    else:
        from openpyxl import load_workbook
        from tempfile import TemporaryFile

        wb = load_workbook(uploaded_file)
        ws = wb.active

        # 记录所有合并区域，统一取消合并
        merges = []
        for m in list(ws.merged_cells.ranges):
            merges.append((m.min_row, m.min_col, m.max_row, m.max_col,
                          ws.cell(m.min_row, m.min_col).value))
        for m in list(ws.merged_cells.ranges):
            ws.unmerge_cells(str(m))

        # 统一展开填充所有合并区域
        for (r1, c1, r2, c2, val) in merges:
            if val is not None:
                for r in range(r1, r2 + 1):
                    for c in range(c1, c2 + 1):
                        ws.cell(r, c).value = val

        # 存为临时文件，header=None 不假定首行为表头
        with TemporaryFile(suffix='.xlsx') as tmp:
            wb.save(tmp)
            tmp.seek(0)
            wb.close()
            df = pd.read_excel(tmp, header=None)

        # 用 Excel 列标（A, B, C…）命名列
        def _col_letter(n):
            s = ""
            while n >= 0:
                s = chr(65 + n % 26) + s
                n = n // 26 - 1
            return s
        df.columns = [_col_letter(i) for i in range(len(df.columns))]

    # 剔除全为空的列
    empty_cols = [c for c in df.columns if df[c].apply(lambda x: str(x).strip()).eq("").all()]
    df = df.drop(columns=empty_cols)

    # 空单元格显示为空白，不显示 None/nan
    df = df.fillna("")

    st.subheader("📊 原始数据（前10行）")
    st.dataframe(df.head(10))

    # 基础清洗选项（自动执行）
    st.sidebar.header("2️⃣ 自动清洗")
    if st.sidebar.checkbox("去除重复行"):
        df = df.drop_duplicates()
        st.success("已去除重复行")
    if st.sidebar.checkbox("填充缺失值"):
        df = df.replace("", pd.NA).fillna(0).fillna("")
        st.success("缺失值已填充为0")

    if st.sidebar.button("🧠 智能推断列类型"):
        converted = []
        for col in df.columns:
            if df[col].dtype == 'object':
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    converted.append(col)
                except Exception:
                    pass
        if converted:
            st.success(f"已转换 {len(converted)} 列: {', '.join(converted)}")
        else:
            st.info("没有可转换的列")

    # ---------- 合并单元格处理 ----------
    st.sidebar.header("3️⃣ 合并单元格处理")

    if st.sidebar.button("🔍 检测合并单元格"):
        merged_cols = detect_merged_columns(df)
        if merged_cols:
            st.warning(f"检测到 {len(merged_cols)} 列可能存在合并单元格：{', '.join(merged_cols)}")
        else:
            st.info("未检测到明显的合并单元格模式")

    if st.sidebar.button("⚡ 一键智能清洗"):
        df_before = df.copy()
        df = auto_fill_all_merged(df)
        filled = (df_before.isna().sum().sum() - df.isna().sum().sum())
        st.success(f"已完成合并单元格填充，消除 {filled} 个空值")
        st.dataframe(df.head(10))

    # 按分组键合并属性
    st.sidebar.caption("— 按分组键合并属性 —")
    group_col = st.sidebar.selectbox("分组列（如SKU）", df.columns, key="group_col")
    val_col = st.sidebar.selectbox("合并值列（如属性）", df.columns, key="val_col")
    if st.sidebar.button("📦 按分组合并属性"):
        if group_col == val_col:
            st.error("分组列和合并值列不能相同")
        else:
            result = merge_rows_by_group(df, group_col, val_col)
            st.subheader(f"📦 {group_col} → {val_col} 汇总")
            st.dataframe(result)
            csv = result.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ 下载汇总结果", csv, f"{group_col}_{val_col}_汇总.csv", "text/csv")

    # ---------- 自然语言指令核心功能 ----------
    st.header("✨ 用自然语言处理数据")
    instruction = st.text_area("输入指令，例如：",
                                "按『商品名称』汇总『销售额』，并计算每个商品的占比",
                                height=100)

    if st.button("🚀 执行指令", type="primary"):
        if not api_key:
            st.error("请先在侧边栏输入 API Key")
        else:
            with st.spinner("AI正在理解并处理数据..."):
                try:
                    sample = df.head(20).to_string()
                    col_info = df.dtypes.to_string()
                    key = cache_key(sample, col_info, instruction)
                    cache = load_cache()

                    if key in cache:
                        code = cache[key]
                        st.info("🎯 命中缓存，跳过API调用")
                    else:
                        prompt = f"""
                        你是一个数据分析专家。用户有一个Pandas DataFrame，列信息如下：
                        {col_info}

                        数据样本（前20行）：
                        {sample}

                        用户的指令是：{instruction}

                        请生成完成该指令的Python代码（仅代码，不要其他解释）。
                        要求：
                        1. 代码中必须使用变量名 `df` 作为输入DataFrame
                        2. 结果保存在变量 `result_df` 中（也是一个DataFrame）
                        3. 如果指令涉及计算占比或汇总，确保结果清晰
                        4. 代码必须可执行，不依赖未定义的变量
                        5. 禁止硬编码列名和列数，始终使用 df.columns 或动态方式引用列
                        """

                        if base_url:
                            client = OpenAI(api_key=api_key, base_url=base_url)
                        else:
                            client = OpenAI(api_key=api_key)

                        response = client.chat.completions.create(
                            model=model,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=0.2
                        )
                        code = response.choices[0].message.content

                        if api_choice == "DeepSeek" and not user_key.strip():
                            increment_trial()
                            remaining = max(0, TRIAL_LIMIT - get_trial_count())
                            st.info(f"试用次数剩余 {remaining}/{TRIAL_LIMIT}")

                        cache[key] = code
                        save_cache(cache)

                    if "```python" in code:
                        code = code.split("```python")[1].split("```")[0]
                    elif "```" in code:
                        code = code.split("```")[1].split("```")[0]

                    st.code(code, language="python")

                    local_vars = {"df": df}
                    try:
                        exec(code, globals(), local_vars)
                    except Exception as e:
                        # 执行失败时清除这条缓存，方便用户重试
                        cache.pop(key, None)
                        save_cache(cache)
                        st.error(f"代码执行失败：{e}\n\n可尝试重新点击执行按钮重试。")
                        st.stop()
                    result_df = local_vars.get("result_df", df)

                    st.subheader("📈 处理结果")
                    st.dataframe(result_df)

                    if st.button("📊 生成简单图表（基于结果的前两列数值）"):
                        numeric_cols = result_df.select_dtypes(include='number').columns
                        if len(numeric_cols) >= 2:
                            fig, ax = plt.subplots()
                            ax.bar(result_df[numeric_cols[0]].astype(str), result_df[numeric_cols[1]])
                            plt.xticks(rotation=45)
                            st.pyplot(fig)
                        else:
                            st.info("结果中数值列不足两列，无法生成图表")

                    csv = result_df.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇️ 下载结果CSV", csv, "cleaned_report.csv", "text/csv")

                except Exception as e:
                    st.error(f"执行失败：{e}")

    # ---------- 一键生成PPT报告（简化版） ----------
    st.header("📑 一键生成PPT报告（实验性）")
    if st.button("生成PPT报告"):
        try:
            from pptx import Presentation
            from pptx.util import Inches

            prs = Presentation()
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            title = slide.shapes.title
            title.text = "数据清洗报告"

            rows, cols = min(10, len(df)), len(df.columns)
            table = slide.shapes.add_table(rows+1, cols, Inches(0.5), Inches(1.5), Inches(9), Inches(4)).table
            for i, col in enumerate(df.columns):
                table.cell(0, i).text = str(col)
            for i in range(rows):
                for j in range(cols):
                    val = df.iloc[i, j]
                    table.cell(i+1, j).text = "" if pd.isna(val) else str(val)

            ppt_buffer = BytesIO()
            prs.save(ppt_buffer)
            ppt_buffer.seek(0)
            st.download_button("⬇️ 下载PPT报告", ppt_buffer, "report.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation")
        except ImportError:
            st.error("需要安装python-pptx库，请运行：pip install python-pptx")
        except Exception as e:
            st.error(f"PPT生成失败：{e}")

else:
    st.info("👈 请先从左侧上传CSV或Excel文件")
