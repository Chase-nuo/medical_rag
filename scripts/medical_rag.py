"""医学 RAG 系统统一入口 —— 把阶段①~⑧的所有组件打通。

一条命令完成: 环境自检 → (必要时)索引重建 → 查询理解 → 多路召回 → 融合 →
重排序 → 上下文组装 → (证据评估) → 草稿 → (审查) → 终稿 → 后处理 → 答案。

各阶段对应的模块:
    阶段①② 语料与数据分析          docs/RAG数据分析与设计说明.md
    阶段③   文档解析与分割          scripts/build_chunks.py
    阶段④   向量化与索引构建        scripts/embed_chunks.py
    阶段⑤   查询理解与增强          scripts/query_understanding.py
    阶段⑥   多路召回与重排序        scripts/multipath_retriever.py / reranker.py
    阶段⑦   上下文组装与提示工程    scripts/context_assembler.py / medical_prompts.py
    阶段⑧   LLM集成与生成流程      scripts/llm_generator.py / generation_pipeline.py

用法:
    python scripts/medical_rag.py --check                  # 环境自检(秒级)
    python scripts/medical_rag.py --build                  # 重建索引(约2~6分钟)
    python scripts/medical_rag.py "二甲双胍对心血管疾病有何影响？" --fast
    python scripts/medical_rag.py "..." --json out.json
    python scripts/medical_rag.py --demo                   # 启动 Web 演示界面
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
os.environ.setdefault("no_proxy", "localhost,127.0.0.1")

MODEL_RERANK = os.path.join(ROOT, "models", "bge-reranker-base")


# ------------------------------------------------------------ 环境自检
def check_environment() -> dict:
    """逐项检查打通所需的组件是否就位。不通过项给出具体修复命令。"""
    checks = []

    def add(name: str, ok: bool, detail: str = "", fix: str = "") -> None:
        """Tee 辅助: 追加缓冲行。"""
        checks.append({"name": name, "ok": ok, "detail": detail, "fix": fix})

    # 1. 语料与文本块
    chunks = os.path.join(ROOT, "data", "chunks", "chunks_length.parquet")
    add("文本块数据(阶段③)", os.path.exists(chunks),
        "chunks_length.parquet", "python scripts/build_chunks.py")

    # 2. 向量索引
    chroma = os.path.join(ROOT, "data", "chroma")
    add("Chroma 向量索引(阶段④)", os.path.isdir(chroma) and bool(os.listdir(chroma)),
        "data/chroma/", "python scripts/embed_chunks.py --skip-embed")

    # 3. BM25 索引
    bm25_dir = os.path.join(ROOT, "data", "bm25")
    bm25_ok = os.path.isdir(bm25_dir) and any(f.endswith(".pkl") for f in os.listdir(bm25_dir))
    add("BM25 关键词索引(阶段⑥)", bm25_ok, "data/bm25/",
        "python scripts/bm25_index.py --build")

    # 4. 重排序模型
    add("重排序模型 bge-reranker-base(阶段⑥)", os.path.isdir(MODEL_RERANK),
        "models/bge-reranker-base/", "需从 ModelScope 下载(见阶段⑥报告)")

    # 5. Ollama 服务与模型
    try:
        import ollama
        info = ollama.list()
        models = info.get("models", []) if isinstance(info, dict) else info.models
        names = [(m.get("model") if isinstance(m, dict) else getattr(m, "model", "")) or ""
                 for m in models]
        add("Ollama 服务", True, f"在线, 模型 {names}")
        add("嵌入模型 bge-m3(阶段④)", any("bge-m3" in n for n in names),
            "bge-m3", "ollama pull bge-m3")
        add("生成模型 deepseek-r1:7b(阶段⑧)", any("deepseek-r1" in n for n in names),
            "deepseek-r1:7b", "ollama pull deepseek-r1:7b")
    except Exception as e:                               # noqa: BLE001
        add("Ollama 服务", False, f"{type(e).__name__}: {str(e)[:80]}",
            "启动 ollama serve, 并确认 NO_PROXY 已设置")

    ok_all = all(c["ok"] for c in checks)
    return {"all_ok": ok_all, "checks": checks}


def print_checks(res: dict) -> None:
    """人读格式打印自检结果, 缺失项附修复命令。"""
    print("=" * 74)
    print("环境自检（打通所需组件）")
    print("=" * 74)
    for c in res["checks"]:
        mark = "OK" if c["ok"] else "缺失"
        print(f"  [{mark:>2}] {c['name']:<34} {c['detail']}")
        if not c["ok"] and c["fix"]:
            print(f"        修复: {c['fix']}")
    print("-" * 74)
    print("结论:", "全部就绪，可直接查询" if res["all_ok"] else "有缺失项，请先按上面命令补齐")


# ------------------------------------------------------------ 索引重建
def build_indexes() -> None:
    """重建向量索引与 BM25 索引（语料与嵌入已存在时）。"""
    print("[1/2] 重建 Chroma 向量索引（--skip-embed，用已有 npy）", flush=True)
    from embed_chunks import main as _  # noqa: F401  (仅确认模块可导入)
    os.system(f'"{sys.executable}" scripts/embed_chunks.py --skip-embed')
    print("[2/2] 重建 BM25 索引", flush=True)
    os.system(f'"{sys.executable}" scripts/bm25_index.py --build')


# ------------------------------------------------------------ 查询
def run_query(query: str, fast: bool, top_k: int,
              json_out: str | None = None) -> dict:
    """加载 pipeline 执行单条查询并打印结果, 可选 JSON 落盘。"""
    from generation_pipeline import MedicalGenerationPipeline, print_result
    pipe = MedicalGenerationPipeline(use_evaluation=not fast, use_review=not fast,
                                     top_k=top_k)
    t = time.perf_counter()
    r = pipe.generate(query)
    print_result(r)
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 已保存 -> {json_out}")
    return r


def main() -> None:
    """命令行入口: --check 自检 / --build 重建索引 / --demo 演示界面 / 查询。"""
    ap = argparse.ArgumentParser(description="医学 RAG 系统统一入口")
    ap.add_argument("query", nargs="?", default=None, help="医学问题")
    ap.add_argument("--check", action="store_true", help="环境自检")
    ap.add_argument("--build", action="store_true", help="重建索引")
    ap.add_argument("--fast", action="store_true", help="跳过评估与审查(更快)")
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--json", default=None, help="结果写入JSON")
    ap.add_argument("--demo", action="store_true", help="启动 Web 演示界面")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.check:
        print_checks(check_environment())
        return
    if args.build:
        build_indexes()
        return
    if args.demo:
        import uvicorn
        from demo_app import app
        print(f"演示界面: http://127.0.0.1:{args.port}")
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
        return

    query = args.query or "二甲双胍对心血管疾病有何影响？"
    env = check_environment()
    if not env["all_ok"]:
        print_checks(env)
        print("\n存在缺失组件，仍尝试运行（可能在后续步骤失败）。")
    print(f"查询: {query}   模式={'fast' if args.fast else '完整四阶段'}", flush=True)
    run_query(query, fast=args.fast, top_k=args.top_k, json_out=args.json)


if __name__ == "__main__":
    main()
