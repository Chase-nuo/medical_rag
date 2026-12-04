# 医学文献 RAG 问答系统 —— 项目总览

> 基于 PMC 开放获取语料的检索增强生成（RAG）问答系统，全部组件在**本地 CPU** 上运行
> （无 GPU、无外部 API 付费调用），端到端流程已打通。

---

## 一、这个系统做什么

输入一个医学问题（中英文均可），系统完成：

```
PMC 语料 1020 篇（离线建库, 一次性）
  → 清洗切块（1006 篇 / 27 349 块, 512 token / overlap 64）
  → bge-m3 嵌入（1024 维, 约 4.5 h）
  → Chroma 向量索引 + 自建 BM25 倒排索引

用户查询（在线, 每条）
  → 查询理解与增强（实体/同义扩展/时间过滤/多版本）
  → 多路召回（向量 × 各变体 + BM25 关键词）→ RRF 融合
  → 多准则重排序（相关性 0.6 / 时效 0.25 / 权威 0.15）
  → 上下文组装（Jaccard 去重 / 来源多样化 / token 预算 / 句末截断）
  → 四阶段生成（证据评估 → 答案草稿 → 批判审查 → 最终定稿）
  → 带 [n] 引用 + 来源清单 + 免责声明的答案
```

延迟参考（CPU 实测）：检索约 15~22 s；生成单阶段约 170 s；完整四阶段约 9~11 分钟。

## 二、目录结构

```
medical_rag/
├── README.md                 ← 本文件
├── requirements.txt          ← 依赖清单（Python 3.13）
├── internship_presentation.html
├── scripts/                  ← 全部代码（26 个模块, 见下表）
├── docs/                     ← 各阶段详细报告（含实验数据与踩坑记录）
└── deliverables/             ← 各阶段提交材料（报告/代码/实验结果/日志）
```

## 三、scripts/ 模块对照

| 阶段 | 模块 | 职责 |
|---|---|---|
| ①② 数据与语料 | `fetch_pmc_oa.py` `expand_corpus.py` | PMC OA 语料抓取与扩充 |
| | `analyze_structure.py` `analyze_content.py` `analyze_token_length.py` | 语料结构/内容/长度分析 |
| | `check_ready.py` | 开发环境就绪自检 |
| ③ 解析与分割 | `build_chunks.py` | 解析 → 清洗 → 切块 → 落盘 → 质检 |
| ④ 向量化与索引 | `embed_chunks.py` | 嵌入、灌库、查询封装（断点续跑） |
| | `verify_index.py` | 索引六类质量验证 |
| | `bench_embedding.py` | 嵌入质量基准 |
| ⑤ 查询理解 | `query_understanding.py` | 实体/同义词/过滤条件/多版本 |
| | `bench_query_enhancement.py` | 增强前后对照实验 |
| ⑥ 多路召回 | `bm25_index.py` | 自建 BM25（倒排索引 + CSR） |
| | `multipath_retriever.py` | 向量+关键词双路召回与三种融合 |
| | `reranker.py` | bge-reranker 多准则重排 |
| | `retrieval_pipeline.py` | 检索全流程串联 |
| | `bench_retrieval.py` | 融合/重排/消融/延迟四实验 |
| ⑦ 组装与提示 | `context_assembler.py` | DocumentChunk + ContextAssembler |
| | `medical_prompts.py` | 四阶段提示模板（PromptStage） |
| | `bench_context.py` | 组装器六实验 |
| | `bench_prompts.py` | 模板检查与生成验证 |
| ⑧ LLM 与生成 | `llm_generator.py` | LLM 封装（连接测试/生成/JSON 提取修复/批量） |
| | `generation_pipeline.py` | 六步生成流水线（MedicalGenerationPipeline） |
| | `bench_generation.py` | 完整流程测试与指标日志 |
| 打通 | `medical_rag.py` | **统一入口**（自检/建库/查询/演示） |
| | `demo_app.py` | Web 演示界面（FastAPI，无额外依赖） |

## 四、快速开始

```bash
# 0. 环境（Python 3.13 + Ollama）
pip install -r requirements.txt
ollama pull bge-m3 && ollama pull deepseek-r1:7b

# 1. 自检：确认索引/模型/语料就位
python scripts/medical_rag.py --check

# （缺索引时）2 分钟重建（嵌入向量已存 npy）或全量重建
python scripts/medical_rag.py --build

# 2. 提问（fast 约 3 分钟；去掉 --fast 走完整四阶段约 11 分钟）
python scripts/medical_rag.py "二甲双胍对心血管疾病有何影响？" --fast

# 3. Web 演示界面
python scripts/medical_rag.py --demo        # http://127.0.0.1:8000
```

**两个必须知道的运行参数**（都写在代码默认值里）：

- 调 LLM 必须 `num_ctx=8192`——默认 2048 会**静默截断**上下文
- 生成类调用的 `NO_PROXY=localhost` 必须在创建 client 前设置——Windows 系统代理会把 localhost 请求也发给代理导致连接失败

## 五、详细文档索引

| 阶段 | 报告 |
|---|---|
| ①② 数据分析与设计 | `docs/RAG数据分析与设计说明.md` |
| ③ 文档解析与分割 | `docs/文档解析与分割报告.md` |
| ④ 向量化与索引构建 | `docs/向量化与索引构建报告.md` |
| ⑤ 查询理解与增强 | `docs/查询理解与增强报告.md` |
| ⑥ 多路召回与重排序 | `docs/多路召回与重排序报告.md` |
| ⑦ 上下文组装与提示工程 | `docs/上下文组装与提示工程报告.md` |
| ⑧ 本地 LLM 集成与生成流程 | `docs/本地LLM集成与生成流程报告.md` |

各阶段报告都包含：任务要求逐条落实对照、实验数据、踩坑记录与修复过程。

## 六、已知问题（如实说明）

1. **证据筛选不可复现**：`temperature=0.0` 下，证据评估器三次给出的可用证据编号不同（`5、8、12` / `无` / `3,5,12`），导致答案随证据集变化。目前最影响可用性的一条
2. **四阶段生成有副作用**：终稿补了限定与来源清单，但也引入过误泛化的限定条件、漏掉过完全重复的条目——不是"多跑就更对"
3. **答案事实正确性无自动评判**：没有 (问题, 金标准答案) 标注集，"引用正确 ≠ 陈述正确"，fast 模式曾出现"坏血病""LVEF 射影面积"等术语错误，需医学背景人工评审
4. **权威度是代理指标**：无 JCR 数据，用"期刊在本语料的发文量"代替，存在失效案例（阶段⑥报告 §10）
5. **延迟高**：CPU 上生成 4.8~6.6 tokens/s，thinking 无法关闭（模型权重层面决定）
