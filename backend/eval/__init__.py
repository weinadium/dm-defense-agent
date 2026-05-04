"""Day 11-12 evaluation harness (development_guide §7).

5 evaluation tables + 3 ablation matrices, all writing JSON metrics + Langfuse
traces. Modules:

    eval_recall      话术指纹召回 recall@k / MRR
    eval_behavior    消息级行为标 macro-F1 + 主类 P/R
    eval_dialog      对话级人设标 macro-F1 + 主类 P/R
    eval_scam        Hero — 黑产剧本判定 top-1/top-3 + 引用链命中率
    eval_reply       γ 代答接受率 (人工评测脚手架)
    ablation_rag     无 RAG / 单层 / 双层
    ablation_model   DeepSeek / Qwen / GLM
    ablation_embed   Qwen3-Embedding-4B vs bge-m3
    run_eval         CLI 总入口
"""
