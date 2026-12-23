# 系统架构与数据流

## 总体管线（问题 → 方法 → 验证）

```
自然语言问题 + 逐步关系意图 clues
        │
        ▼  src/semantic.py  Guidance（离线蒸馏语义先验 / 可选 LLM API）
   逐步关系先验 P(r | step)
        │
        ▼  src/search.py  A*（含连贯性前瞻）或 MCTS（PUCT）
   Top-K 候选推理路径（≤8 条）
        │
        ▼  src/features.py  5 维特征 + 对比式检索证据
   sem / rel / pop / evidence / contrast，正例链 vs 竞争链
        │
        ▼  src/optimize.py  GA 优化权重与风险阈值；k-shot 逻辑回归校准
   线性打分 → 校准置信度 conf
        │
        ▼  src/pipeline.py  风险决策
   contrast < gamma 或 conf < tau  →  弃答（幻觉拦截）
   否则 → 输出答案 + 完整证据链
```

## 后台与前端

- `src/server.py`：`ThreadingHTTPServer` + `BaseHTTPRequestHandler`，纯标准库。
  - `GET /api/health`：健康检查
  - `GET /api/examples`：测试集查询（仅公开字段，不含答案）
  - `GET /api/stats`：`results/results.json` 的实验结果摘要
  - `POST /api/query`：请求体 `{ "qid": "...", "preset": "full" }`，返回完整推理结果
  - 静态文件：`/`、`/app.js`、`/style.css`
- `web/`：单页前端，零 CDN 依赖，提供查询选择、消融预设切换、推理路径可视化、
  证据与对比分数展示、测试集指标表。
- 推理器按 preset 懒加载并缓存，避免每个请求重复做遗传算法优化。

## 关键设计取舍

1. **语义引导接口化**：默认离线先验保证课程项目零密钥、完全可复现；
   `ApiGuidance` 用标准库 `urllib` 调用 OpenAI 兼容接口，接口签名不变。
2. **遗传算法联合优化**：染色体前 5 维为路径打分权重，第 6 维映射为对比阈值 gamma；
   适应度采用风险厌恶型效用 `hits − 2·hallucination − 0.1·abstention`，
   仅用 k=6 个验证样本计算（小样本设定）。
3. **对比式检索增强**：不把「存在平行边」直接判为幻觉，而是检索「最似是而非的
   竞争证据链」（替代路径 + 同起点替代边），当支持链与竞争链无法区分时弃答。
4. **评测口径**：Hits@1、MRR@3、幻觉率、弃答率、回答精确率、安全效用、
   平均搜索节点与耗时；并用幻觉惩罚系数 λ 与置信阈值 tau 做风险—覆盖权衡分析。
