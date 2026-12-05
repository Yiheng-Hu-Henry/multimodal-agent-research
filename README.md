# multimodal-agent-research

> 基于多模态大模型的智能体自主任务执行研究

`进行中`

研究多模态大模型作为智能体自主执行任务的能力：从模型选型、推理链路搭建到端到端性能评测。

## 背景

让多模态大模型不止于回答问题，而是自主完成多步任务：需要选对模型、把多模态理解与决策串成可运行的推理链路，并用实测数据回答「跑得通吗、有多快」。

## 研究内容

### 模型选型

面向智能体自主任务执行场景，比较并选择多模态大模型。

### 推理链路

搭建智能体推理链路，让多模态模型能够围绕任务自主推进并完成执行。

### 性能评测

在 GPU 上跑通端到端流程，测量端到端时延。

## 代码

```
src/agent_lab/
  config.py    # ModelSpec / Task
  tools.py     # 工具注册表：calc / wc / lookup
  agent.py     # ReAct 风格循环：解析 TOOL/FINAL、执行工具、统计 token 与端到端时延
  clients.py   # ScriptedPlanner（离线）+ OpenAICompatibleClient（/v1/chat/completions）
  benchmark.py # 模型选型扫描与汇总
  metrics.py   # p50 / p95
tests/         # 12 个单元测试
```

## 运行

```bash
python -m unittest discover -s tests -t .   # 12 个测试
PYTHONPATH=src python -m agent_lab          # 离线跑模型选型扫描
PYTHONPATH=src python -m agent_lab --base-url http://localhost:8000/v1 --served-model <name>
```

默认用 `ScriptedPlanner` 离线走通协议与计费；指定 `--base-url` 后请求任意 OpenAI 兼容服务（vLLM / SGLang 等）。

## 关键词

`多模态大模型` · `智能体` · `自主任务执行` · `模型选型` · `推理链路` · `时延测量`

## 联系

[1185099837@qq.com](mailto:1185099837@qq.com) · [@Yiheng-Hu-Henry](https://github.com/Yiheng-Hu-Henry)
