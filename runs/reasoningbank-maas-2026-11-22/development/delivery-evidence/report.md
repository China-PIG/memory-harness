# ReasoningBank 开发集证据审计

按题目 × 种子统计。证据来自数据集标注和最终模型输入。重放没有对应的任务得分。

| 种子 | 交付 | 快照 / 计划 | 支持会话命中 | 支持会话可见 | 全部支持会话命中 / 可见（题） | 标注轮次完整 | 全部标注轮次齐全但答错 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | original | 12/12 | 15/18 | 7/18 | 9/11 · 4/11 | 7/17 | 0/3 |
| 42 | prefix-and-passages-v1 | 12/12 | 15/18 | 15/18 | 9/11 · 9/11 | 10/17 | 0/0 |
| 42 | multi-passages-v1 | 12/12 | 15/18 | 15/18 | 9/11 · 9/11 | 14/17 | 0/0 |
| 43 | original | 12/12 | 15/18 | 7/18 | 9/11 · 4/11 | 7/17 | 0/4 |
| 43 | prefix-and-passages-v1 | 12/12 | 15/18 | 15/18 | 9/11 · 9/11 | 10/17 | 0/0 |
| 43 | multi-passages-v1 | 12/12 | 15/18 | 15/18 | 9/11 · 9/11 | 14/17 | 0/0 |

原生拒答题正确 2，错误 0，未知 0。

| 题号 | 种子 | 交付 | 记忆字符 | 标注证据缺失 | 新增 / 丢失轮次 | QA |
| --- | --- | --- | ---: | --- | --- | --- |
| 6aeb4375_abs | 42 | original | 12000 | — | — | 1.0 |
| 6aeb4375_abs | 42 | prefix-and-passages-v1 | 8657 | — | 0 / 0 | — |
| 6aeb4375_abs | 42 | multi-passages-v1 | 11972 | — | 0 / 0 | — |
| 6aeb4375_abs | 43 | original | 12000 | — | — | 1.0 |
| 6aeb4375_abs | 43 | prefix-and-passages-v1 | 8657 | — | 0 / 0 | — |
| 6aeb4375_abs | 43 | multi-passages-v1 | 11972 | — | 0 / 0 | — |
| gpt4_2ba83207 | 42 | original | 12000 | history-31 not_delivered, history-33 not_delivered, history-49 not_delivered | — | 0.0 |
| gpt4_2ba83207 | 42 | prefix-and-passages-v1 | 7804 | history-31/1 absent | 2 / 0 | — |
| gpt4_2ba83207 | 42 | multi-passages-v1 | 11994 | — | 3 / 0 | — |
| gpt4_2ba83207 | 43 | original | 12000 | history-31 not_delivered, history-33 not_delivered, history-49 not_delivered | — | 0.0 |
| gpt4_2ba83207 | 43 | prefix-and-passages-v1 | 7804 | history-31/1 absent | 2 / 0 | — |
| gpt4_2ba83207 | 43 | multi-passages-v1 | 11994 | — | 3 / 0 | — |
| 7161e7e2 | 42 | original | 12000 | — | — | 1.0 |
| 7161e7e2 | 42 | prefix-and-passages-v1 | 6762 | history-12/14 absent | 0 / 1 | — |
| 7161e7e2 | 42 | multi-passages-v1 | 11979 | — | 0 / 0 | — |
| 7161e7e2 | 43 | original | 12000 | — | — | 1.0 |
| 7161e7e2 | 43 | prefix-and-passages-v1 | 6762 | history-12/14 absent | 0 / 1 | — |
| 7161e7e2 | 43 | multi-passages-v1 | 11979 | — | 0 / 0 | — |
| 195a1a1b | 42 | original | 12000 | history-46 not_delivered | — | 0.0 |
| 195a1a1b | 42 | prefix-and-passages-v1 | 6832 | history-46/5 absent | 0 / 0 | — |
| 195a1a1b | 42 | multi-passages-v1 | 11947 | history-46/5 absent | 0 / 0 | — |
| 195a1a1b | 43 | original | 12000 | history-46 not_delivered | — | 0.0 |
| 195a1a1b | 43 | prefix-and-passages-v1 | 6832 | history-46/5 absent | 0 / 0 | — |
| 195a1a1b | 43 | multi-passages-v1 | 11947 | history-46/5 absent | 0 / 0 | — |
| 001be529 | 42 | original | 12000 | history-43 not_delivered | — | 0.0 |
| 001be529 | 42 | prefix-and-passages-v1 | 4973 | — | 1 / 0 | — |
| 001be529 | 42 | multi-passages-v1 | 10904 | — | 1 / 0 | — |
| 001be529 | 43 | original | 12000 | history-43 not_delivered | — | 0.0 |
| 001be529 | 43 | prefix-and-passages-v1 | 4973 | — | 1 / 0 | — |
| 001be529 | 43 | multi-passages-v1 | 10904 | — | 1 / 0 | — |
| gpt4_68e94288 | 42 | original | 12000 | history-32 recall_miss, history-35 recall_miss | — | 0.0 |
| gpt4_68e94288 | 42 | prefix-and-passages-v1 | 8346 | history-32 recall_miss, history-35 recall_miss | 0 / 0 | — |
| gpt4_68e94288 | 42 | multi-passages-v1 | 10858 | history-32 recall_miss, history-35 recall_miss | 0 / 0 | — |
| gpt4_68e94288 | 43 | original | 12000 | history-32 recall_miss, history-35 recall_miss | — | 0.0 |
| gpt4_68e94288 | 43 | prefix-and-passages-v1 | 8346 | history-32 recall_miss, history-35 recall_miss | 0 / 0 | — |
| gpt4_68e94288 | 43 | multi-passages-v1 | 10858 | history-32 recall_miss, history-35 recall_miss | 0 / 0 | — |
| a1eacc2a | 42 | original | 12000 | history-17 not_delivered, history-31 not_delivered | — | 0.0 |
| a1eacc2a | 42 | prefix-and-passages-v1 | 9457 | history-31/1 absent | 1 / 0 | — |
| a1eacc2a | 42 | multi-passages-v1 | 11944 | — | 2 / 0 | — |
| a1eacc2a | 43 | original | 12000 | history-17 not_delivered, history-31 not_delivered | — | 0.0 |
| a1eacc2a | 43 | prefix-and-passages-v1 | 9457 | history-31/1 absent | 1 / 0 | — |
| a1eacc2a | 43 | multi-passages-v1 | 11944 | — | 2 / 0 | — |
| 099778bb | 42 | original | 12000 | history-7 not_delivered | — | 0.0 |
| 099778bb | 42 | prefix-and-passages-v1 | 8654 | — | 1 / 0 | — |
| 099778bb | 42 | multi-passages-v1 | 11985 | — | 1 / 0 | — |
| 099778bb | 43 | original | 12000 | history-7 not_delivered | — | 0.0 |
| 099778bb | 43 | prefix-and-passages-v1 | 8654 | — | 1 / 0 | — |
| 099778bb | 43 | multi-passages-v1 | 11985 | — | 1 / 0 | — |
| 1568498a | 42 | original | 12000 | — | — | 1.0 |
| 1568498a | 42 | prefix-and-passages-v1 | 5739 | history-5/20 absent | 0 / 1 | — |
| 1568498a | 42 | multi-passages-v1 | 11962 | — | 0 / 0 | — |
| 1568498a | 43 | original | 12000 | — | — | 1.0 |
| 1568498a | 43 | prefix-and-passages-v1 | 5739 | history-5/20 absent | 0 / 1 | — |
| 1568498a | 43 | multi-passages-v1 | 11962 | — | 0 / 0 | — |
| 38146c39 | 42 | original | 12000 | — | — | — |
| 38146c39 | 42 | prefix-and-passages-v1 | 7046 | — | 0 / 0 | — |
| 38146c39 | 42 | multi-passages-v1 | 11918 | — | 0 / 0 | — |
| 38146c39 | 43 | original | 12000 | — | — | 1.0 |
| 38146c39 | 43 | prefix-and-passages-v1 | 7046 | — | 0 / 0 | — |
| 38146c39 | 43 | multi-passages-v1 | 11918 | — | 0 / 0 | — |
| 4100d0a0 | 42 | original | 12000 | — | — | 1.0 |
| 4100d0a0 | 42 | prefix-and-passages-v1 | 4477 | — | 0 / 0 | — |
| 4100d0a0 | 42 | multi-passages-v1 | 3012 | — | 0 / 0 | — |
| 4100d0a0 | 43 | original | 12000 | — | — | 1.0 |
| 4100d0a0 | 43 | prefix-and-passages-v1 | 4477 | — | 0 / 0 | — |
| 4100d0a0 | 43 | multi-passages-v1 | 3012 | — | 0 / 0 | — |
| 08f4fc43 | 42 | original | 12000 | history-28 recall_miss | — | — |
| 08f4fc43 | 42 | prefix-and-passages-v1 | 7425 | history-28 recall_miss | 0 / 0 | — |
| 08f4fc43 | 42 | multi-passages-v1 | 11952 | history-28 recall_miss | 0 / 0 | — |
| 08f4fc43 | 43 | original | 12000 | history-28 recall_miss | — | — |
| 08f4fc43 | 43 | prefix-and-passages-v1 | 7425 | history-28 recall_miss | 0 / 0 | — |
| 08f4fc43 | 43 | multi-passages-v1 | 11952 | history-28 recall_miss | 0 / 0 | — |

逐条证据与轨迹见 [evidence.json](evidence.json)。
