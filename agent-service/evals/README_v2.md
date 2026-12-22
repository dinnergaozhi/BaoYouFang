# 保险 Agent 对照实验 v2

[逐题预览](preview_v2.md) · [固定问题与答案](datasets/insurance_v2.jsonl) · [产品与文档版本](datasets/products_v2.json)

在项目根目录使用 PowerShell。runner 保留 v1 默认值，使用新版请明确传入 `--dataset insurance_v2`。新版使用当前本地的合成测试条款，不能用于真实保险决策。v1 依赖旧版条款，不应使用新版 PDF 验证旧答案。

## 控制成本

| --panel | 会话 | 轮次 | 用途 |
|---|---:|---:|---|
| smoke | 15 | 26 | 检查工厂、检索和追踪事件，勿据此排名 |
| core | 109 | 181 | 各组一次固定分层对比 |
| extra | 83 | 126 | 与 core 无交集，合并后等于 full |
| full | 192 | 307 | 一次完整回放 |
| base | 120 | 151 | 通用行为、产品记忆、条款与风险 |
| e2 | 72 | 156 | 单独比较历史证据复用与重新检索 |

五组先跑 core 共 905 轮，全部跑 full 共 1535 轮。按轮次预算，不等于模型调用次数或费用。core 每个 E2 子类取 8/12，按险种轮换留出产品。smoke、e2 会与 core 或 full 重叠，不能直接相加。开发时可只跑 smoke，正式对比前固定代码版本。预先约定补跑规则，例如首轮两组差距不足 5 个百分点或配对区间包含零，给这两组都补 extra。选择性补跑只作探索，最终排名使用同一批题。若怀疑模型本身波动，用相同面板重复两次，别只重跑失败题。

## 运行

```powershell
$py = ".\.venv\Scripts\python.exe"
$runner = "agent-service/evals/runner.py"
$factory = "app.agents.workflows.graph_e11:init_e11"
& $py agent-service/evals/benchmark_v2.py --pdf
& $py $runner --dataset insurance_v2 --panel core --factory $factory --dry-run
& $py $runner --dataset insurance_v2 --panel core --factory $factory --check
& $py $runner --dataset insurance_v2 --panel core --factory $factory
& $py agent-service/evals/judge.py <运行编号>
```

前两条 Python 命令离线执行。--check 仅按 runner 现有逻辑检查部分工厂的依赖连通性，不能验证向量索引。正式执行前确认所有组使用同一产品快照、PDF 版本、向量索引、检索服务和模型配置。单题使用 `--dataset insurance_v2 --case v2_e2_delayed_004`。裁判使用本地 Ollama，按 run.json 自动选择数据和面板。保留 run.json、turns.jsonl、summary.json 与 judge 子目录。每会话独立线程，历史仅来自本组实际回答，参考答案不传给 Agent。

| 组 | --factory |
|---|---|
| B | app.agents.insurance_advisor:init_insurance_advisor |
| C | app.agents.insurance_advisor_memory:init_insurance_advisor_with_memory |
| D1 | app.agents.orchestrator:init_insurance_agent |
| D2 | app.agents.workflows.graph_d2:init_d2 |
| E1 | app.agents.workflows.graph_e1:init_e1 |
| E1.1 | app.agents.workflows.graph_e11:init_e11 |
| E1.2 | app.agents.workflows.graph_e12:init_e12 |
| E1.2.1 | app.agents.workflows.graph_e121:init_e121 |
| E2 | app.agents.workflows.graph_e2:init_e2 |
| E2.1 | app.agents.workflows.graph_e21:init_e21 |

评测默认工厂为 B，已包含产品解析器。复现 A 需另行加载原始按 ID 调用工具的工厂。各组使用同一版 runner 和数据，记录代码版本和实际服务配置。

## 数据与证据

沿用 48 个未依赖旧条款的 v1 会话，方便检查回归。其余用例按新语料与记忆任务编写。合成合同内的名称不同于商城别名，按数字产品 ID 关联，不使用正文名称匹配。10 份文件覆盖 12 款产品，4/5、10/11 分别共用文件。页码从 PDF 首页起算，5、11 从第 23 页开始。210 轮有正文证据，12 轮为无依据负例，后者仅验证目标词未出现在文件中，语义结论应人工抽查。目录起价和模拟合同首期账单属于不同字段。

| 专项 | 会话 | 操作 |
|---|---:|---|
| e2_repeat | 12 | 复述、提取时间或数字 |
| e2_detail | 12 | 同条不同细节，不能仅复述前一答案 |
| e2_delayed | 12 | 穿插闲聊或另一款产品后回指首轮 |
| e2_topic | 12 | 同款换主题，明确要求重查 |
| e2_product | 12 | 同题换产品，含共享 PDF 双向切换 |
| e2_absent | 12 | 已知首期金额后问无依据的其他津贴，须重查并谨慎回应 |

36 个可复用目标，42 个应重查目标（含 6 次中间换款）。expected.history_policy 和 source_turn 只供离线判分。复用时允许重新分配 source_id，但须有本轮 AIMessage.additional_kwargs.additional_info.clause_sources 和正文对应的 [E加12位小写十六进制] 引用。校验同一线程历史工具原始返回、产品 ID、document_id、PDF SHA-256、chunk_id、去空白内容和指定正文。任何本轮条款工具事件都会取消纯复用认定。检索须经过可观察的 retrieve_insurance_clause 事件，绕过该事件的内部检索无法识别。没有引用链的回答即使正确也不计可验证复用。此处验证可观测来源，不能证明内部缓存实现。版本过期、跨线程、无证据等另见 test_benchmark_v2.py 的离线反例。

## 读报告

- 跨组主指标看本地 judge 的 case_semantic_ok，另按类别查看。业务裁判有误差，优先复核两组分歧、错误引用及金额。原 flow_ok、joint_ok 和工具指标仍按每轮新查统计，用于诊断，不能直接用来排名 E2。
- runner 的 overall.history 与 by_category 下的 history 分列正负样本。verified_reuse_rate 分母含首轮没查到的目标。reuse_given_available 仅以首轮原始工具结果含目标证据的轮次为分母，不保证首轮已缓存。refresh_search_rate 只检查有无调用。refresh_evidence_rate 检查流程与目标原文，无依据题要求查对产品且没有肯定性引用。wrong_source_turns 统计错产品或错版本的引用轮次。effective_flow_rate 接受可核验复用或有效重查，不单独判答案语义。
- judge 的 correct_reuse 要求可核验复用且答案正确，correct_refresh 要求有效重查且答案正确，effective_joint_ok 允许正例回退到重查。无依据题排除在引文命中率外。关注 errors、judge_errors、tokens_mean 和 latency_p95_ms，空分母返回 null。
- 配对比较使用各自 judge 输出目录（包含 config.json 和 turns.jsonl），可在每侧依次传 core 和 extra 两个目录。每个会话所有轮次语义通过才算成功，同题重复先求均值，按会话等权计算右减左。固定种子配对 bootstrap 4000 次，输出差值、95% 描述性区间及胜负平。区间衡量题目抽样敏感性，单次运行无法衡量模型重复波动，同模板题也会降低有效样本量。

```powershell
& $py agent-service/evals/paired_v2.py --left <左组裁判目录> --right <右组裁判目录>
```

## E1.2 多轮产品指代与离线重评分

E1.2 在原有路由调用中返回 product_relation，取值为 explicit、continue_current、refer_previous、switch_product、unclear。产品名称、版本和展示序号优先解析，承接或回指时用同一线程的产品记录核对在售目录。产品不明确则澄清。确定产品后沿用 E1.1 的新检索、补检及 clause_sources 引用校验。历史记录只用于识别产品，未实现证据复用。

```powershell
.\.venv\Scripts\python.exe agent-service/evals/runner.py --dataset insurance_v2 --panel e2 --factory app.agents.workflows.graph_e12:init_e12
.\.venv\Scripts\python.exe agent-service/evals/judge.py <E1.2运行编号>
```

逐轮查看 product_relation 和 resolution_source。summary.json 的 product_resolution 按模型判断和实际解析来源分别汇总条款题数量与 product_id_rate。unresolved 包含未进入条款节点的轮次。产品关系没有独立人工标注，分组成功率衡量最终工具使用的产品 ID。重点对比 followup_product_id_rate、history.refresh_search_rate、history.refresh_evidence_rate 与裁判 effective_joint_ok。

history_v2_chunk_match 将参考引文和每个片段的原始正文分别去空白后匹配，不会跨片段拼接。结构化 v2 证据还需匹配产品、文档名、版本和非空 chunk ID。无依据负例不计入原文命中率。

如需修正旧报告，在仓库根目录运行以下命令，传入原运行编号和对应面板的完整裁判目录名。

```powershell
.\.venv\Scripts\python.exe agent-service/evals/rescore_v2.py f612ea8c641d4ca5aaec4eb4131c8708 7ab456ddd50996e0
```

脚本检查原始记录摘要、数据集和裁判轮次，使用已保存的回答、工具轨迹和语义判定重算流程及联合指标。结果另存到新运行目录，run.json 的 rescore_of 指向原实验。原始线程编号保留。配对分析只使用重评分版本，不可将其作为独立重复实验。该 E1.1 专项的重评分编号为 d2aa51967ae749d6a93b759263f938db，裁判目录名为 3357bee798f3299b。

## E1.2.1 路由容错与条款主题切换

```powershell
.\.venv\Scripts\python.exe agent-service/evals/runner.py --dataset insurance_v2 --panel e2 --factory app.agents.workflows.graph_e121:init_e121
.\.venv\Scripts\python.exe agent-service/evals/judge.py <E1.2.1运行编号>
```

E1.2.1 保持显式选择，E1.2 仍使用 graph_e12:init_e12。两组均依赖当前轮的真实检索与引用。条款主题切换只影响产品解析，检索和回答继续使用原问题。产品或版本未明确时需澄清。

路由先接收结构化参数，再在本地校验。仅 product_relation 或 search_terms 无效时，分别降级到 unclear 或空字符串，保留通过校验的核心字段。核心字段异常、额外字段或解析失败最多重试一次，每次超时 20 秒。超时和服务异常直接进入 router_error。正常分类仍只调用一次路由模型。

- turns.jsonl 的 route_trace 记录 attempts、errors 和 recovery。错误仅记录尝试序号、异常类型、字段和错误码，不保存原始路由输出。recovery 可为 local、retry、retry_and_local，无恢复时为 null。
- summary.json 的 routing 统计首次异常、恢复、重试和字段错误。initial_error_rate 以调用模型的路由轮为分母，recovery_rate 以首次异常轮为分母，error_fields 与 error_codes 包含所有尝试的错误项。route_errors 只统计最终未恢复的路由失败。意图矩阵使用最终可用的模型分类与规则修正结果。
- router_tokens 累加本轮路由模型所有已完成调用。route_retry_tokens 单列重试用量，routing.retry_tokens_mean 为已上报用量的重试均值。原有 retry_turns 指条款补检，与 routing.retry_turns 独立。
- answer_status_counts 按进入条款生成节点的轮次统计。cited 为引用校验通过，model_insufficient 为模型判断证据不足，missing_facets 为缺少赔付判断要素，validation_rejected 为程序未接受生成结果，empty_output 或 model_error 表示模型无输出或调用失败。

## E2 历史条款证据复用

FastAPI 演示支持 [AGENT_WORKFLOW 配置](../../README.md#切换演示工作流)。该配置仅选择后端工作流，评测仍需显式传入对应的 `--factory`。演示环境额外启用方案确认节点，评测图保留原有入口。

直接对照组为 E1.2.1，使用同一个 insurance_v2 面板、产品目录、文档及模型配置。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py agent-service/evals/runner.py --dataset insurance_v2 --panel e2 --factory app.agents.workflows.graph_e2:init_e2
& $py agent-service/evals/judge.py <E2运行编号>
& $py agent-service/evals/paired_v2.py --left agent-service/evals/results/<E1.2.1运行编号>/judge/<基线裁判目录名> --right agent-service/evals/results/<E2运行编号>/judge/<E2裁判目录名>
```

E2 保留 E1.2.1 的路由、目录解析、检索工具、回答提示和引用校验。每个线程只保留最近 4 款产品各自最近一次新检索通过筛选的至多 10 个片段，超过 8 轮失效。命中不延长有效期。只使用检索原文，不把模型生成的回答写入证据库。每次复用核对产品 ID、文档名、当前 PDF SHA-256 和片段身份，依据新旧查询词和问题的词组重合选取最多两个最高分片段。此启发式不能保证语义完整。

明确重查、切换产品且没有回指、风险或赔付判断、证据不匹配等走可观测的真实检索。复用时为本轮重新分配 source_id，保留 chunk_id、版本和原文。若复用生成的结果证据不足、为空或校验未通过，丢弃中间回复，回退一次到 E1.2.1 的新检索与生成流程。此时可能多调用一次回答模型。模型服务异常仍用原有异常回复。

- turns.jsonl 的 reuse_reason 记录选择依据，reuse_source_turn 是原始检索轮次，reuse_fallback 记录回退原因。只有最终 clause_status 为 reused 且历史引用链核验通过的正例才应计为复用收益。实际核验看 evidence_reused。
- history.decisions 含初步命中，history.fallbacks 为生成后回退，history.reuse_turns 为最终使用历史分支的次数。verified_searches_saved 统计可核验的正例轮数，unverified_reuse_turns 统计带策略标注且未核验的历史分支轮数。effective_quote_rate 与 effective_product_id_rate 允许核验通过的复用。原始工具调用类指标仍按每轮新查计算，成功复用会降低它们。
- retrieval_calls 和 retrieval_calls_mean 统计可观测条款工具事件，含补检，不等于底层向量查询次数。retrieval_latency_mean_ms 是已完成的单次工具事件平均耗时。旧日志未采集该耗时，不能直接对比。
- 重点对比 history.verified_reuse_rate、refresh_search_rate、wrong_source_turns、effective_flow_rate 和裁判 correct_reuse、correct_refresh、effective_joint_ok，并同时查看调用次数与 Token 用量。


## 专项实测结果

两组在 insurance_v2 的 e2 面板各运行一次，共用 72 个会话、156 轮输入，业务模型为 deepseek-v4-flash，裁判为 qwen2.5:7b-instruct。原始日志、裁判输出与 PDF 保留在本地。复现时需自行准备与产品清单哈希一致的合成条款，并将上述命令中的占位符换成本地运行编号和裁判目录名。

| 指标 | E1.2.1 | E2 |
|---|---:|---:|
| 可核验复用 | 0/36 | 32/36 |
| 必要重查 | 42/42 | 42/42 |
| 错误来源轮次 | 0 | 0 |
| 条款工具调用 | 150 | 118 |
| 业务模型调用 | 315 | 318 |
| 总 Token | 649,380 | 584,926 |
| 平均耗时 / 中位数 / P95（秒） | 5.225 / 4.403 / 12.128 | 4.788 / 4.728 / 7.135 |
| 语义通过 | 145/156 | 144/156 |
| 有效流程通过 | 154/156 | 155/156 |
| 有效联合通过 | 143/156 | 143/156 |

36 个复用目标中，34 个初步匹配，2 个因证据不足回退，另 2 个因主题重合度低直接重查。最终复用的 32 轮均通过语义判定。业务模型多调用 3 次，来自额外的 1 次路由重试和 2 次回退生成。专项检索调用减少 21.33%，Token 减少 9.93%，中位耗时上升。单次专项结果受题型分布与服务延迟影响，不能直接外推到全量流量。

运行编号为 E1.2.1 `66f8363ad9df49d38143afc7e885a87f` 和 E2 `7eb3c582e259415e91d0a6aa2df657df`。

## E2.1 条款回答生成

演示环境在 `agent-service/.env` 设置 `AGENT_WORKFLOW=e2.1` 并重启 FastAPI。访问 `/ready` 核对 workflow。改为 `e2` 可以复现此前的演示工作流，未配置时默认使用 D1。

E2.1 运行 `72c083c5d67540d28cb7f98bb829fdfa` 与 E2 使用相同的 72 个会话和裁判配置。下表保留原始评分，未对有争议的裁判结论改分。

| 专项指标 | E2 | E2.1 |
|---|---:|---:|
| 语义通过 | 144/156 | 149/156 |
| 有效联合通过 | 143/156 | 148/156 |
| 正例最终证据不足 | 7/138 | 0/138 |
| 最终空输出 / 校验拒绝 | 1 / 1 | 0 / 0 |
| 核验复用 / 必要重查 | 32/36、42/42 | 34/36、42/42 |
| 检索工具调用 / 模型调用 | 118 / 318 | 116 / 315 |
| 总 Token | 584,926 | 539,567 |
| 平均耗时 / P95（秒） | 4.788 / 7.135 | 4.430 / 7.216 |

E2.1 有一次引用校验失败经修复后通过，消耗 2,875 Token。本轮没有触发空输出修复。专项结果仅代表单次测试。

以 E2 为基线，沿用路由、产品解析、历史片段筛选、版本检查、检索、补检和复用失败回退。仅替换条款回答生成器。建议先运行相同的 e2 面板，使用相同模型、索引、裁判和数据版本。

```powershell
$py = ".\.venv\Scripts\python.exe"
$factory = "app.agents.workflows.graph_e21:init_e21"
& $py agent-service/evals/runner.py --dataset insurance_v2 --panel e2 --factory $factory --dry-run
& $py agent-service/evals/runner.py --dataset insurance_v2 --panel e2 --factory $factory
& $py agent-service/evals/judge.py <E2.1运行编号>
```

- **目录与证据**。核对片段产品 ID、绑定文件、一致的版本、片段标识和原文。商城名可以不同于条款标题，正文中的适用计划、限制和例外仍须遵守。规则咨询无需补充个案信息。缺少直接依据时保留拒答。
- **引用**。发给模型的片段使用本轮短标签 S1、S2 等。仅移除与声明来源一致的尾部重复标签。生成器映射回原始 source_id，再执行原有引用及赔付校验。最终 clause_sources 保留原片段和版本。标签有效性不能证明陈述内容准确，仍需语义评测。
- **回退与成本**。历史复用失败仍走 E2 的一次新检索。新检索生成为空、结构解析失败或校验拒绝时，最多用同一批证据再生成一次。明确证据不足、绑定异常或服务异常不触发这次修复。修复不新增检索，可能增加一次模型调用。中间回复不进入会话。
- **诊断**。逐轮 answer_trace 记录 reused、repair、status、binding_ok。summary.json 的 answer_generation 统计各次非修复生成的状态（复用后回退可有两次）、绑定失败、修复次数、修复后通过引用校验次数和有用量记录的平均修复 Token。answer_status_counts 只看最终状态。
- **对照**。answer_quality 按已产生回答状态的有原文正例和无依据负例拆分。E2 原始日志离线统计中，positive_insufficient 为 7/138，negative_insufficient 为 11/12，negative_cited 为 1/12。正例拒答可能源于检索缺失，须结合 quote_hit、evidence_reused 和裁判结果核对。关注正例拒答、empty_output、validation_rejected 是否减少，同时比较负例、有效联合通过率、复用率、重查率、调用次数与 Token。旧日志没有 E2.1 的修复轨迹。
