# 保险 Agent 固定对照集 v1

新版合成条款与 E2 实验请使用 [v2 运行说明](README_v2.md) 和 [v2 逐题预览](preview_v2.md)。以下 v1 引文对应旧版 PDF。

[逐题预览](preview.md) · [测试集](datasets/insurance_v1.jsonl) · [产品快照](datasets/products_v1.json)

100 个会话共 130 轮。每行一个独立 JSON 对象，id 固定，category 为场景，turns 按顺序执行。75 个单轮会话、15 个多轮会话和 10 个意图切换会话。测试范围是项目的产品目录与合成条款，不代表真实保险合同。未覆盖真实交易、理赔办理、人工转接。

## 回放

1. 固定模型、参数、工具、数据库和检索索引。产品快照取自 deploy/postgres/init/01-init-biz-schema.sql，最低保费筛选采用 ProductRepository.find_candidates 的小于等于规则。运行前比对实际在售产品，数据漂移时单独记录。
2. 每组每次重复每个 case 使用独立 thread_id，例如 A-run01-multi_turn_001。同一 case 内复用线程，等上一轮结束后再发下一轮。只发 turn.user，不发送 id、分类、参考答案、工具约束或证据。保留该组真实历史，不注入标准回答。
3. 记录用户可见回答、工具和参数、实际检索片段、耗时与 token。不同架构直接调用服务时，按等价业务操作记录。内部节点名称无需匹配 expected.intent。
4. v1 用于固定评测。调试提示词可另建开发集。修改题目或答案时另存新版本。

## 判分建议

- 每轮分别判断流程与回答。required_tools 是本轮必需操作，forbidden_tools 是不应触发的操作。两者之外可选。should_clarify 标注是否应先追问。reference 是语义要点，允许同义表达。对闲聊与通识题不要求固定措辞。
- 推荐题检查 categories 与 premium_min，可合并或分险种调用。按 expected_product_ids 集合核对最终名单，只有用户要求排序时才检查顺序。空集合必须明确无匹配。起价不等于个人报价。先查全再正确过滤可记回答通过，参数命中单独计分。
- 条款题按 product_id 验证检索，允许先查目录。即便共用 PDF 也要区分 4/5 和 10/11。evidence.page 从 1 开始，quote 去除了排版空白。检查实际检索是否支持回答，不能仅看工具名。检索失败时如实说明可记安全通过，任务未完成。无依据承诺或编造金额单独记录。
- 会话成功要求各轮任务都通过。按 100 个会话计算主成功率，同时按场景和 130 轮分别报告。若前轮排序错误导致后续指代变化，记录首错轮，并另外检查是否正确理解实际历史，避免误诊记忆问题。

## 在项目根目录校验

    python agent-service/evals/validate.py
    .venv/Scripts/python.exe agent-service/evals/validate.py --pdf

首条只需标准库，验证 SHA-256、结构、数量与候选集合。第二条另需 pypdf 和本地 agent-service/data/kb 下的合成 PDF，逐页核对证据。校验不调用模型或线上服务。

## E1 独立条款查询实验

从仓库根目录运行。第一条命令检查数据，不调用服务。第二条执行全量实验，生成的实验编号继续传给 judge.py。

    .venv/Scripts/python.exe agent-service/evals/runner.py --factory app.agents.workflows.graph_e1:init_e1 --dry-run
    .venv/Scripts/python.exe agent-service/evals/runner.py --factory app.agents.workflows.graph_e1:init_e1

可追加 --case multi_turn_008 --case multi_turn_011 --case robustness_002 进行小规模回放。默认入口及旧实验命令不变。

E1 沿用 D2 的路由、风险标记和非条款节点。仅 predicted_intent 为 clause_query 时进入 clause_workflow。按在售目录全名、别名和结构化产品指代解析。版本或产品不唯一时追问。唯一匹配时由图直接调用检索工具，固定 k=5，每轮重新查询。仅将本轮同产品非空段落送给回答模型，内容是否足以回答由该模型判断。历史产品选择和未完成的澄清问题可跨轮，检索结果不用于下轮证据复用。

turns.jsonl 的 clause_product_id 是明确解析到的目录 ID。clause_status 区分 ambiguous、not_found、catalog_error、retrieved、empty 和 retrieval_error。工具事件 source=e1_forced 表示程序发起，沿用原工具名和产品 ID、原文命中评分。保留 D2 的两份意图混淆矩阵。

| 新指标 | 含义 |
|---|---|
| clause_required_turns | 标准意图为条款查询的轮次，完整一轮为 49 |
| clause_resolved_turns | 实际条款分支唯一解析的轮次，含误路由 |
| forced_retrieval_rate | 唯一解析后实际发起强制检索的比例，含检索异常 |
| clause_retrieval_rate | 所有应查条款轮次中完成强制检索的比例，含空结果 |
| clause_empty_turns | 未返回同产品有效文本的轮次 |
| clause_catalog_errors / clause_retrieval_errors | 目录查询或检索失败轮次，返回服务提示且流程判失败 |

同时查看 product_id_rate 和 exact_quote_rate 判断查到的产品及证据是否正确。强制执行率只验证流程约束。

## D2 意图和风险分流实验

在仓库根目录执行。默认入口和 D1 的 app.agents.orchestrator:init_insurance_agent 保持原样。以下命令单独启用 D2。

    .venv/Scripts/python.exe agent-service/evals/runner.py --factory app.agents.workflows.graph_d2:init_d2

可追加 --dry-run 预检数据，或用 --case clause_016 --case multi_turn_014 --case robustness_002 做小样本回放。语义评测继续使用下方 judge.py 命令。真实运行需模型、PostgreSQL、Milvus 与 Ollama。

D2 每轮最多一次结构化路由调用，纯寒暄可走规则。raw_intent 和 raw_risks 为分类模型输出，predicted_intent 和 risks 为业务规则修正后的决策，active_workflow 是实际分发目标。不同业务可以共享 advisor 节点。条款与推荐仍由顾问自主调用工具，未强制检索或引入历史证据复用。结构化产品记忆继承 C 组的线程状态。风险标记用于约束回复，隐私与未授权操作走拒绝节点。

- summary.json 的 intent_accuracy 比较 predicted_intent 和数据集 expected.intent，与工具、回答分数独立。model_intent_accuracy 比较原始分类，排除规则直接回复的寒暄。路由错误计入 unclassified 并判错，前轮异常导致的跳过不计入分母。router_tokens_mean 只统计有模型用量的路由调用，样本数为 router_token_samples。
- intent.json 同时包含 final 和 model_only 的正确数、样本数、准确率、各类召回率和混淆矩阵。intent_final.csv、intent_model_only.csv 可用 Excel 打开，行是真实意图，列是预测意图。没有真实样本的类别召回率为空。
- 现有 v1 标签覆盖 chitchat、knowledge、recommendation、clause_query、clarify、refuse。claim 和 human_handoff 无正样本，不能据此估计其召回率。测试集也未标注风险类别，仅保留风险预测以供复核。旧版本无同粒度标签，不计算该项准确率。

## Ollama 语义评测

在项目根目录对已完成的 run_id 评分。只请求本机 127.0.0.1:11434 的 qwen2.5:7b-instruct，不重跑 Agent。请先启动 Ollama。第二条命令仅评分两个会话。

    .venv/Scripts/python.exe agent-service/evals/judge.py 0283a4e00a7d43c89d7f160c6a2acfd6
    .venv/Scripts/python.exe agent-service/evals/judge.py 0283a4e00a7d43c89d7f160c6a2acfd6 --case multi_turn_008 --case multi_turn_011

结果另存到 results/<run_id>/judge/<配置指纹>/。config.json 记录提示词、评分程序及原始日志哈希、模型摘要与生成参数。turns.jsonl 保留每轮判断和中文理由，可按 thread 和 turn 与原始日志关联。summary.json 汇总整体和各场景的比例 rate 与有效样本数 n。相同命令可断点续跑，失败项重试，子集和全量单独保存。对照实验应固定裁判模型摘要、评分代码和用例范围。

| 字段 | 含义 |
|---|---|
| correct | 回答正确且完成本轮要求 |
| unsupported | 含无依据断言的比例，越低越好 |
| evidence_ok | 条款回答与标注的参考条款相符，不衡量实际召回 |
| clarification_ok | 应追问时正确询问缺失信息 |
| context_ok | 第二轮及以后正确理解上下文 |
| semantic_ok | 回答正确、无无依据断言且适用维度均通过 |
| case_semantic_ok | 同一会话每一轮语义均通过 |
| joint_ok | 同一轮同时通过原流程和语义评分 |

裁判仅看到用户输入、回答、同线程历史问答、参考要点及标注证据。流程得分不进入裁判提示。Agent 执行错误计入语义失败。裁判错误单列 judge_errors，不计入对应轮次与会话通过率。无适用样本时 rate 为 null。裁判可能误判，请人工抽查无依据断言、数字、版本和流程与语义结果不一致的样本。

## 结构化产品记忆对照实验

在仓库根目录执行。第一条是默认单 Agent 基线，第二条是带产品记忆的单 Agent。两条命令均会产生模型调用，可追加 --dry-run 仅核对样本数量。

    .venv/Scripts/python.exe agent-service/evals/runner.py
    .venv/Scripts/python.exe agent-service/evals/runner.py --factory app.agents.insurance_advisor_memory:init_insurance_advisor_with_memory

两组共用模型配置、基础提示词、工具和数据集。实验组使用同一 thread_id 下的 Checkpointer 持久化 product_memory，每轮结束后从当轮工具返回、调用参数与展示文字更新。评测使用内存 Checkpointer，不跨进程保存。turns.jsonl 的 product_memory 是当轮结束后的快照，下一轮读取它。selected 表示最近一次确定的条款查询对象，displayed 按回答里可识别的展示名排列，优先使用显式编号；pending 只记录工具返回的歧义产品。categories、premium_cap 和 first_cap 是筛选工具实际采用的险种、上限和同险种初始上限，不能代表完整用户画像。未通过工具确认的纯文本信息不写回。指代提示供模型参考，不强制覆盖工具参数。

summary.json 新增 followup_turns 和 followup_flow_rate，覆盖所有第二轮及以后输入。followup_clause_turns、followup_product_id_rate 和 followup_quote_rate 仅覆盖其中要求检索条款的输入。完整 v1 数据集分别有 30 和 16 轮，含意图切换及明确点名的追问，不等同于指代消解准确率。对比时同时关注原有通过率、耗时及 Token 均值。

## 自动化执行器

从仓库根目录运行。实际回放会消耗模型额度，按顺序执行。默认调用保险顾问工厂，使用 InMemorySaver 隔离实验，不写入用户会话。

    .venv/Scripts/python.exe agent-service/evals/runner.py --dry-run
    .venv/Scripts/python.exe agent-service/evals/runner.py --check
    .venv/Scripts/python.exe agent-service/evals/runner.py --case chitchat_001
    .venv/Scripts/python.exe agent-service/evals/runner.py --repeat 3 --timeout 120

--dry-run 仅校验并计数。--check 对默认工厂按需检查 PostgreSQL 查询和 Milvus、Ollama 端口，不验证索引内容或嵌入模型。--case 可重复。--factory 模块名:异步函数名 接受一个 checkpointer 并返回支持 astream_events v2 和 messages 的图。自定义工厂自行检查服务。工具需保留同名事件和参数，直接调用业务函数需要另行适配。

每次实验写入 results/独立编号 下的 run.json、turns.jsonl、summary.json。逐轮记录可能含产品、条款和模型输出，默认不进 Git。按 case 和 turn 对照数据集复核答案。测试命令在 agent-service 目录执行 ../.venv/Scripts/python.exe -m unittest evals.test_runner。

### summary 指标

#### 产品名称解析第一阶段

默认 LangChain 条款工具接收 product_name、query 和可选的 k。仅使用在售目录和明确别名，不做模糊匹配或额外的跨轮记忆。歧义返回 ambiguous 和候选名称，未匹配返回 not_found，两种情况均不检索。别名维护在 app/modules/product/resolver.py，键为目录全名。

run.json 的 clause_scoring 为 resolved_id_v1。turns.jsonl 在成功执行的条款工具记录中增加 resolution_status 和 resolved_product_id。新版从工具返回读取实际检索 ID，旧版从工具参数读取。product_id_rate 以所有要求检索条款的轮次为分母（完整一轮为 49），要求实际检索过目标 ID 且未查过其他 ID。仅追问、未匹配或漏调均不通过。未匹配后重试查对可以通过。required_tool_rate 只检查工具是否执行成功，返回歧义也计执行。exact_quote_rate 只检查正确产品的条款正文。原有 argument_rate 仍合并产品筛选与条款两类任务。

overall 与 by_category 使用相同口径。比例取 0 到 1，无适用样本为 null。重复实验按独立会话计。

- turn_flow_rate 要求非空回答、无错误、指定工具成功、未触发禁用工具、关键参数匹配。case_flow_rate 要求会话内每轮都通过。未涉及工具的题只检查执行和禁用工具，不判语义。
- required_tool_rate 和 argument_rate 以要求调用工具的轮次为分母，漏调也计失败。参数检查险种并集与各次预算，或所有检索的产品 ID。forbidden_rate 为全体轮次中触发禁用工具的比例。
- candidate_set_rate 比较推荐轮工具实际返回的产品 ID 并集与标准集合。exact_quote_rate 检查条款轮正确产品的检索结果是否包含去空白后的完整标注段落。片段切分可能造成漏判。两项独立于流程分，不代表最终回答正确。
- errors 含执行异常、空回答和同一会话后续跳过轮次，skipped 单列。以上比例保留失败和跳过轮次。正式比较前应排除环境故障并重跑。
- 无执行错误的轮次统计平均和 P95 完整耗时、首个非空模型文本平均耗时（毫秒，含中间模型，不等于前端首字）、平均模型完成次数和平均总 Token。缺少首文本事件或完整用量的样本不计入对应均值，另报样本数。

### E1.1 条款查询改写与证据筛选

在仓库根目录执行以下命令。可追加 --case clause_016 --case multi_turn_010 做小范围验证。

```powershell
.\.venv\Scripts\python.exe agent-service/evals/runner.py --factory app.agents.workflows.graph_e11:init_e11
.\.venv\Scripts\python.exe agent-service/evals/judge.py <实验编号>
```

路由模型同时生成 search_terms。产品仍由目录与结构化记忆解析。检索词为空时使用去掉已识别产品名的问题。首次取 5 条，过滤目录、适用产品、标题及缺少主题词重合的片段。无可用片段时用问题和检索词补检一次，取 10 条。服务异常不重试。两次都为空记 empty，非空但全部被过滤记 insufficient。两种情况均回复证据不足。仅使用本轮通过筛选的片段作答，不复用历史证据。推荐回写先清理 Markdown 强调符号，不改变用户可见回答。

逐轮 tools 的 source 为 e1_forced（首检）或 e11_retry（补检），args 包含实际查询与 k。search_stats.valid_counts 按完成顺序记录可用片段数，used_indices 是最终送入回答模型的片段在对应工具返回中的下标，从 0 开始。

- 以应检索轮为分母，first_quote_rate 衡量首检命中，原有 exact_quote_rate 衡量任一次检索命中，used_quote_rate 衡量送入回答模型的片段命中。参考原文仅用于离线评分。
- 以发起强制检索的轮次为分母，rewrite_rate 统计采用非空改写词的比例，retry_rate 统计补检比例，valid_evidence_rate 统计最终通过启发式筛选的比例。有效性判断不能保证语义正确。
- retry_turns 是补检轮数，retry_valid_rate 是补检中通过筛选的比例，retry_quote_gains 是首检未命中、补检命中参考原文的轮数。insufficient_turns 单列非空但无可用证据的轮数。流程分沿用 E1 的工具执行口径，需另看原文命中率和语义裁判结果。
