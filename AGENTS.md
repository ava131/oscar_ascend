## 2026-11-06 manual PC-on 4K benchmark and updated baseline

User will launch `bash scripts/install_serve.sh --variant candidate --enable-prefix-caching`
and run the original AISBench command manually ten times. User owns edits to the
real-machine client config: max_out_len=4096, enable_thinking=false. No wrapper
or numerical instrumentation is required. Preserve original scoring and service
settings; one arbitrary container suffices. Baseline PC-on/4096 is user-confirmed,
but supplied log has only six rounds and does not establish thinking mode.
Candidate returned ten-round mean64.015748%, top3 overall66.666667%; baseline
six-round mean62.467192%, top3 overall64.566929%. Full four-metric results and
identity/comparability limits: docs/longbench_non_thinking_20261105.md.
Do not claim historical1024 repair or quality acceptance from this comparison.

## 2026-11-05 self-attention observer repair (#184)

Returned run073804 captured all five128-token prefixes and selected logits on
all four ranks, but each rank skipped702 self_attn_output records with stamp0.
The pinned Ascend attention writes its output argument and returns None; the
diagnostic previously handled that interface only for linear_attn. Enable the
same explicit-output observation for self_attn, preserving stamp/coverage gates.
This repairs instrumentation, not production attention or the accuracy gap.
Rerun the existing CPU+NPU diagnostic once in one arbitrary container; shared
PTs identify arms. No concurrent benchmark on the same physical NPUs.

## 2026-11-05 arbitrary container execution (latest user clarification)

- Any test may run in either available container, in any order. Containers have no permanent OLD/NEW or test role; the user reports equivalent compilation environments, toolkits and hardware, with different historical commits run in them. This supersedes earlier blanket instructions to run every diagnostic in both containers.
- One container with both PT artifacts is sufficient for the native/OLD PT/NEW PT diagnostic. Store PT artifacts, historical predictions, logs and identity records in the explicit shared directory; verify hashes and compare recorded commit/build/PT/config/request identities, never container name, run order, timestamp, port or NPU IDs. Missing evidence must be reported, not inferred. Recreate live KV/GDN state and runtime caches locally rather than treating copied state as equivalent execution.
- Different tests may run in different containers; compare only compatible protocols, explicitly retaining intentional experimental differences. Historical sink_tokens=2024 versus 1024 is a recorded configuration difference, not a permanent container identity. Hold the window and service commit fixed for PT comparisons; hold PT/config fixed when testing historical code changes. A second container run is only needed for a specific environment comparison or evidence unavailable through shared storage.
- Every supplied command must state CPU-only or CPU+NPU and the required container count. Concurrent NPU tests require nonoverlapping physical devices and nonconflicting endpoints; otherwise serialize in arbitrary order. Both device groups 0–3 and 4–7 occurred historically and do not label versions. No real-machine execution or quality acceptance is implied by this documentation.

## 2026-11-05 numerical trace prefix repair (#183)

User returned two native-arm failures from the diagnostic's hardcoded1027
worker-sampling counter. Capture/forcing now ends at max_steps (at most128),
with HTTP completion length checked separately. Worker prefix is not emitted
output. Preserve sink2024 vs1024, original1024 diagnostic protocol and separate
4096 non-thinking benchmark. No NPU/quality acceptance claimed from CPU tests.

# 2026-11-05 explicit non-thinking evaluation

User now authorizes a separate full 127-question, ten-round evaluation with
4096 output tokens and enable_thinking=false on both sides. Original AISBench
scoring remains authoritative; this does not certify repair of the old1024 gap.
See docs/longbench_non_thinking_20261105.md. Agent uses CPU tests only; user runs
NPU service. Container order and physical IDs remain irrelevant to labels.

# 当前工程约束

## 2026-11-05 单轮服务数值与输出检查

- #182：native首个20,570-token请求在16,384 prefill步被诊断collector拒绝，四rank同报`actual scheduled token extent exceeds model input storage`，随后HTTP500；不是OSCAR核质量结论。原生文本embedding路径可合法`input_ids=None`，新observer按原forward签名及已核实preprocess来源绑定当前设备staging IDs，记录shape/extent后严格检查，不能clamp或从旧prompt补ID。真实embedding形态仍需本轮真机证据确认。
- 新命令显式增加`--client-model-config`。每容器先CPU检查本地实际AISBench配置/接口与历史OLD/NEW/latest输出，再NPU普通streaming chat默认/false/true各4题、1024预算，随后数值采集。服务与client在同一容器，`/workspace`不假定跨容器共享；只有shared-dir共享。普通模式禁用强制/数据采集，预装图拷贝hook仍存在，不能作为生产性能测量。
- 数值失败保留首因和普通证据，清理通过后只补尚未完成的native/OLD/NEW普通臂，停止数值重试和重复臂；启动/client身份/输入保持/清理失败停止后续服务。最终输入验证放finally。跨环境合同不兼容须列字段，不能按端口/卡号/执行顺序补版本；shared路径需agent事先确定并填完整命令，禁止脚本运行时询问。
- #181：两容器回传JSONDecodeError且arms为空，诊断未进入NPU服务。新JSONL reader的文本splitlines可将合法字符串中的U+0085/U+2028/U+2029拆断，本地复现相同column146；改用LF字节分帧、同份原始字节hash与解析，保留严格失败，不重写证据。增加阶段、源路径/物理record/行列及实时和落盘traceback。远端原始失败文件未在本机读取，修复不等于模型质量恢复；CPU回归后交付相同两容器任意先后命令，不能要求额外十轮benchmark来验证reader。
- 用户要求一次批量真机检查，已确认启动命令为`bash scripts/install_serve.sh --variant candidate`。新增独立`scripts/check_service_precision.sh`，CPU+NPU、两个服务容器各一次、顺序执行但任意容器先运行；共享目录必须显式传参，无运行时输入。卡号不作版本标签。正常candidate生产路径/评分/1024预算不改，agent不连接真机。
- 检查包含native/OLD PT/NEW PT及重复控制、实际token前缀/位置/逻辑状态绑定的logits和层输出、GDN状态与OSCAR内部边界；强制保存文本前缀是显式诊断干预，不能冒充原采样/MTP接受行为或原AISBench协议。另做每臂四题不强制采样的普通请求，记录输出格式、API token数及finish reason。启动线程使用两臂对称原生默认值，不启用正常直启的OSCAR-only启动boost；graph配置保持，使用隔离编译缓存记录诊断拷贝。
- 用户补充核查thinking是否关闭、选择题输出是否符合官方说明及是否截断；随后明确“不确定在哪里关闭”，因此thinking状态待证，不默认false。静态config字面值/模板marker/真实HTTP输出分开记账；无`</think>`不等于截断，`finish_reason=length`才直接支持触限。官方直接回答格式是答案句；AISBench发布prompt另含step-by-step指令，不能用“选择题”推断只有一个字母或必然不会触限。此比较不替换原AISBench验收评分。
- 完整命令、范围、官方来源和未验收边界见[单轮检查文档](docs/service_precision_round_20261105.md)。本轮为本地CPU验证后交付诊断，未声称服务修复、真NPU执行或gap闭合；原127题十轮/top3四指标质量门保持。

## 2026-11-05 原AISBench质量门与十轮回传（最新澄清）

- 用户明确要求修复vLLM服务在原LongBenchv2评测下的accuracy gap。验收使用原AISBench命令、原评分、全127题、双方1024输出预算和十轮/top3四指标；`oscar_final_answer_v1`仅为附加离线诊断，不替代原质量门，不以其较小gap宣称服务修复。
- 用户回传`oscar-longbench-rerun-20261104T092509-e1f20193`已完成10轮，原mean accuracy=41.102362%、top3=43.044619%；历史OLD对应43.385827%/45.931759%，描述性差−2.283465/−2.887139个百分点。原口径仍未达标，不再为确认这个事实要求原样重跑十轮。报告端点为127.0.0.1:9090/qwen3.8；客户端报告未绑定实际server revision/PT，不按端口、容器顺序或设备组推断版本。
- 后续修复应改变服务在冻结协议下的真实输出并通过原四指标复验；修改提取器、排除无最终答案的响应或提高输出预算都不能充作本任务修复。现有提取错误与选择样本完成性证据保留，但尚未定位全部服务质量差的数值/PT根因。见[最新回传](docs/accuracy_regression_20261031.md#full-rerun-returned-2026-11-05-original-benchmark-gap-remains)。

## 2026-11-04 全127题评测续行（最新用户选择）

- 用户要求后续实际生成覆盖全部127题，而不是继续五题诊断或历史CPU分账；已确认独立benchmark客户端配置`max_out_len=1024`，并明确选择新一轮双方均保持1024，不采用4096方案。
- 服务必须沿用用户通过`install_serve.sh`实际启动时的有效配置及显式参数；客户端另行运行。不得把服务`max_num_batched_tokens=16384`或`max_model_len=262144`当成单请求输出上限，也不得为了评测自动切换APC、MTP、graph、线程、PT或窗口。仅脚本默认值不足以证明现场有效配置。
- 附加诊断评分在两侧应用同一`oscar_final_answer_v1`，保留原口径和全分母、缺失/未完成计零，并单独报告答案覆盖率；较小gap不等于恢复截断答案。原AISBench评分仍用于十轮/top3均值及accuracy/easy/hard/short四项验收，单轮/平均总分或附加评分不代替验收。
- 用户已找到1024设置，取消客户端搜索，并给出`ais_bench --models vllm_api_stream_chat --datasets longbenchv2_gen --debug`及`/workspace/benchmark-3.1-20260119-master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py`，说明通常执行十次。新增`scripts/rerun_longbenchv2.sh`运行原客户端十轮（只追加隔离work-dir），每轮独立从raw预测纠正评分并保留原分数；全127题、配置hash、原四指标复现检查失败即停。`--background`脱离终端，`--status`仅CPU查结果；真实服务保持已运行，客户端不切服务、不按顺序/卡号标旧新。客户端证据不单独证明server/PT身份，未自动签质量通过。44项CPU检查通过，NPU由用户运行；详见[完整命令](docs/final_answer_scoring_20261104.md#unattended-ten-run-command)。上述授权覆盖下文“不需全量重跑”的旧待办判断；不授权agent连接真机。

## 2026-11-04 最终答案评分修复（用户最新授权）

- 最新082822/082931用户回传已完成两namespace纠正评分：20轮2540条、missing_runs/errors为空、输入未变；OLD277/1270=21.8110%、NEW274/1270=21.5748%，新口径差−0.236220点，原551/519差−2.519685点保留。严格接受345/353条、无效或缺失925/917条（约72%零分），全部finish仍unknown；不把较小gap当模型等价、原质量目标达标或恢复未生成答案。此次历史诊断完成，不要求重复CPU重算或全量LongBenchv2；未来若另需全题完成答案质量验收才讨论双方同协议的新生成，不自动改变预算或启动benchmark。见[回传与边界](docs/final_answer_scoring_20261104.md#historical-rescoring-returned-2026-11-04)。
- 用户在080634完成性复核回传后明确要求修复。该回传重复核验此前60条，不新增模型样本。现允许新增版本化纠正评分路径；旧scorer、原551/519分数与历史报告继续保留，不能混用两种口径。该明确授权覆盖下方旧“仅文档/不改scorer”的本次限制，但不授权改PT/内核/服务预算或把评测修复当模型质量达标。
- `--final-score`实际从原始预测重算：要求唯一闭合思考边界后的完整精确答案句，禁止词内字母/选项复述/拟输出引文兜底；缺失/歧义/已知未完成返回空答案，零分且保留分母。历史finish未知保持未知；格式接受不能冒称已验证EOS。解析不读gold，不修改原始输入/原始评分。
- 交付命令标明CPU-only、两历史容器各一次、顺序执行但任意先后；共享目录显式参数，无运行时输入。按原预测/profile/策略/实现hash合并，设备组不标旧新，重复不加样本、冲突失败，完整20轮后才给corrected_gap_pp。5题完整答案三臂各16/20不能保证全127题gap闭合；更长输出与修评分不能冒称固定1024合同已修复。服务candidate与外部AISBench安装不被隐式改变。见[修复和命令](docs/final_answer_scoring_20261104.md)。

## 2026-11-04 下一轮调试与测试的CPU并行要求（本轮仅记录）

- 用户反馈当前执行及单轮测试耗时过长。下一轮应尽可能用多线程并行调试、测试、分析及独立证据处理；CPU密集且受GIL限制的工作可用多进程，充分利用实际可用核心，尤其优先改进warm-up与vLLM启动阶段。
- 按CPU affinity/cgroup配额及内存余量发现可用资源，协调多容器、TP worker和嵌套线程池的总预算；目标是有效利用可用核心，不是每个rank重复占满整机。不得把临时单线程排障设置无条件扩展到全部阶段。
- 请求处理阶段遵循同环境下vLLM原生默认线程策略；不为缩短诊断轮次改请求期线程、调度、batch/token预算或请求协议。启动/预热线程提升须在请求前恢复，包括异常路径；图编译/捕获须兼容恢复后的原生请求线程设置。
- **现在只更新文档，不改代码、脚本、配置、环境或正在执行的测试；下一轮实施并验证。** 保持单脚本批量检查、git pull交付；详情及待办见[CPU并行要求](docs/install_serve_cpu_parallelism.md#next-round-requirement-2026-11-04-documentation-only)。
- 下一轮一次覆盖多个相关排查点及其相互作用，涉及版本/容器对比时同时收集两侧证据，尽量减少逐点索取命令和往返。交付一个受维护的检查脚本入口及简短运行命令；入口与依赖脚本须提交并推送到本仓库，让用户通过git pull取得，不依赖手工传送临时脚本。
- 真机向外仅能手工复制最多**65,535字符**。每轮要求用户回传的完整摘要块（含标签、换行及需合并的两侧结果）须在此总上限内，尽量少行；使用紧凑摘要，避免逐条重复、完整数组和重复traceback。完整证据保留真机文件，摘要保留身份、覆盖范围、失败/缺失状态、关键差异及报告路径；不得靠截断隐藏失败或要求拆成许多次粘贴。
- 可通过共享目录在不同容器间复制数据和日志；共享目录因用户/容器而异，同一共享存储在各容器中的挂载路径也可能不同。路径或挂载对应关系未知/环境变化时，由agent在对话中明确询问，必须在交付运行命令前确认；同一环境已明确提供的路径直接复用，不重复询问。agent把确认路径以显式`--shared-dir`参数（正确shell引用）拼入完整可复制命令，各容器使用各自可见路径；不得让用户运行后输入路径或自行补占位符。脚本不得硬编码、猜测或把历史路径当默认值；下一轮实现为缺失/无效参数直接报错，不进行运行时交互询问。本轮仅更新文档，不改现有脚本；现有入口显式传参已可避开询问，省略参数时的交互分支待后续移除。
- 用户2026-11-04补充：凡交付下一步测试或诊断，必须同时给出实际可执行的运行命令，不能只描述下一步；仍须单入口批量检查、Git交付、紧凑回传。
- 用户2026-11-04补充：**每次给出测试/诊断命令（含复现命令），都必须在命令旁明确说明运行资源及容器范围**：CPU-only、NPU或CPU+NPU；只在一个容器运行还是多个容器各运行。指明具体容器/角色、每容器次数；多个容器须说明顺序执行还是允许并行，不能让用户从脚本名或此前消息推断。CPU读取已有NPU报告仍标为CPU-only；实际启动/调用NPU模型的命令须明确NPU需求。共享报告齐全时只需任选一个容器运行的检查，应明确不必两侧重复。本轮仅记录，不改脚本或执行策略。
- 用户2026-11-04补充：用户可能无法区分哪个容器对应旧/新环境，**容器执行先后不得影响检查正确性，也不得要求用户先辨认旧/新容器**。多容器尽量使用同一命令，各容器各运行一次，任意一个先运行；脚本应根据实际service revision、build/PT/config身份与共享证据自动识别/配对，不能按第几次运行、日志时间或用户手工标签猜旧/新。缺失、重复或身份不符须明确报告，不能把先后顺序当证据。因共享NPU须串行时明确写“任意容器先运行，清理完成后运行另一个”，串行资源约束不等于旧→新顺序要求。本次仅更新文档。
- 用户2026-11-04补充：历史运行中物理NPU **0,1,2,3和4,5,6,7两组均使用过**，卡号不用于区分旧/新容器、service revision、build或PT臂，也不决定证据配对、证据纳入资格或容器执行顺序；不得仅因卡号不同排除可比证据。继续按实际revision/build/PT/config及协议核对身份，记录实际设备供资源占用、冲突检查、清理和溯源使用。串行要求依据当前实际资源共享，不按历史卡号标签猜测；此说明不构成两组硬件数值等价的验收。本次仅更新文档，不改默认设备、显式配置校验或脚本。
- 2026-11-04后续交付：上述目录澄清当轮仅改文档；现随`--score-breakdown`已移除`scripts/diagnose_accuracy.sh`省略参数时的运行时交互，必传`--shared-dir`，缺失直接失败。agent继续先在对话确认未知路径，再给完整命令；不改变vLLM请求期或启动/预热线程政策。
- 2026-11-04用户明确“yes, continue”授权下一轮completion诊断实施：同入口`--completion-controls`，CPU+NPU，在两个历史服务容器各一次、顺序执行（两侧最近均报告0–3卡）；native/OLD/NEW三服务，每服务两批五题，共30请求/容器。最多4096输出与同轨迹1024前缀分别用原scorer审计，不能当独立1024实验或全量质量验收。复用共享receipt、并行CPU读源/流式hash，免重复旧审计；当前不改变请求默认线程或历史服务源码/启动策略，原生/PT启动hook不对称时不启用新线程提升。此授权覆盖诊断代码、测试与Git交付；生产数学/内核/预算不变，真NPU仍仅用户执行。见[交付与命令](docs/accuracy_regression_20261031.md#completion-controls-delivery-2026-11-04)。
- 2026-11-04 completion回传063857/071203：两环境各30条均stop，全文各臂8/10且逐题答案一致，1024前缀合计native14/20、OLD13/20、NEW9/20，全文各16/20；de088在含native的全部12条全文仍错。此为选择样本，不是历史127题质量修复证明。下一步`--inspect-completions`为CPU-only、任选一个能读共享证据的容器运行一次，复核原HTTP/前缀评分/完整post-think答案区域及跨环境一致性，免重复NPU启动。88项本地CPU检查通过，现场新检查待回传；生产scorer/预算/内核/线程保持。见[结果与命令](docs/accuracy_regression_20261031.md#completion-results-returned-and-saved-answer-verification-2026-11-04)。
- 2026-11-04后续075444 CPU检查已完成：60份原HTTP记录通过、单cohort、输入未变，60个完整post-think区域均为精确答案句且与全文原scorer一致；每环境三臂逐请求答案及跨环境30对答案全相同，早期063459失败仍排除。前缀20条从词内取字母（如Article/Also/Abstract），包括偶然计对；各臂最终16/20不等于127题质量恢复，也不证明PT校准失效。本轮完成该专项，不索要重复CPU/NPU运行，不改生产scorer/预算/PT；固定1024下未交付答案仍是交付限制，不能靠改评分冒称模型修复。见[确认结论与边界](docs/accuracy_regression_20261031.md#saved-completion-verification-returned-2026-11-04)。

> 2026-10-29 window分支续合并：合入上游fdb8eba的none/align GDN prefill修复及退役policy清理；保留bc245ff全部窗口/内核/预算/启动优化。plugin仅接受上游日志及注释差分，逆变换核旧SHA；CANN树保持窗口基底，不套用上游614c整树身份。769项主机测试及16个subtests通过、8个既有skip；未新增设备/性能验收。见 `docs/window_preserving_merge_20261029.md`。

> 2026-10-28 window分支合并：用户要求保留全部sink1024/recent2048修改；本分支仅撤销decode批量Cast，保留原窗口源码与C4/C16组合。上游232b/34bc整文件身份要求仅适用于上游分支，本分支使用1e1665e保留门和decode逆变换逐字节证明。详见 `docs/window_preserving_merge_20261028.md`；不继承上游设备或性能验收结论。

> 2026-10-28 PC精度续修：已复现align模式仍可形成真正warm spec-width prefill（如5000→2304/1536/1156/4）。原GDN fold把accepted1改4，读未提交SSM第3列/conv偏移3；此前#163仅修none的范围不足。外部插件统一保留none/align MTP的真实prefill mask/count，并阻止该步骤误入decode图；正常decode/dummy/capture不变，不按输入总长度分界。全部OSCAR CANN源、PT/clip、16K、PC hash/lookup/页引用/MTP/timer保持，207项主机回归通过；见docs/gdn_prefill_state_20261028.md。该步骤使用原生prefill已有gather/chunk/store，不声称该步零开销或四项LongBench已达标；旧native_exact与APC cohort实验继续退役/不启用。

> 2026-10-28 精度续修：用户确认614c739的32K/64K性能均达标；127条、PC开启、平均20K的质量集要求两侧各10轮、top3均值，accuracy/easy/hard/short四项与基线差距均小于1个百分点。用户最新单轮仍为38.58/44.19/35.71/38.58、API耗时1173.43秒，明确要求弃用无效改动。fef8f5ba的native_exact默认政策已撤下，current-only与相关probe恢复614c原实现，所有variant清除旧生成配置的oscar_current_only_policy；原数值反例和失败记录保留。撤下不等于质量达标。禁止输入长度/数据集特判；保护已达标性能、recipe3/PT/clip/16K预算/PC/MTP/timer，不以RPS差异归因或调参。见docs/native_exact_current_precision_20261028.md及档案#174。

> 2026-10-28 性能回归硬约束：用户实测34bc2b75的64K达标，但32K及以下慢30%；232b563b69e01495046a9b0025ac9150bc11b9d7为已达标短输入保护基底。必须同时保住32K及以下与64K，禁止新增任何按输入/context/历史长度分界的版本选择。此次按执行阶段拆撤decode批量Cast，所有长度q4/q1统一恢复232b完整原源；C16完整保留34bc源，C4/current-only/调度/PT/argv/timer不动。新组合需按源码身份门保持这两个来源，不能以64K单项通过覆盖短输入退化。见docs/universal_regression_repair_20261028.md及档案#172。


## Local simulator verification knowledge (2026-10-28)

- 用户要求将 npusim/CANN simulator 用于内核启动与数值正确性验证，作为后续算子工作的本地验证步骤。须实际执行编译后的目标内核，完成初始化、分配/H2D、launch、同步、D2H、独立参考对拍及清理；仅 CLI help、库加载或编译通过不算执行通过。
- 按实际安装版本核实支持的 SoC：本次检查的 npusim CLI 仅支持 Ascend950/Ascend950DT；本工程 ascend910b4 使用同一 CANN 安装中的 dav_2201 CAModel runtime。不得把 A2 CAModel 运行写成 npusim CLI 已支持 910B4，也不得为通过模拟而更换目标架构。
- 路径必须动态发现：Python 按下节 discovery 规则选择，worker 继承已选解释器；npusim/bisheng 从 PATH 解析；CANN 从 ASCEND_TOOLKIT_HOME/ASCEND_HOME_PATH/ASCEND_CANN_PACKAGE_PATH 或实际编译器位置定位。允许显式指定解释器、simulator library、kernel library 和输出目录；显式选择无效即失败，禁止硬编码用户名、Conda 环境名、SDK 版本或绝对安装路径。
- simulator 的 LD_PRELOAD、LD_LIBRARY_PATH、CAMODEL_CONFIG_PATH 仅作用于隔离子进程；使用独立输出目录、有界超时与所属进程组清理，保存真实退出码、日志、二进制哈希、输入/输出、误差和状态。验证输入不被修改及输出边界 guards，并按冻结合同覆盖正常、empty/padding、非法值等适用边界，不事后放宽容差。
- 已实证：现有 ascend910b4 编译库中的 oscar_merge_lse_kernel 在本地 dav_2201 CAModel 完成 4 rows × 3 splits × D64、2 AIV blocks；equal-weight、masked NaN partial、all-empty、NaN LSE 四类检查通过，输出最大绝对误差0，status=[0,0,0,2]，前后guards与输入保持检查通过，退出码0。此为现有二进制环境 smoke，不是当前源码全量重新编译认证；临时证据不应作为永久验收资产。
- 延续档案 G30–G34/#91/#145–148：模拟启动/数值、CPU-debug、CANN编译、真NPU、图回放、模型质量及性能分列。此步骤不授权测速或真机连接；merge smoke 不替代 BF16/Cube–Vector attention 的专项验证，串行模拟不能证明真实异步同步无误。

## Local Python discovery (2026-10-27)

- Verified local development environment: `/home/luxinliang/miniconda3/envs/llm_deploy/bin/python` (torch and pytest import successfully). This is an observation, not an environment-name requirement.
- Before Python tests, use `python3 tools/discover_python.py` to select an interpreter by actual required imports. It supports active Conda/uv/venv environments, project environments, PATH, and registered Conda environments. `OSCAR_PYTHON` or `--python` explicitly selects any interpreter and must fail if unsuitable; do not silently switch an explicit selection.
- For unresolved editor imports, run `python3 tools/discover_python.py --configure-pyright` and reload the language server if already running. The generated `pyrightconfig.json` is machine-local and ignored by Git. Do not suppress missing-import diagnostics or hard-code a user's site-packages into tracked configuration.
- CPU tests: `PY=$(python3 tools/discover_python.py) && TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PY" -m pytest ...`. Device capture requires the native stack (`--require torch torch_npu vllm vllm_ascend transformers numpy`); CPU test capability does not establish device capability. Details: `docs/python_environment.md`.

> 2026-10-25 cannbot工具路由：本工程AscendC直调算子仍以`oscar_ascend_agent_start.md`/`docs/design.md`/`docs/checklist.md`及冻结精度合同（`configs/acceptance*.json`）为准；`cannbot-dsl-*` skills仅适用于CANNBotDSL算子，不改变本工程direct-launch路线。`ops-direct-invoke-flash`为原型快速路径，任何进入服务路径的内核必须通过冻结数值门与D.4对照纪律；`ops-perf-optimize`/`ops-profiling`设备采集阶段由用户真机执行，agent不连接真机。工具备注：install-helper 1.2.4的doctor/status/info目录不含ops-perf-optimize（skills经软链接实际加载，功能不受影响，勿据doctor"0警告"或缺失行误判）；model-infer-optimize的AGENTS.md入口未接线，其子代理经`.opencode/agents/`可用。安装器会覆写根AGENTS.md（备份为AGENTS.md.cannbot-backup.*）；`scripts/setup_cannbot_tools.sh`已内置快照恢复与残留清理，绕过该脚本手工运行install-helper后仍须`git checkout -- AGENTS.md`恢复本文件。分工三层（治理合同/知识工具/原型脚手架）、逐插件适用判定与边界判例见docs/cannbot_tool_routing_20261025.md。
> 2026-10-23 PC续修：PC开启的OSCAR align路径保留每活跃请求最后可读prompt联合GDN checkpoint引用，最多3页/请求，native free后释放；原生hash/lookup/状态推进不改，无额外状态copy。修复20请求decode周转后联合命中0的主机反例；保持PT/数值/argv/timer/CANN，不能宣称现场命中或模型质量验收。见docs/prefix_checkpoint_retention_20261023.md。

> 2026-10-23精度续修：candidate默认fp32_metadata读端策略，现有mode0用于prefill/decode/MTP/capture；已存FP32量化等级不再附加BF16 metadata/减法舍入。独立overlay继承v4门，旧合同/核不改；recipe3/PT/clip/旋转/窗口/argv保持，recipe4实验仍关闭。此为精度优先政策，区别官方CUDA的decode速度取舍；不能宣称模型已达1点以内。见docs/fp32_dequant_precision_20261023.md。

> 2026-10-23紧急回归：用户反馈recipe4默认后差距扩大到约10点。已用实际selector+D256反例证明四项score代理改善仍可令attention输出从1变0.7616。candidate撤下recipe4默认，恢复用户实测约3点的perhead_center recipe3、K=.96/V=.92，清除残留clip开关并绑定recipe3 PT；研究能力保留但不自动启用。继续检查跨KV256历史累积，未完成前不得声称内核或模型质量已验收。不要求用户诊断实验。

> 2026-10-23：用户实测center后差距从5–6点降到约3点，目标仍需1点以内。candidate进一步补齐逐头K clip，recipe4绑定本地预先固定的四项score代理非劣选择，不能冒称官方未公开clip表/选择器或LongBench达标。自动认证复用recipe3/2原始校准样本生成新PT，缺失才自动校准；只交付固定candidate命令，不要求用户诊断实验。CANN/timer/argv/窗口/MTP保持，详见docs/head_clip_alignment_20261023.md。

> 2026-10-21追加：用户拒绝诊断实验，只运行固定candidate一键命令。candidate升级官方perhead_center配方，recipe3/schema2；优先验证并复用旧校准原始样本重拟合，缺样本自动校准，新PT匹配后复用。Qwen27B TP4按全局KV头切矩阵与均值，全部K来源一致BF16中心化，MTP为identity+零均值。仅必要本地功能验证，不连接真机、不测速；CANN/timer/argv不改，不宣称质量已恢复。见docs/official_center_recipe_20261021.md。

> 2026-10-21最新：用户要求修复与官方OSCAR数值链不对齐并推送。candidate采用独立v4合同：历史/精确窗口/current统一BF16旋转域，CV partial保持FP32至LSE合并后再一次BF16逆旋转；current-only同样旋转，混合current不提前舍入。窗口在单次forward固定cut，保留native物理快照/MTP3/APC；不声称复刻SGLang不支持MTP的8-token分配器或未知V2 PT。旧合同/母源/冻结guard和timer保持不变；只做本地源码/CANN/CPU功能验证，不连接真机、不测速，只推BF16分支。详见docs/official_math_v4_20261021.md，模型质量未验收不得称5点已恢复。

> 2026-10-20最新：用户恢复额度并明确授权仅根据两天timer结果做定向优化，随后要求“不要改timer”。本轮限定C16 softmax有限性检查与BF16转换发射开销；现有timer脚本、hook、schema、汇总及生成器保持不变。保留FP32 online softmax/max/sum/alpha、原错误域、全部跨核/跨DMA所有权、MTP/graph/argv。允许源码/CANN/CPU功能验证，仍不由agent连接真机或启动性能实验；速度收益未测不得宣称。只推BF16分支，main/stable不动。

> 2026-10-19最新：用户要求停止大规模优化，仅交付当前分支32K计时诊断，由用户真机运行反馈。默认三臂改为native BS4、OSCAR BS4、OSCAR BS8（替代最初15/31），输出256；关闭采样的对照和有限profile重复分开。允许本轮显式诊断入口采集timer/设备PMU，不恢复日常入口计时或性能优化。终端摘要≤200行且≤50KiB，细节落盘；保留原生graph/MTP/APC/预算/精度，禁止把host时间、四rank累加或小batch推断冒充设备/整轮结论。仍不由agent连接真机，仅推BF16分支。

> 2026-10-18最新：默认所有入口使用原版Qwen3.8-27B，移除默认ascend权重量化及旧YaRN×4覆盖，按模型自身RoPE；显式W8A8仍支持，MTP/APC-off/16384/设备端口不变。官方OSCAR339368e的qqt/sst→U·H·Pbr替代默认data-free H；模型采样在NPU，离线FP64统计/eigh采用CPU同精度实现，不是推理回退。candidate默认使用版本化144B FP32 normalized-zero metadata/BF16旋转与attention，原136B与旧oracle留作历史；新v3容差预先固定。用户禁止性能测试/真机连接，仅源码/编译/功能/图契约验证。只推codex/oscar-bf16-attention，main/stable不动。

## 2026-10-16 BF16分支任务（优先于旧FP32-only门）

- 用户报告当前main的32K约34分钟并同意保留；只在`codex/oscar-bf16-attention`开发和推送，基底为最新main `7047ce36`，main/stable不移动。默认vLLM argv、设备、端口、原生调度/GDN/prefix/MTP保持。
- 用户明确撤销attention只能FP32计算的旧约束，要求以原生BF16计算方式提速并自行评估必要精度。QK/PV/最终Rv矩阵乘法统一BF16操作数、硬件FP32累加；online softmax/max/sum/alpha、LSE与merge保持FP32。INT2 codec、量化及Q旋转规则不变。
- 新独立合同`configs/acceptance_bf16.json`与`tools/bf16_reference.py`在设备测量前定义；旧FP32 oracle保留差异诊断，不能用旧FP32逐位门否决已授权的BF16舍入。新oracle容差不事后放宽，metadata/status/错误域和图地址仍严格。
- 用户随后明确本轮不用测速，只需把系统调通后由用户真机验证。停止CAModel/performance实验和新BF16入口速度门，只验证编译、正确性、错误域、图/启动接缝；performance标为用户要求未测，不能伪造passed。继续禁止连接真机，不能把BF16标签当作已转为访存受限或端到端>30%。


## 2026-10-15 当前交付约束（优先于下方历史分支策略）

- 用户确认 `codex/aisbench-stable` 的 APC 开/关均可工作；以 `f96820f1` 整体同步主分支作为优化基底，保留所有已工作机制。默认启动参数冻结：APC 关闭、显式 token budget 16384、原生调度器，以及 `configs/target.json` 的其余设置。完整 argv 冻结证据在 `reports/stable_32k_64k_20261015/frozen_launch.json`，不能通过修改启动参数换性能。
- 本轮目标改为 32K 和 64K、300 请求、512 输出，两场景端到端性能均比同参数且完全禁用 OSCAR 的原生基线提升超过30%。完整客户端证据及两种30%口径见 `reports/stable_32k_64k_20261015/analysis.md`；旧120请求、2–4倍等目标不用于本轮验收。
- 本轮禁止以任何方式连接或使用真机；本地源码、CPU-debug、CANN编译与CAModel独立完成，最后交付一键命令由用户验证。不要索要已完成AISBench重跑，也不能把本地算子倍率写成整轮达标。
- 用户随后明确接纳完整stable→B1（3888161→3172246 ticks）进入主分支作为继续迭代基底；不因相对中间pipeline仅4.1%而剔除。每点不再机械要求1.15倍，保留真实净收益并按新基底去重计账，精度和协议门不变。继续叠加到两场景相对同参native端到端超过30%；完成后推主分支给用户验证，stable仅由用户验证后维护。

先读 `oscar_ascend_agent_start.md`，按其档案引用制度执行。`issue1_full_record.md` 最新追加至#174，按标题定位；旧标题条数与旧行号存在漂移。

- 只允许参考本项目 `references/` 内指定PR和原生实现；禁止读任何失败OSCAR项目代码。所有参考树只读，不运行格式化或修改。
- 适配代码为外部插件与独立AscendC工程，不能覆盖原生vLLM/Ascend源码，不使用 `cp` 部署。
- 配置以本次 `configs/target.json` 为准：按本次启动文档附录 A/F 默认物理设备 `0,1,2,3`、SOC `ascend910b4`、端口 `8989`。不能从旧项目记忆或已有环境继承其他任务卡号；显式配置非法时仍报错。
- 用户另明确授权直启入口`install_serve.sh --rear-cards`本次使用物理设备`4,5,6,7`和端口`7878`；这是显式可选模式，默认配置和其他入口不变。
- 用户最新要求：保留真实 NPU 算子、CV/旋转和完整服务探针；移除默认部署中的环境清单、原生源码扫描、readiness 前置审计。正常流程为安装/编译/探针/自动旋转文件/服务探针/资源清理/正式服务，任何探针失败不得继续。该要求优先于启动文档旧的环境审计步骤。
- 部署阶段及服务子进程的输出和错误必须实时打印到当前终端，同时保留相位日志、状态和真实退出码；不能只把 traceback 写入文件后让用户手工查找（档案 #94/#95/#125）。
- `docs/checklist.md` 是42个稳定checkpoint；源码、CPU、CANN、设备完成、图捕获、图回放、质量、性能分别记录。
- CV/history/window、production RuntimeProvider、物理页精确快照、MTP位置修正和全服务probe已有实现。CANN VM编译与官方CPU-debug通过；node93已通过75项store/merge原语真NPU探针，后续日志已进入TP4/MTP模型加载，最新已完成编译/初次profiling与KV预算，后续已通过health与128→16短请求；后续128/16K/32K/50K串行请求均已完成；混合并发已现300s请求死线超时失败（心跳证明非死锁、为时间预算问题），性能未验收（#130/#131）；已支持none/align布局并区分物理存储与metadata128虚拟块，完整NPU/图/性能未验收，readiness或编译成功不能冒充这些证据。
- `ops/reference.py` 是独立测试oracle，绝不加入生产路由。精度冻结于 `configs/acceptance.json`，不能事后放宽。
- 凡修改CANN算子，先亲读档案同类条目与D.4完整原始打点，文件头加入档案引用及D.4四问。
- 新真机错误才追加档案；本机CPU测试或理论判断不能伪写为真机记录。
- 用户已授权完成后推送至 https://gitcode.com/jpl123/gpt_new_oscar_kimi.git；只推送本工程，保留真实验收边界。
- 每轮交付必须同步到固定直启命令 `git pull --ff-only && bash scripts/install_serve.sh --variant candidate`：不仅编译最新产物，还要实际启用本轮候选优化；不得仅更新probe。候选开关统一由`tools/serving_variants.py`维护，直启与probe共用；回归须验证配置传到服务且q4/q1/C4选择了对应算子。后四卡模式仍叠加`--rear-cards`，默认设备与端口不变。
- #157：status_guard 属 fe0 字节冻结集（`FE0_KERNEL_SHA256`），不得改动；生产 trap 归因统一用 `OSCAR_GUARD_HOST_SYNC=1`（默认关闭、图捕获路径不受影响），异常链给出 site/family，不得为归因修改冻结算子或新增生产回读。2026-10-13复审：later-draft 只允许依据原生 `discard_request_mask` 将明确丢弃行置为 padding，由外部 proposer 作用域与 metadata builder 在 prepare 前完成；禁止从 slot 解析失败反推 discard，禁止每层全表扫描清空活行。该主机路径不经 pin/生成链，冻结算子不变。
- 用户已在835fc22完整运行过AISBench；后续不得再要求重跑AISBench。分析已有复制日志和片段，必要验证只用短时合成算子/图/服务probe；片段缺失时不得伪造全程占比，也不能把短probe当成完整模型质量或8分钟性能验收。

真机部署只需 `git pull --ff-only && bash scripts/install_probe_serve.sh`，使用当前 Python 环境。`.venv/bin/python -m pytest -q` 仅用于已配置虚拟环境的本地开发机；`bash scripts/validate_vm.sh` 仅用于带 Lima 的 Mac 宿主机，均不是真机前置步骤。单独 NPU probe 是 `python3 -m tools.deploy --only probe-ops`，无 NPU 时必须失败，不能用 CPU 替代。已在真机跑通过完整探针后，可用 `bash scripts/install_serve.sh` 仅编译安装并直接启动正式服务（无任何测试/probe）；它不提供验收证据。

## aisbench-stable 分支启动策略（用户 2026-10-13 最新指令）

本分支同步 codex/oscar-ascend 当前逻辑，但默认关闭 prefix caching，显式传入 `--max-num-batched-tokens 16384`，使用原生调度器。此要求优先于历史文档中的默认开启 APC/省略预算约束，仅适用于本分支；不表示真机 Trap 已修复或性能已验收。
