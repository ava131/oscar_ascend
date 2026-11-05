# 完成状态与证据

2026-11-05 native采集兼容与完整单轮检查（档案#182）：用户021420/020258两轮CPU审计通过后，四rank在首个16,384-token prefill被诊断observer拒绝，未完成PT臂。支持原生文本embedding的`input_ids=None`形态并保留设备ID来源/shape严格门，新增真实AISBench默认/false/true streaming控制先于数值采集，完整旧/新/latest历史输出按独立cohort记录。client接口先CPU stub验证；数值失败可在清理通过后补独立普通臂，保留首因/最终输入验证/合同字段差异。服务与client同容器，两个容器顺序任意先后、仅共享证据目录；生产candidate、PT/CANN/原评分/1024预算保持。仅本地主机验证，新NPU/图回放/模型质量/性能待用户执行，42个checkpoint不变。见[新轮次及命令](service_precision_round_20261105.md#native-capture-failure-and-revised-round)。

2026-11-05 单轮检查JSONL修复（档案#181）：用户015056/015137两次返回同一column146 JSONDecodeError、arms为空，尚未启动诊断NPU服务。新reader文本splitlines拆断合法Unicode分隔符，本地复现相同错误；改为LF字节分帧并对同份bytes认证/解析，原文本/评分/PT/生产配置保持。补阶段checkpoint、源文件/物理record/行列及终端+落盘traceback，真正坏JSON或hash变化仍失败。236项CPU检查通过（其中新增8项），shell/CLI/diff检查通过；尚未真机重试，不能声称该次远端文件已直接复核或accuracy gap已修复。交付同一CPU+NPU两容器顺序任意先后命令，无新增十轮评测。42个稳定checkpoint不变。见[失败与修复](service_precision_round_20261105.md#jsonl-preparation-failure-and-repair-2026-11-05)。

2026-11-05 单轮服务检查交付：新增独立`check_service_precision`入口，CPU+NPU、两容器各一次、顺序但任意先后。按用户确认的candidate命令解析本地配置，六个native/OLD/NEW及重复服务、相同实际token前缀/位置/逻辑metadata的分层/GDN/OSCAR数值采集，另有每臂四题普通不强制输出检查。CPU侧核查完整已保存评测的thinking控制证据、输出格式、记录token数与finish reason，并对照官方LongBenchv2/AISBench说明；无结束marker不当作截断，thinking未知不默认关闭。生产candidate/CANN/PT拟合/原评分/1024预算保持。只有本地CPU测试；新NPU/图回放/质量/性能未验收，42个稳定checkpoint不变。见[范围与完整命令](service_precision_round_20261105.md)。

2026-11-05 用户十轮全127题回传：`oscar-longbench-rerun-20261104T092509-e1f20193` completed、1024输出预算、输入保持，端点127.0.0.1:9090/qwen3.8。原AISBench mean41.102362%、top3 accuracy43.044619%，较历史OLD仍低2.283465/2.887139点；原四指标质量门未通过。附加`corrected_metrics`是同预测离线重评分，不是服务修复，也不替代原评分验收。客户端未绑定server/PT身份；本轮只记录用户摘要和验收口径，未本机读取远端原预测、未改代码或运行设备测试。已有十轮不要求原样重复。见[最新证据与边界](accuracy_regression_20261031.md#full-rerun-returned-2026-11-05-original-benchmark-gap-remains)。

2026-11-04 全127题续评交付：用户选择双方max_out_len=1024，保持install_serve实际服务设置，并提供独立AISBench命令/配置、十轮重复要求。新增rerun_longbenchv2入口十轮顺序执行原命令（仅隔离输出目录）；CPU预检完整题目/元数据/scorer，逐轮原四指标复现后单独严格评分，配置或输入变化/缺题/失败即停。后台脱离终端、逐轮存进度、CPU status简报；不修改/重启NPU服务、不改外部AISBench源码、不按容器顺序/卡号标侧，server/PT身份及两侧质量待实际证据。44项CPU检查通过，包含真实fixture子进程十轮和失败路径；未执行真NPU或性能。见[十轮运行及次日查看命令](final_answer_scoring_20261104.md#unattended-ten-run-command)。此前无需重跑仅限已完成的历史CPU诊断，不能替代本次用户请求的全题新生成。

2026-11-04 最终评分现场回传082822/082931：首轮10条历史run部分比较，后轮完整合并20轮2540响应、错误/缺失0、输入未变、rc0/cleanup完成。OLD/NEW严格最终答案277/274、全分母各1270（21.8110%/21.5748%），差−0.236220点；原551/519和−2.519685点保留。接受格式345/353，无效/缺失925/917，全部finish未知；去除原正确信用274/245的差29解释计数变化，不等于修复29条模型答案。约72%无有效最终答案导致该指标不足以证明原top3四指标验收或模型等价。此CPU历史专项已完成，无需重跑相同检查/全量LongBenchv2；本轮仅文档与diff检查，无新增设备、性能、模型或代码改造。见[完整回传与边界](final_answer_scoring_20261104.md#historical-rescoring-returned-2026-11-04)。

2026-11-04 用户授权评分修复：080634重复CPU检查仍验证同60条，不新增NPU样本。新增`oscar_final_answer_v1`与同入口`--final-score`，从两namespace原预测验证原分数后重算完整答案；不从推理词内/引文/选项表选字母，缺失保留分母且不给分。CPU-only，两容器各一次任意先后、无运行时输入，版本绑定receipt自动合并；原scorer/报告/模型/PT/预算保持。144项不同CPU主机测试及diff检查通过，未执行NPU/性能测试。完整历史纠正gap待现场重算，不能宣称模型质量恢复或新5题已替代127题验收。见[纠正评分合同与交付](final_answer_scoring_20261104.md)。

2026-11-04 075444 CPU完成性复核回传：60条原HTTP/prompt/scorer通过、单cohort、输入不变；全部精确post-think答案句，未分类0、与全文原scorer不一致0。每环境三臂十对逐题答案一致，跨环境30对一致；native/OLD/NEW各16/20，前缀14/13/9，词内取字母7/5/8。883c的Article假A、gain的Also/选项复述假A、de088的Also/Abstract偶然正确A与最终错误B均由上下文支持；旧run063459失败保持排除。该CPU专项完成，不增加模型样本或模型质量验收，不再请求重复运行。本轮只续记文档，生产/脚本/评分/预算/PT不改，`git diff --check`通过。见[确认结论](accuracy_regression_20261031.md#saved-completion-verification-returned-2026-11-04)。

2026-11-04 completion用户回传063857/071203：两环境各30请求完成、rc0、输入保持、route/cleanup/release通过；60条均stop且有end+terminal、432..3706输出。合并native/OLD/NEW原scorer从1024前缀到全文分别14→16、13→16、9→16（每臂20）；总36→48，错→对15、对→错3。五题全文逐题答案全一致，de088仍12/12错误（含native），其余四题全对。仅选择样本，不是历史wire重现/独立短cap试验/127题质量恢复。下一步同入口--inspect-completions，CPU-only、一容器任选其一运行一次，复核共享原HTTP、前缀匹配、精确post-think答案区域和跨环境一致性，免再次NPU启动；88项CPU主机检查通过，该现场CPU检查待回传。详见[结果与命令](accuracy_regression_20261031.md#completion-results-returned-and-saved-answer-verification-2026-11-04)。

2026-11-04 用户授权completion下一轮实施：同入口--completion-controls已支持；CPU+NPU，两历史服务容器各一次且顺序执行。native/OLD/NEW三服务×两批×五类题=30请求/容器，最多4096输出及同轨迹1024前缀用原scorer分别审计；不声称独立短cap实验或完整质量验收。前缀无法从API字符串可靠重建时不评分并标partial；复用已存receipt、并行CPU读源与流式hash，取消重复旧审计，route/MTP/身份/cleanup门保留。历史native/PT启动hook不对称，未新增线程boost或请求线程修改；不声称整轮提速。66项CPU主机检查通过，新NPU执行待用户运行。061559仅重复同SHA的055358分解，不累加历史样本。见[命令与范围](accuracy_regression_20261031.md#completion-controls-delivery-2026-11-04)。

2026-11-04 score分解回传055358（本轮仅文档）：20轮2540条、rc0/清理完成/输入未变；原551→519净少32，其中无end且无terminal组−28、有end且terminal组−4。17题全20条均有end+terminal，双方140/170；42题mixed净−7、68题从无该组合净−25。以上是条件分组计数，不能称87.5%由scorer导致，17题总数相同不保证逐题相同；历史finish仍未知。de088题新侧新增7条terminal但全部错，不能假设加长输出必修复。记录下一轮五类题、三服务、同轨迹1024前缀/至4096全文的批量完成性诊断方案，尚未实现/运行；本轮不改执行代码/请求线程或启动预热策略、不新增验收。已有CPU分解无需重复，保留支持命令用于复现。见[最新证据与后续方案](accuracy_regression_20261031.md#score-breakdown-returned-evidence-and-next-round-plan-2026-11-04)。

2026-11-04 历史score审计回传054026/054050：后者合并20轮2540条、错误/缺失0、输入未变；551→519净少32保持。互斥类别净差词内−2、多option−2、other−28；other仍含思考引文/选项讨论，不能当干净最终答案。新terminal格式353>346、无闭合marker912<918，未支持“新整体更易未完成”的简单归因，历史finish仍全未知。下一轮同入口--score-breakdown一次CPU读已有合并报告，按marker/terminal×pattern/类别及逐题十轮分布分解，保留原分数、无模型启动；移除shell运行时目录输入，必传--shared-dir。39项主机检查通过，含挂载路径变化、原预测删除后真实CLI复核及篡改拒绝；新分解待用户回传。见[证据与命令](accuracy_regression_20261031.md#historical-score-audit-returned-marker-and-question-breakdown-2026-11-04)。

2026-11-04 共享目录命令交付澄清（仅文档）：共享路径/挂载映射未知或环境变化时，agent在对话中询问，交付命令前确认；同环境已给路径复用。agent把实际路径以正确shell引用的`--shared-dir`参数拼进完整命令，用户无需运行时输入或替换占位符。下一轮脚本缺失/无效参数直接报错，不交互询问、不硬编码默认；本次未改代码，当前显式传参已避开询问，省略参数交互分支仍待后续移除。见[交付要求](install_serve_cpu_parallelism.md#batched-checks-git-delivery-and-manual-copy-back)。

2026-11-04 051956上下文回传：证实原scorer会从Article/Actually/Answer/Against提取A、从TPB:提取B；pattern48跨长段后按ABCD成员顺序选择，pattern39也可命中思考中的拟输出引文。此前四题“正确/稳定”只能指原提取器计数，不能视作最终答案质量。新--score-audit同入口并行检查20轮原预测及96份已审HTTP控制，保留原分数，按pattern/互斥匹配类别分解计数，跨容器共享审计receipt合并；不改scorer/PT/生产路由或请求线程。78项主机测试通过，含真实shell双namespace、原分数保持及篡改拒绝。历史净少32正确中受此机制影响的规模仍待回传，不认定OSCAR数值已无错。见[证据与命令](accuracy_regression_20261031.md#confirmed-lexical-scoring-artifacts-historical-audit-2026-11-04)。

2026-11-04 已存题目CPU复核回传033851：两完整run共96份HTTP验证、同cohort、输入不变；两失败run仍跳过。首分歧index7–16，常见API领先候选差0/.125/.25，native亦复现，不能据此确定BF16/RNG根因。摘要因完整regex上下文过长把例子留盘；同入口新增--question-details，沿用已通过复核与源报告SHA、并行提取全部96条选项字母附近及回答尾部，按列压缩且只缩短上下文、不丢记录；不重启模型、不重跑HTTP审计。66项主机测试通过，包括真实shell/worker导出旧inspection格式、篡改拒绝、Unicode长度门；新增导出未获现场回传。见[回传与命令](accuracy_regression_20261031.md#saved-question-audit-returned-bounded-excerpt-export-2026-11-04)。

2026-11-04 单命令已存题目复核交付：用户要求每次提供执行命令；同入口新增--inspect-questions，CPU并行检查两侧已存HTTP/prompt/PT/scorer身份、答案匹配及尾部、首分歧与类别分布，不启动模型。共享目录显式询问/传参，无硬编码默认；跨容器摘要总量上限48,000字符、完整细节落盘。59项主机测试通过，含真实shell+子进程96份HTTP fixture及不改输入检查；现场回传见上条，生产/模型/线程策略未改。见[命令](accuracy_regression_20261031.md#one-command-saved-question-audit-2026-11-04)。

2026-11-04 四题六臂回传（用户011634/021542）：c871/9f各48请求完成，route/cleanup/release通过；两报告当前设备均列0–3，不沿用旧4–7假设。合并两下降题OLD 9/16、NEW 3/16，改善题OLD 0/8、NEW 7/8，稳定题两PT均8/8；选择性样本不能作整体精度。94/96条达到1024输出上限，第二下降题23/24为cushion regex提取；native重启亦改答案，根因仍未确认。下一步一次CPU复核两侧已存HTTP、匹配位置/尾部、历史类别迁移与首分歧，不需为读取已有证据重启模型。本次仅分析/记录，执行代码未改。见[结果与边界](accuracy_regression_20261031.md#selected-question-results-returned-2026-11-04)。

2026-11-04 共享目录补充（仅文档，待实施）：容器间可通过共享目录复制数据/日志；路径随用户/容器变化，必须明确询问当前各容器路径及共享挂载对应关系，用显式参数/配置传入，不硬编码或默认沿用历史路径。本轮现有脚本不改。见[交付要求](install_serve_cpu_parallelism.md#batched-checks-git-delivery-and-manual-copy-back)。

2026-11-04 下一轮批量交付补充（仅文档，待实施）：一次检查多个相关位置及其联动、对比覆盖两侧；一个受维护脚本入口，支持脚本全部提交推送供git pull下载。真机只能手工回传最多65,535字符，整块所需摘要（含两侧合并结果）须少行且不超限，完整证据落盘、失败/缺失不隐去，避免多次粘贴。本轮不改当前代码或脚本。见[交付与回传要求](install_serve_cpu_parallelism.md#batched-checks-git-delivery-and-manual-copy-back)。

2026-11-04 下一轮并行要求（仅文档，待实施）：用户要求调试/测试/分析尽可能多线程、充分利用可用CPU核心，重点缩短warm-up与vLLM启动；请求处理遵循vLLM原生默认线程策略。须协调TP/容器/嵌套线程池预算、请求前恢复线程及图兼容性，保留单脚本交付。当前执行代码/配置/测试不改，未新增运行或性能结论。见[具体要求](install_serve_cpu_parallelism.md#next-round-requirement-2026-11-04-documentation-only)。

2026-11-03 #180续证：用户122311 CPU合并报告20轮原分数全部复现，同一scorer，旧551/1270、新519/1270；先完成的122257仅有新侧10轮，partial不需重跑。两环境各54份HTTP一致性通过；所有127条真实prompt原被BatchEncoding/list接口不匹配拒绝，显式return_dict=False后111条满足诊断长度范围。新增同入口--question-controls，按已存分数选择2下降/1改善/1稳定题，native/旧PT/新PT各两服务、串行与混合、最多1024输出，共48请求/容器；仍保留原生服务argv/窗口/clip/生产源码。98项主机检查通过，新真机题目回放未执行，不把选择样本正确率或旧合成分数变化当作回归根因。见[排查记录](accuracy_regression_20261031.md)。

2026-11-03 六臂回传与CPU续查（#180）：用户111118/111104两环境各54个合成请求，native/OLD/NEW复测均有score变化、token字符串不变，真实保留prompt为0。当前原生依赖hash相同；不能由native也变化排除OSCAR或归因PT。诊断scorer指纹确认跨Python 3.12/3.14不稳定，改语义字段规范化并识别已核实的1月model wrapper；85项主机检查及两发布版×两解释器源识别烟测通过。单入口--saved-only一次复核已有六臂HTTP逐位置对照、scoring和prompt拒绝原因/CPU tokenizer；不重启模型、不改原失败/partial、生产/CANN/PT/clip/容差。现场重算结果与模型根因未确认。见[续查记录](accuracy_regression_20261031.md)。

2026-11-03 诊断入口修复（#179）：用户093918运行的离线评分报nonliteral type、native启动报缺acl。历史worktree只前置到PYTHONPATH，保留并绝对化原SDK路径；启动任何模型前在同一子进程环境检查ACL及原生依赖，失败不再轮流启动六臂。配置解析区分model与dataset后处理，验证模型去思考处理后再提取答案，原分数复算门保留。74项主机回归及AISBench已发布源码/config烟测通过；真机复验与质量根因仍待确认，生产/CANN/PT/clip/容差未改。见[修复记录](accuracy_regression_20261031.md)。

2026-11-03 单入口诊断交付：用户授权扩大批量检查并用git pull下载。新增scripts/diagnose_accuracy.sh，合并已有模型逐位置比较、原benchmark源受限离线评分、native依赖身份、已存pipeline检查和native/OLD/NEW各两次服务控制；含两条保留的真实prompt、两遍串行及混合并发。按签名完整源码匹配历史detached worktree，保留原binary及服务Python，避免git pull后旧loader拒绝/历史代码被替换；生产、CANN、PT常量、clip和容差均未改。71项主机检查通过；新六臂NPU尚未执行，根因未确认。见[单入口说明](accuracy_regression_20261031.md)。

2026-11-03 三臂完整模型诊断回传（#178）：新build060232及旧build075738两侧均completed/error=null，old_first/new/old_repeat各6条合成请求完成。全部PT/restart/serial-mixed及18对同PT跨环境比较生成token字符串相同，完整score记录不同。chosen logprob最大差restart为旧0.06644839/新0.03852910，PT swap为旧0.02295115/新0.07957816，跨环境0.09625134；不同位置的最大值不能相减归因，16-token合成输出一致不等于LongBench质量通过。下一步一次CPU读取已存逐token分数及benchmark评分schema，无新模型重跑/生产/CANN/配置/容差改动，根因仍未确认。见[排查记录](accuracy_regression_20261031.md)。

2026-11-03 同PT完整模型首臂复核（#178，用户045013报告）：两build各6条HTTP及四rank route/allocation复核通过，cleanup/release通过，原失败状态保持。历史窗口均1024/2048，独立snapshot页账同值；6个跨环境请求对token字符串相同、chosen logprob最大差0.0657469630241394。未把该有限观察归因为commit/PT或模型质量；新PT与重启复测臂仍缺，下一步沿用既有三臂脚本，无生产/CANN/容差改动。

2026-11-03 saved-model续证（#178）：两侧历史effective config均1024/2048，首臂各6份HTTP验证通过，serial/mixed生成token相同而logprob不同；route仍失败，不能据pairs=0断言跨build相等。真实target_cli主机复现临时目录删除snapshot JSONL，现从保留server.log恢复同一receipt并去重；独立显示allocation错误，HTTP描述性比较与route验收分列。40项本地检查通过；删除多余versioned传输副本，仅维护原脚本，无新NPU执行。

2026-11-03 post-request诊断修复（#178）：用户两build均过首臂请求/清理后，68条layout检查失败。已用真实SnapshotLayout复现陈旧“snapshot须小于native页”断言；独立component slabs改按PID/owner/步长/字节账检查，其他路由门保持。新增--inspect-saved一次CPU复核两侧已有响应、归档window及分配证据，原失败不改；35项主机检查通过，实际saved-run及完整模型结果待回传。生产/CANN/容差未改。

2026-11-03 诊断准备失败修复（档案#177）：用户两次调用均在服务启动前失败，分别为CPU离线校验缺少testing=True、当前sink未满足1024。仅修独立诊断的离线校验和默认调用测试；显式--historical-window只改诊断副本，完整打印配置差异并保存早期失败报告，不改target.json。21项主机测试通过（2.22秒）；修正版NPU/模型诊断待用户运行，不据当前配置差异归因历史精度回归。

2026-11-03 归档比较及完整模型诊断准备：用户回传的20轮归档均有127条非空预测、prompt hash集合一致，四项已提取生成参数相同；未取到逐题正确标志、token数或finish_reason，不据此宣称评分或截断已排除。新增独立`tools/probe_model_regression.py`，用户在各原服务容器一次执行旧PT→新PT→旧PT、每臂串行/混合三种合成请求，保持TP4/MTP/graph/sink1024/recent2048/clip/argv，隔离新编译缓存并验证衍生PT。15项新主机检查及7项收集检查通过（22项，2.62秒），包括中断和失败清理；完整模型NPU诊断尚未执行，根因未确认，生产/CANN/冻结容差未改。见[排查记录](accuracy_regression_20261031.md)。

2026-11-02 用户回传saved tensor复核：两build的32份生产完整输出hash和sample均逐位相同，32份clip-off writer输入/实际/期望也全部同hash。每侧241个K码、262个V码差异全在CPU量化决策边界附近，metadata/prefix/未写区域零差异；原失败门保持，未据此宣称模型根因。追加真实Python混合q4/C4、strided QKV、两层共享scratch、两步、prepare复用开关的4项host检查通过；原20轮逐题预测/归档配置自动收集器另7项通过，无新NPU或模型重跑。见[排查记录](accuracy_regression_20261031.md)。

2026-11-02 用户回传双build设备诊断：物理0/4卡各64例，生产clip的32例各自通过，涵盖q1/q4/C4/C16、writer字节、sink/recent K/V分别污染、重复执行及图回放；两个build打印的数值摘要相同，最大attention误差0.000213623046875。各32个clip-off对照均在writer raw字节检查失败，未进入attention；不能把整批写成通过，也不能据此认定模型回归根因。新增`tools/inspect_accuracy_pipeline.py`一次CPU读取两侧全部已存失败tensor和成功输出；10项主机检查通过，真实saved tensor结果见上条。生产和冻结容差未改；见档案#176及[排查记录](accuracy_regression_20261031.md)。

2026-11-02 配对设备诊断准备（后续设备结果见上条）：新增单文件`tools/probe_accuracy_pipeline.py`，在两容器用相同命令加载已有build和两份认证PT；64例覆盖q1/q4/C4/C16、clip开关对照、sink/recent K/V分别污染、页/ring边界、q1拒绝token高水位、重复执行与改输入图回放。13项主机fixture/metadata/ABI测试通过，外部路径启动及缺PT退出码/日志检查通过；当时未执行NPU，不作为设备/图/模型验收，生产未改。见[排查记录](accuracy_regression_20261031.md)。

2026-11-02 全链路续查：覆盖校准/TP映射、BF16中心化/旋转、clip/INT2、SoA物理页、sink/recent精确副本及共享scratch。重新编译现有CPU-debug harness，sink1024/recent2048的q4/q1共4例通过：污染未使用的INT2窗口副本后输出逐位不变，writer字节/标签严格相同，merge最大误差3.8147e-6，guards/reader输入保持；另214项既有主机测试通过（与此前计数重叠）。当前1024/2048策略下chunk→精度层变化反例，非现场分数归因。生产未改，C4/C16此窗口专项设备、真实异步/图和模型质量仍未验证；见[排查记录](accuracy_regression_20261031.md)。

2026-11-02 用户回传两份PT的CPU配对结果：新capture的64头window代理平均relative-L2为旧9.0439%/新8.5001%，exact为0.4211%/0.4101%；新旧输出仍相差9.5704%，不证明PT是主因，也不排除PT影响。旧capture缺失，未做raw配对；真实模型质量未复验。追加TP四rank/前后四卡头选择和native APC-off强制none的主机检查，生产未改；历史build/栈/图缓存证据合并为一次自动发现采集，见[排查记录](accuracy_regression_20261031.md)。

2026-10-31 质量回归排查：c8712740→9f29433 十轮日志按 overall top3 复算为45.93→43.57，hard43.65→39.68。107份生产CANN文件与默认candidate配置相同；257项主机测试及6个subtests通过，新增完整GDN mixed metadata排列/图切换检查。现场根因未定，生产逻辑未改，无设备或模型复验；见[排查记录](accuracy_regression_20261031.md)。

> 2026-10-28 window分支合并：用户要求保留全部sink1024/recent2048修改；本分支仅撤销decode批量Cast，保留原窗口源码与C4/C16组合。上游232b/34bc整文件身份要求仅适用于上游分支，本分支使用1e1665e保留门和decode逆变换逐字节证明。详见 [合并说明](window_preserving_merge_20261028.md)；不继承上游设备或性能验收结论。

以下2026-10-28记录为上游分支证据；本窗口分支的合并与验证见 [本轮合并说明](window_preserving_merge_20261029.md)。
2026-10-28 当前修复：PC align的warm spec-width prefill也会被错误fold为decode，读写错误GDN checkpoint。已扩展#163的原生prefill分类与图接缝修复，207项相关主机回归通过，全部生产CANN与614c相同。固定candidate自动启用；四项模型验收状态不据本地反例升级。见[状态修复与范围](gdn_prefill_state_20261028.md)。

2026-10-28 后续裁决：撤下已提交bcbf4153；新MTP/APC方案因精度或命中/容量反例未放行，未新增生产优化或提升任何设备/质量/性能验收状态。四项质量和32K/64K性能保护的共同目标仍未完成，见[本轮裁决与证据](precision_followup_20261028.md)。

2026-10-28 质量续修：用户最新单轮127/127、FAIL=0，accuracy/easy/hard/short为38.58/44.19/35.71/38.58，进度19:04、API1173.43秒。上一轮native_exact默认政策撤下，current-only/probe恢复已获32K/64K性能确认的614c实现，清除旧配置残留；[失败与撤下记录](native_exact_current_precision_20261028.md)、[用户原文节选](../reports/precision_followup_20261028/user_result_20261028_080248.txt)。这不是新的十轮top3统计，不将撤下、局部数值反例或主机回归写成模型质量达标；四指标各<1点与性能保持仍须同时成立。

2026-10-28 用户确认34bc的64K达标、32K及以下退化30%；该组合的双目标判定为失败。当前修复按阶段统一撤销decode批量Cast并保留C16，禁止输入长度特判；[修复记录](universal_regression_repair_20261028.md)保存原基底与长prefill源身份。32K、64K必须同时满足，不能以单项通过覆盖另一项退化。

2026-10-27 直启CPU并行：CANN编译按可用CPU数传入jobs，worker初始化/暖机局部提升PyTorch线程并在每次调用后恢复；图编译/捕获保持请求期线程数，TP4请求处理默认不变。42项针对性主机测试通过；未执行NPU、CANN重编或启动性能测量，不升级设备/图/质量/性能状态。见[行为与验证说明](install_serve_cpu_parallelism.md)。

2026-10-27 长上下文：固定16384/当前APC配置，交付 official C16 finite/可见性与q4/q1转换优化；详细源码、主机工作量、CPU配对与CANN证据见[分析报告](long_context_optimization_20261027.md)。用户报告的既有32K达标和64K慢10%单列；本轮新核的NPU、图、模型质量与两长度性能不据本地验证升级，下方42项保持原状态。

2026-10-23 PC续修：活跃请求保留原生GDN prompt checkpoint引用，修复主机复现的并发decode周转后联合命中丢失；共享、释放、async接缝见[报告](prefix_checkpoint_retention_20261023.md)。无本轮NPU/图/模型质量/性能验收，42项状态不升级。

2026-10-21 v4数值修复：candidate使用统一旋转域、FP32 partial合并后一次逆旋转及固定forward精度边界；current-only、MTP、APC和新gate一起切换。源码/主机/CANN/CPU指令证据分列于[交付说明](official_math_v4_20261021.md)。C04/C05/E01的旧版本记录不冒充新版本真NPU验收；D08图/服务、模型质量及E06性能没有本轮目标证据，42项编号与未完成状态保持。

2026-10-20 C16定向优化：基于既有timer，仅减少完整历史tile有限性归约的多余结果发布，以及BF16转换的逐repeat发射。candidate已接入；原核保留显式control，现有timer文件不改。完整C16 CPU-debug 12例、helper 355例、55能力CANN fresh构建通过；主机148通过/3项基底已有静态失败/1项平台跳过。真NPU完成、图回放、模型质量和速度未验收，下方42项不升级。[变更与证据](c16_targeted_optimization_20261020.md)。

2026-10-20用户回传C16诊断完成：32K→16请求passed、四rank共68次调用valid、目标层覆盖完整且issues=0；64/64个目标调用的主AIV首位具体阶段均为softmax_math。仅确认本实验范围，不将42项整体或全模型质量/性能升级。[完整拆解](c16_breakdown_analysis_20261020.md)。

2026-10-20 C16启动修复：图缓存输入契约校验与稳定命名空间、quiet启动worker失败快速退出已接入；保留原生graph/MTP/argv，真实CPU AOT与子进程验证另列，NPU启动状态不升级。[故障与修复](c16_startup_fix_20261020.md)。

2026-10-19 C16内部诊断：独立计时克隆拆分读取、解包、QK/softmax/PV、状态周转及同步等待；实际服务输入与原核逐位比较，普通启动不启用诊断。主机、CANN编译、功能及真实NPU计时分别记录，下方42项不因工具交付升级。[一键入口与计时口径](c16_internal_breakdown_20261019.md)。

2026-10-19诊断专项：新增32K native BS4 / OSCAR BS4 / OSCAR BS8的小批量timer/PMU一键入口，125项主机回归通过；没有运行目标NPU/性能测量，下方42项不因计时工具交付升级。用户运行后才分析计算、片内搬运或HBM瓶颈。[设计与证据边界](timer_32k_diagnosis_20261019.md)。

2026-10-18：默认原版Qwen3.8-27B（无强制ascend量化、按原生RoPE），保留Qwen3.5/W8A8选择；默认官方qqt/sst校准和新BF16/144B数学路径，性能测试停止。main/stable未动，真实NPU/图/模型质量未据本地证据升级。见[本轮实现及边界](qwen38_official_alignment_20261018.md)。

2026-10-16独立BF16分支：基于主分支7047ce36，main/stable保持不变。q4/q1/C4/C16采用BF16乘数、FP32累加与softmax/LSE；完整48cap CANN/Torch新构建及官方CPU-debug正常/错误路径通过。按用户最新指令停止测速，真机执行/图/服务/质量由用户验证，下方42项不升级。见[计算合同、证据与直启命令](bf16_attention_20261016.md)。

2026-10-15本轮最终：主分支候选已叠加B1、Rv复用、C16有限值批读/成熟簇跳步、q4有限值批读、Q Batch8及受真实NPU门保护的mixed prepare复用；440主机检查通过，最终fresh CANN/Torch44cap通过且121源三方匹配。未访问目标NPU；设备/图/模型质量及32K/64K相对原生>30%仍未验收，下方42项状态不因此升级。[证据与入口](stable_optimization_20261015.md)。


2026-10-15：stable `f96820f1`同步主分支，完整启动参数冻结。用户接受C16 B1为新优化基底，取消单项1.15倍硬门，最终32K/64K相对原生>30%目标保持。B1的C65完整CV同库1.22568倍、44能力CANN构建及CPU/主机验证分别有证据；不新增NPU/图/模型性能通过结论，不改变下方42个checkpoint。当前默认APC关闭且显式16384，以本段及启动文档最新指令覆盖旧默认。见[本轮报告](stable_optimization_20261015.md)。


本表保留启动文档稳定ID。`passed`仅限该项声明范围；本项目整体未完成。CPU测试、Python wheel、CANN编译、设备完成、图捕获、图回放、性能分别列出。主分支为 `codex/oscar-ascend`，本轮候选位于 `codex/oscar-bf16-attention`，远端为用户指定GitCode仓库；推送状态以最终Git提交/远端校验为准。

| ID | 状态 | 要求 | 本轮证据/缺口 |
|---|---|---|---|
| [x] A01 | passed | 建立 reference 清单，锁定 OSCAR PR 与相关 vLLM/Ascend commit，确认未参考失败仓库。 | docs/reference_manifest.md；reports/local_environment.json；两棵native树HEAD/status和全参考文件指纹。PR/paper为提供的快照pin，无独立git历史。 |
| [ ] A02 | in_progress | 记录实际软件、NPU、CANN/编译环境、模型配置和原生源码状态。 | macOS与Lima VM环境已记录；VM CANN9.1/Torch2.12 CPU，非目标Torch2.10/NPU。用户要求移除真机启动环境审计，实际目标调用结果由探针记录；该项不作为部署前置闸。 |
| [ ] A03 | in_progress | 跑通原生目标配置的基线，保存命令、输入、版本、MTP/图模式与资源记录。 | 用户提供了2026-09-07原生同负载服务片段（档案#137），但本轮版本、完整命令、逐请求输入和计时证据未配对核实；不可作为当前正式基线。 |
| [x] A04 | passed | 读懂第 3.3 节调用链，记录 FULL/GDN、TP、KV 分组、MTP 和图模式的真实入口。 | docs/runtime_implementation.md；tests/test_runtime_native.py执行真实native分组、manager、reshape、MTP/图builder方法；目标worker执行另列D08。 |
| [ ] A05 | in_progress | 核实第 4 节全部歧义，给出层/组/Tensor/地址映射与字节来源。 | 动态C/M/P与B2304公式、真实native config/形状函数已验证；MTP3示例C30720/P817152；#127补齐prefix关闭的none模式，Bfull2816、GDN请求块262144，真实页初始化复验待回传。 |
| [x] A06 | passed | 读取 PR 的配置、旋转、量化和精度验证方法，完善本 Checklist，列出仍缺失的输入。 | docs/semantics.md；ops/reference.py、rotations.py与独立PR语义测试。 |
| [ ] A07 | in_progress | 任务开始时已把 `issue1_full_record.md`（含第三部分 [74]~[86]）完整读一遍并掌握其查表用法（症状速查表 → 条目跳转），并将其中与当前任务相关的故障模式登记进第 8.2 节回归检查；确认不会参考任何失败 OSCAR 实现的代码（第 0.2 节红线）。 | 已阅读启动文档全约束、D.4全文、档案速查/总索引与相关条目；子代理分别查读各子系统。未把26,251行档案逐字通读签成完成。 |
| [ ] B01 | in_progress | 产出 `docs/design.md`，列出外部新增文件/函数/类及其包装的原生入口。**结构必须符合第 5.0 节**：全局端到端架构（生命周期图/联动矩阵/时间线/两本账）先行，逐点展开固定六问，自审清单逐项打勾；碎片化设计视为 B 阶段未完成。 | 全局设计/矩阵/时间线/两本账/差异与D.4四问齐全；四条性质中的真实性能与H18仍未过。 |
| [ ] B02 | in_progress | 完成请求窗口、物理页、GDN 隔离、TP 分片、页生命周期和 MTP 提交/回滚设计。 | canonical物理页snapshot、MTP slot-derived位置、prefix/回滚方案已实现；真实native方法与CANN CPU-debug通过，NPU生命周期未运行。 |
| [ ] B03 | in_progress | 给出所有 payload、元数据、padding、workspace 和总 HBM 公式，证明压缩收益可落地。 | 真实native allocator/grouping/LCM/hash/manager与动态字节账已验证；实际NPU容量收益仍未测。 |
| [x] B04 | passed | 完成算子清单、AscendC 融合划分、Decode Stage1 伪代码和逐阶段读写流程。 | 七个AscendC符号完整源码、ABI、Cube/Vector/同步/UB与GM预算；docs/operator_inventory.md、cv_implementation.md、rotation_pipeline.md。 |
| [ ] B05 | blocked | 给出 decode 计算量、HBM 流量、MTP 跨 query 复用和 Host 调度预算。 | H18总历史读取亚线性与精确dense attention存在数学冲突，已提出澄清。 |
| [ ] B06 | in_progress | 固定功能、精度、性能测试方法和验收门槛，设计一键脚本及错误清理流程。 | PR容差未改，部署/故障处理/测量与profiler工具已实现；模型级质量门槛仍待实测前定义。 |
| [ ] C01 | in_progress | 独立插件/算子工程可安装、可编译、可加载，原生源码未修改，安装脚本不使用 `cp`。 | Python包及CANN9.1/910B4交叉编译/链接通过；独立direct-launch库采用源签名SONAME，非custom OPP vendor。node93后续构建及75项store/merge原语NPU执行通过，确认已越过#125加载故障；后续已完成TP4/MTP编译及KV预算，后续已通过短请求，长请求无进展（#129）。 |
| [ ] C02 | in_progress | 版本能力 probe、延迟注册和幂等 Hook 通过 CLI、API server、各 worker 初始化验证。 | 轻量可撤销hook、factory、binding、真实native类/方法契约通过；实际TP4 worker已走到缓存分配后的MTP metadata初始化；#128修复显式虚拟块副本，后续启动待真机确认。 |
| [ ] C03 | in_progress | 实现并验证 INT2 编码、旋转/裁剪/量化、KV store 与 Recent→History 增量迁移。 | AscendC rotate/clip/quant/pack/raw snapshot已实现，官方CPU-debug通过；node93的store原语及非法值/边界NPU用例通过，融合旋转/裁剪路径仍未验收。 |
| [ ] C04 | in_progress | 实现真实 fused INT2 CV Decode Stage1（CV=Cube/Vector，见 H07 注），并完成必要的分块/分段输出合并。 | 真正Cube QK/PV/逆旋转与Vector SIMD解包/softmax已编译、CPU-debug通过；node93首个CV用例D64/Q1/context17输出超差（#126）。已定位并修订query有效行→padding的MTE3→V同步缺口，目标复验/性能未完成，H18冲突保留。 |
| [ ] C05 | in_progress | Sink/Recent Attention、History Attention 和参考数学语义一致，数值稳定。 | 三source causal/GQA与稳定LSE真实CPU-debug通过；node93 merge原语NPU用例通过，但CV首用例输出超差，其LSE断言尚未到达（#126）；完整数值验收未通过。 |
| [ ] C06 | in_progress | 实现原生页表兼容的物理分配与视图，GDN 不受影响，HBM 中无冗余完整历史副本。 | 真实native grouping、BlockPool、Full/Mamba managers与GDN reshape执行通过；production raw分配与view已接通；#127修正none模式容量，保留GDN原对象、分组、原生状态数；最新真机已通过KV容量计算并进入分配后MTP初始化；#128元数据副本修复后需继续复验。 |
| [ ] C07 | in_progress | 在确有需要的路径提供有界恢复能力，证明 decode/verify 不走全历史恢复。 | prefix直接保留有界canonical BF16 snapshot，无全历史恢复函数；设备tag不匹配显式错误，CPU-debug故障注入通过。 |
| [ ] D01 | in_progress | 首次 prefill 正确，未引入不必要的重复压缩和恢复。 | current chunk直接精确attention后仅压缩新KV，AscendC CPU-debug通过；真实模型首次prefill未测。 |
| [ ] D02 | in_progress | chunked prefill 正确，已处理历史不随每个新 chunk 重搬运或重压缩。 | 旧history在CV tile内消费，无旧chunk重复quant或完整恢复；真实模型chunked prefill未测。 |
| [ ] D03 | in_progress | 普通 decode 持续进入压缩历史路径，无全历史 BF16 HBM 恢复。 | INT2 fused路径与静态shape自适应split已实现并CPU-debug验证；真实模型decode未测。 |
| [ ] D04 | in_progress | MTP draft/verify 与原生流程一致，完整接受、部分接受、完全拒绝后的缓存和 GDN 状态正确。 | 实际native MTP拒绝语义已复现并修正：后续draft按slot/无序BT恢复逻辑位置；CPU回归与CANN CPU-debug通过，NPU未测。 |
| [ ] D05 | in_progress | MTP 多 query 复用历史 tile，读取量测量支持“不随 `q_len` 线性倍增”。 | Mq64容纳GQA6×MTP4；split历史分区互斥、真实多split CPU对拍通过。NPU读取流量待profiler。 |
| [ ] D06 | in_progress | 混合长度和 prefill/decode/verify 混合调度正确，不依赖逐请求 Python 热循环。 | 设备批量metadata、mixed Q1/Q4、多KVhead、padding孔洞与17query跨tile CPU-debug通过；真实异步混合调度未跑。 |
| [ ] D07 | in_progress | 16K、32K、50K 长输入实际使用 OSCAR，跨页与跨窗口边界均正确。 | node93串行16K/32K/50K请求已HTTP完成（档案#130）；混合并发曾撞300s死线（#131），完整跨页/窗口数值对拍未验收。 |
| [ ] D08 | in_progress | TP=4、异步调度、目标图模式和 W8A8 权重量化共存，所有 rank 路由正确。 | TP4/MTP服务和图回放日志已出现（档案#129/#135/#138）；需保留图捕获返回、逐rank路由、真实回放及精度各自证据，不能以HTTP 200代替整项通过。 |
| [ ] D09 | in_progress | 前缀缓存、页共享/复用、请求取消/结束、抢占恢复等目标环境可达生命周期通过验证。 | 真实native block manager与canonical snapshot/回收代数已验证；全服务prefix/取消/抢占待NPU。 |
| [ ] E01 | in_progress | 核心算子对齐参考；覆盖 pack/unpack、量化边界、尾块和 attention 数值误差。 | CANN交叉编译、官方CPU-debug和CPU oracle通过；node93逻辑npu:0通过75项原语NPU探针（54store/21merge），随后首个CV数值用例失败；probe-cv的3项通过仅为Python/源码契约测试，其余CV/旋转用例因maxfail=1未由该日志证明完成。 |
| [ ] E02 | not_run | GDN 隔离检查通过；FULL 量化后的层输出、模型输出与约定质量指标达标。 | 真实目标环境尚未运行；所需生产核心或验证仍未完成。 |
| [ ] E03 | not_run | MTP 接受率、接受长度、输出正确性和有效生成吞吐完成对照。 | 真实目标环境尚未运行；所需生产核心或验证仍未完成。 |
| [ ] E04 | not_run | 固定 token 数和固定 HBM 预算两种口径下证明真实缓存收益，计入全部新增开销。 | 真实目标环境尚未运行；所需生产核心或验证仍未完成。 |
| [ ] E05 | not_run | profiler 证明无禁止的 CPU/AiCPU 数据处理、同步、冗余 KV 双写及全历史恢复。 | 真实目标环境尚未运行；所需生产核心或验证仍未完成。 |
| [ ] E06 | failed | 按第 10 节逐工况比较原生性能；无未解释退化，不以平均值掩盖慢项；**任何算子/相位耗时不得差于附录 D.1 原生基线**（上一版 dequant 6.5s/卡的崩盘即判失败的标准，见附录 D.3）。 | node93的16K阶梯与用户32并发日志已暴露严重性能问题（档案#134/#135/#137-#139）；本轮没有严格配对的当前原生报告，也没有修复后性能通过证据。K1→K4约4倍墙钟受16K每步token预算混淆，不能单独归因算子串行。 |
| [ ] E07 | in_progress | 对照第 8.2 节验证历史故障防护，保存实际覆盖结果而非仅声明"已避免"。 | 历史故障约束已落实；本轮VM发现Log alias与Matmul Init重载问题并修复；CANN plog本任务PID诊断与失败保码通过本地测试。node93回传已登记#123–#126；后续75项原语NPU执行通过确认加载错误已越过，首个CV数值用例暴露query缓冲同步缺口；源码修订后的CV真机复验待回传。 |
| [ ] E08 | in_progress | **无回退逻辑验证**：静态审查 + 全量工况扫描证明代码中不存在任何回退/降级路径；16K/32K/50K 与各种 batch size 下 OSCAR 压缩路径全部实际命中（H13/H17），不存在静默走原生 BF16 全历史的分支。 | 静态/路由/错误注入通过；长序列真实压缩路径命中仍需目标probe。 |
| [ ] F01 | in_progress | 一条 Bash 命令完成安装、编译、所需校准、probe、资源清理和正式启动。 | 一键安装/编译/NPU算子与CV/旋转对拍/自动旋转文件/TP4服务probe/清理/正式服务；默认0–3卡和8989端口，实时输出并落盘。#138确认探针→清理→正式服务首度走通；后续性能实测严重退化，不能据流程完成宣称性能或精度通过。 |
| [ ] F02 | in_progress | 验证正常退出、失败退出和中断后的清理，重复执行不会遗留 worker 或加载旧产物。 | 真实CPU子进程/HTTP/超时/信号/释放失败与诊断故障注入通过；NPU资源回收尚无实证。 |
| [ ] F03 | in_progress | 正式服务按目标配置启动并完成真实请求，记录 OSCAR compressed decode/MTP 路由证据。 | #138一键流程已进入正式serve；用户随后通过service_direct.sh对OSCAR服务发出请求并获HTTP 200（#137），但正式服务的完整路由、质量与负载性能证据尚未验收。 |
| [ ] F04 | in_progress | 交付代码、设计、完整 Checklist、测试/性能/显存报告、日志及 README 中的一键命令。 | 源码、设计、VM日志/报告、README和测量工具已交付；真实模型精度/性能/容量报告尚缺。 |
| [x] F05 | passed | 检查所有硬约束和未完成项，最终结论准确列出已验证范围、失败项及阻塞项。 | 本表和reports/local_validation.json严格区分源码、编译、CPU-debug、NPU/图/性能；未测项保留未通过。 |

## 当前必须正面解决的事项

2026-10-12：prefix caching 纳入必需兼容项，用户要求所有服务启动入口默认显式开启；两个固定 candidate 命令无需额外参数。用户报告启用时报错，具体错误栈未提供；显式参数传递和APC下mixed split已修；原生生命周期/分叉快照/正context的main与first-MTP/入口188项主机检查通过，默认开启的关键64项通过，两轮独立源码审查未发现新增缺陷。不得将旧的“prefix 已实现”概括当作本轮兼容通过；主机、NPU/graph、实际命中请求分别取证，详见 `docs/prefix_caching_compatibility.md`。

2026-09-29（#152）：64K/120×512同任务，OSCAR3331.55s vs native1371.97s，E06失败；不重跑AISBench。新mixed四组设备oracle通过并确认N16384/S1 q4与带历史prefill CV开销。候选增加独立balanced/C16，保留fe0与已测fast/C4/q1算子；固定`install_serve.sh --variant candidate`自动启用新路由，新真实NPU AB/图/错误传播门接`--probe-only --diagnose-mixed`。本地证据与新NPU待验状态见`docs/mixed_cv_optimization.md`，不因源码/编译/CPU成功标E06通过。

2026-09-28最新用户报告约16min，原生约8min；E06仍未通过。新片段中相同Running25/Waiting7时OSCAR生成17.2 tok/s、原生125.3 tok/s，而OSCAR prompt吞吐归零的三个窗口生成均值296.6 tok/s。线索集中于混合长prefill期间的推进速度，不能把峰值当作整程收益或把共用eager规则当作唯一根因。源码和计数口径见`docs/mixed_prefill_analysis.md`。新增可选`--probe-only --diagnose-mixed`只测实际candidate CV/current FIA/merge组合；NPU数据待回传，不新增算子精度或性能通过结论，直启candidate继续使用已交付优化。

0677bcb fast unpack真机门已通过：五个热形状耗时降低11.34%–28.96%，精度/指定独立图/性能门passed，详见`reports/target_fast_unpack_pass_20260928.txt`。E06完整服务8分钟目标仍未验收。固定交付入口为`install_serve.sh --variant candidate`，已与probe共用候选预设并通过68项相关主机回归；每轮须同步实际路由，不能仅更新probe。默认与后四卡行为不改。

最新用户反馈candidate约19min vs原生8min，E06仍未通过。本轮已实现三种独立fast unpack CV（q4/q1/C4），原FE0/C4/q1/profile文件字节未改；CANN及官方CPU-debug22/22通过，含65536×8整数码和21项整CV/特殊half/错误用例。目标NPU精度、图及5个热形状收益由新增fast-unpack门裁决，不能用本地通过宣称8分钟完成。源指纹`reports/fast_unpack_local_validation.json`，分析`docs/fast_unpack.md`；不再要求AISBench。

用户指定的直启部署模式：`install_serve.sh --variant candidate --rear-cards`仅本轮使用物理卡4,5,6,7和端口7878，安装/编译/旋转准备/服务共享有效配置。原target.json及不带rear-cards时的行为不变；11项主机编排测试通过，不记为新真机验收或错误条目。

#151：928edb3真机q4原生与OSCAR oracle/profile比较已完成，native1.4509ms、CV+merge15.4011ms；关键历史AIV解包占其task span64.71%，AIC KV等待81.25%。最终报告被run_phase同名状态JSON覆盖导致父门失败；现分离`q4-hotpath-report.json`并以真实子进程回归（13 passed），不放宽证据门、不要求重跑。保留终端关键向量，完整被覆盖报告不可恢复，不能称已保存全部profile。E06仍未通过；下一优化依据见`reports/q4_hotpath_findings_20260928.json`。

直启入口配置补齐（#148/#150，主机变更不记新真机错误）：`install_serve.sh --variant candidate`现在向安装/编译/旋转准备和正式服务统一传入启用C4/q1的本轮配置，并打印SERVE_MODE；不修改原target.json，不运行探针。省略variant遵循输入配置，baseline显式选fe0，q4内部profile不进入生产。6项主机编排测试通过；未以此新增设备或端到端验收结论。

2026-09-28 q1真机复验：a13af95、`observe-20260928T031553.257802Z`全部短probe门通过；q1 N128/S3 45.112→13.807ms（独立图/逐位passed），N16384/S1 137.883→20.544ms（逐位passed、该形状graph未跑）。C4继续通过，q4 S3原fe0仍约15.3ms。新q1设备精度/指定独立图/局部收益分别有证据；完整TP4服务和E06的8分钟目标仍未完成。原文见`reports/target_q1_schedule_pass_20260928.txt`，不重跑AISBench。

q4诊断接入同一`--probe-only`：原生paged BF16 FIA与OSCAR CV+merge的未插桩Event对照、独立profile的每核/每引擎/每来源计数，分别验证oracle及fe0逐位。profile不进入生产，fe0/C4/q1三内核字节不变。CANN编译和CPU-debug2/2通过；新native API与profile真NPU仍待测，E06不因诊断工具通过而解锁。见`docs/q4_diagnostic.md`、`reports/q4_profile_local_validation.json`。

2026-09-28实际负载片段续记：835fc22已过C4 NPU/独立图门并启动服务；用户完成一次AISBench，后续禁止要求重跑。rank2 decode32同一步428.101ms，目标整图293.687ms，MTP后两次q1 CV合计97.146ms；源码确认这些历史任务最多6/20核参与。独立q1调度候选保留fe0数学、全部padding和图地址，只将任务分配粒度改1；原fe0/C4文件不变。短probe新增N128/S3、N16384/S1和图门，`--probe-only`不拉模型。片段无法确定完整AISBench新总耗时或质量，E06仍未通过；采证与分析见`docs/observation_20260928.md`。

本轮q1候选的CANN编译与官方CPU-debug5/5通过，主机119 passed、28 NPU skipped、4 subtests passed；证据`reports/q1_schedule_local_validation.json`。C04/C05/E01的新q1 NPU与图仍待测，C4此前的真机通过证据保留，E06整体仍未验收。

2026-09-28更新（#150）：C4真NPU9/9逐位、6个有效oracle及独立图捕获/回放通过；成熟20K算子耗时下降26.44%，无簇decode32慢0.104%使服务门rc2。新host分流让不可能成簇的短query保持fe0 INT2核；同算子自比仅报告重复性，C4分支仍过冻结速度门。57项主机回归通过；完整服务图、实际负载及E06端到端追平仍待测，不将单算子结果当成22分钟的归因。

1. H18复杂度口径；精确attention需要读取全部压缩历史。
2. 已实现的CV/rotation/clip在目标NPU上的精度、图、性能验证。
3. 已实现的prefix、GDN隔离、MTP和固定buffer在真实完整模型上验收。
4. 本次配置已按附录 A/F 固定0–3卡、8989端口和ascend910b4；最新node93复跑进入service-probe并加载TP4/MTP模型；#127已被后续运行越过；#128的MTP虚拟块视图修复后需重新验证服务启动。
5. 模型质量门槛在实测前冻结；paired基线、NPU精度/图/资源/性能逐项过门。

本地构建/测试结果与失败细节见 `reports/local_validation.json`、`reports/pytest.xml`、`reports/build.json`、`reports/readiness.json`。档案#123–#126记录用户回传的node93真实故障与源码修订；#125加载故障已由后续75项原语NPU成功执行越过。最新原文保存在`reports/target_cv_failure_input.txt`，其中首个CV数值用例失败，完整模型、图和性能仍未验收。

本轮 #127：原文 `reports/target_uncached_layout_failure.txt`，关闭prefix时的FULL页布局修复保留全部原生GDN状态。新日志到达服务探针但没有HTTP健康/图捕获/回放成功证据。

本轮 #128 原文为 `reports/target_metadata_block_failure.txt`：编译及初次profiling已返回，容量值仅为原生估算；MTP虚拟块副本修复后仍无正式请求/图回放成功证据。

#129：短请求的实际HTTP完成证据已出现；长请求无完成记录。已修复源码任务分布和未来tile冗余，并新增硬截止及显式debug同步；完整16K/32K/50K与性能仍需真机重跑。同步调试结果不能用于原生性能比较。

#130：用户新日志确认128/16K/32K/50K串行HTTP请求均完成，各生成16token；混合并发仍在进行，不能宣称全流程/质量/性能通过。原文见reports/target_serial_50k_progress.txt。本轮分块DMA优化经过438项本地测试和67项官方CPU-debug，目标性能复验待回传。

#131：混合并发四请求中mixed-1/2/3全部撞300s请求死线，service-probe相位失败（mixed-0-128完成，清理与资源回收正常）。attention_progress心跳证明全程推进、非死锁：49K KV每FULL层组4–15s，混合约99K prompt token共享16384-token引擎步，失败性质为当前CV内核速度下的时间预算。300s死线与PROBE_LENGTHS未动；内核级优化待OSCAR_TIMING=1真机打点定位。原文为用户回传摘录及真机20260922T081333.912496Z日志。

#132：OSCAR_TIMING=1打点（20260922T084539.494672Z）确认host launch全部亚毫秒，墙钟为设备执行以prepare背压形式呈现：串行49K KV mtp prepare host_s=7.38s×4rank、layers.63窗口约22s；混合16K约1.5s/层组、32K约4.4s/层组。设备成本随KV近似线性，CV历史扫描为主项；GDN与FULL的逐kernel拆分需设备trace（原生profiler窗口或ProfileSession+tools/summarize_profile）。验收边界未动。

#133：原生TorchNPUProfilerWrapper的/start_profile与/stop_profile窗口在真机20260922T093958Z杀死全部四个worker（start报线程亲和错误，stop在RECORD状态触发四份segfault→EngineDeadError），探针失败。该HTTP profiler集成已整体移除；逐相位设备时间改由OSCAR_DEBUG_SYNC检查点+tools/summarize_timing提供（一键入口scripts/debug_service.sh），同步值仅用于归因。

#134：debug-sync归因（20260922T104823.837447Z）给出设备时间单瓶颈：fia（CV注意力内核）device_s=2463.859/868次/p95=7.166s，约占99.3%；stores/rotate/merge/guard合计≈18s，prepare≈0.7s（原生GDN开销可忽略）。混合超时依旧（归因运行不验收）。CV内核历史扫描是唯一优化目标。

#135：#134内核微调（逐行区间masking替代逐元素标量读写）真机复测：fia均值2.839→2.054s/call（-28%）、p95 7.166→5.043s（-30%），有效但未达量级；debug-sync下混合并发首次300s内完成、whole-service passed。deploy的full-service门却与探针自报passed矛盾（门已改为打印实读status/resource_release），待service-probe.json实读值裁决。CPU-debug 24项与CANN VM编译、20000例等价模拟、450项本地测试通过。

#136：full-service门失败根因为文件名冲突——探针报告`service-probe.json`与run_phase相位账本`<name>.json`同路径，探针退出后账本覆盖报告。探针全门本就通过（probe_result.log：passed/passed）。报告改名`service-probe-report.json`，测试含账本覆盖回归；门保持严格。正式服务仍待下一次真机全绿。

#137：用户提供OSCAR与原生同配置同数据集32并发对照：原生Running 1→26、聚合gen 156 tok/s；OSCAR Running停滞2–4、gen 0–0.7 tok/s。差异链闭合于CV内核（#134/#135），MTP/调度/GDN/量化排除。功能探针保留为验收证据；新增真实负载性能测量相位（32并发20–30K、计数器吞吐、爬坡采样），只测量不验收，写入report["performance"]。

#138：一键流程首次走完探针→清理→正式服务（#136修复生效）；真实负载首测completed=3/32、prompt_tps=499、gen_tps=0.2。修正收集循环误捕单请求超时的记账bug。按用户指令改为并发阶梯probe（臂1/4×16384，调度/算子/访存三层分离，收尾自打CONCURRENCY_ARM/VERDICT）；impl相位补requests字段，TIMING_BUCKET加reqs维度。

#139：并发阶梯诊断快路径`scripts/probe_concurrency.sh`（--ladder模式，跳过安装/编译/功能相位）；心跳1秒间隔下用`summarize_progress`从心跳差重建每层驻留wall（臂窗口×reqs×KV分桶，跨臂空档单列）。一条命令出齐调度/算子/访存三层证据，诊断不冒充验收。

2026-09-23复核（档案#130–#139；分析见`docs/performance_findings_2026-09-23.md`）：#137中“差异链闭合于CV、排除调度/MTP/GDN”和#139中“心跳差为每层算子/访存成本”的表述超出所贴生产日志。#134/#135的独立debug-sync运行确实把主要同步时间归于FIA，但与本轮生产负载不是同一计时；本轮16K阶梯K1=19.0秒、K4=76.5秒，每条请求恰好占满16384-token调度预算，约4倍墙钟不足以单独证明算子串行。`PROGRESS_BUCKET wall_s`是四rank宿主心跳间隔之和，含其他工作，不是设备算子时间或HBM访存量。用户32并发服务片段缺逐请求usage/TTFT、当前版本配对原生证据和模型级精度门；E06仍为failed，E02/E03未验收。此处为旧条目解释边界的更正，不追加新的真机错误编号。

本轮探针改版（防档案#94/#95/#129/#131/#136/#138/#139）：`tools/service_probe.py`在正式一键功能门后发4条20/23/27/30K不等长的synthetic streaming请求，严格记录TTFT/TPOT、终态usage、metrics及失败；任一诊断请求或指标缺失即阻断正式serve。正式serve中的`benchmarks/passive.py`只观察用户原客户端负载；`tools/summarize_progress.py`明确区分四rank心跳累计与设备算子时间。独立`tools/probe_native_current_fia.py`仅为真机可行性实验，不进入生产路由。此轮本地全仓pytest 466 passed、124 skipped、6 subtests passed；未运行新一轮目标NPU，未修改AscendC、`references/`或冻结精度阈值，E06仍不通过。

一键配对改版（用户要求一次启动、少量可复制日志；档案#70–73/#94/#95/#125/#131–139）：`scripts/install_probe_serve.sh`自动在同一次调用中先跑原生4路20/23/27/30K synthetic、确认进程和NPU释放，再跑OSCAR完整服务探针及相同4路synthetic；性能诊断每路输出64token，功能探针仍16token，300秒死线不变。`tools/paired_concurrency_probe.py`按冻结延迟/吞吐比值逐请求比较，任一失败或证据不足阻断正式serve；单批次、预热不完全配对，因此结果不解锁E06。终端默认compact，仅少量阶段/资源状态、失败和至多8条配对`PERF_*`摘要，完整日志/真实退出码落盘。`scripts/probe_concurrency.sh`作为省去完整安装/功能门的单命令快路径，自动核实签名复用或重建AscendC，新构建须先过真实NPU CV/旋转数值门和资源释放，之后顺序跑原生与OSCAR、每轮确认资源释放。正式一键流程强制本轮新鲜NPU数值探针一次，避免与快路径缓存证据混同。旧16K/16-token性能阶梯已移除；原有16-token功能门仍保留。此轮仍未在目标NPU运行，速度是否追平原生保持未验收。

#140 真机配对结果：同一脚本对20/23/27/30K、K4、64输出token分别跑原生/OSCAR，两边4/4完成且清理及NPU释放通过；原生14.7s、OSCAR182.5s，TTFT p50慢11.53倍，TPOT p50慢14.68倍，客户端性能门按冻结1.0阈值`rc=2`失败。E06从“未验收”进一步有了当前同轮**失败实证**，不能因服务和精度探针完成而启动性能通过结论。HCCL INFO、捕图期间STARTUP_WAIT及TBE关停EOF都不是这次真正失败点。原文及归因边界见档案#140和`docs/performance_findings_2026-09-23.md`；后续内核改动前仍需本轮设备相位/来源归因。

#140后的局部性能修订：CV在短query时只处理有效softmax行，并把四个32-token KV子块合成一次128-token有界工作单元，减少重复Cube调用与跨核握手；没有全历史物化、原生路径回退或精度阈值变更。`reports/kv128_local_validation.json`记录CANN ascend910b4编译及官方CPU-debug 27/27通过、源码指纹；**目标NPU精度、FULL_DECODE_ONLY图捕获/回放和20–30K/K4性能尚未运行**。快路径现先核实当前签名，必要时重建并跑真NPU CV/旋转数值门，避免用旧`.so`误报新内核速度；正式一键流程强制每轮新鲜数值门。E06继续保持失败/待复验，不能从静态约4倍tile轮次减少推导已经追平原生。

#141：用户新实测OSCAR K4墙钟约131.7s（前轮182.5s），有收益但仍比原生慢约9倍，E06未通过。本轮进一步改FP32 Cube basic64×64×128、解析mask、Brcb scale/zero、整块FP32 SoftmaxFlashV2及批量alpha；主模型eager prefill current改用原生causal FIA，与实际CV history/window合并，draft/graph decode仍CV。最终同一内核通过CANN ascend910b4编译和27/27官方CPU-debug；主机517 passed、127 skipped、6 subtests。源码哈希与证据在`reports/deep_attention_local_validation.json`和`reports/deep_attention_cv_cpu_debug.json`。一键脚本自动新增实际current/CV/merge的真NPU门，失败不拉模型。**本轮目标NPU精度、图、服务和追平原生的结果仍待实测**，不以SDK指令数量或本地对拍解锁性能。

#142：用户回传OSCAR捕图0/34时507035/vector trap。原生非capture的MTP dummy warmup标为ChunkedPrefill且slot全-1，新增current路由误启用真实slot guard；用外部`_dummy_run` ContextVar显式区分dummy，完整CV padding仍执行。49项相关主机回归通过（含原生预热编排与真实prefill恢复），AscendC及冻结配置未变。**修订后目标捕图/服务/性能仍待复验**；故障原文见`reports/target_graph_warmup_failure.txt`。

#143：用户回传真NPU数值门及current/CV/merge门通过，原生与OSCAR各4/4完成并释放；OSCAR墙钟从约131.7s降至43.3s，原生14.7s，E06仍未通过。保留实测有效计算路径。快路径增加同服务、仅退化时自动运行的独立K4 NPU事件诊断轮；正常速度比仍来自原始无事件轮。细分prefill/draft/整图回放及TP rank，捕图和dummy不插事件，缺失设备证据拒绝完整结论。新计时仅主机契约验证，**目标设备归因与追平仍待回传**。原文`reports/target_k4_43s_performance.txt`。

#144：目标诊断已将主要开销定位到带历史prefill CV（23.535s），空历史候选16层只106ms。用户自有127请求/32并发约31min对8min仅用作已提供的对照，禁止重跑。本轮M128×KV256、自然V连续写、位平面屏障合并及有效P行写回已完成；FP32累积仍在UB。CANN编译及33/33官方CPU-debug通过，含3个全NaN工作区案例。新旧同输入CV算子A/B加入重编前/后流程，数值/资源/速度退化阻断模型启动；仍保留原生K4门。**候选真NPU精度、图及达到原生速度尚待实测**。证据见`reports/history_cv_local_validation.json`，目标原文见`reports/target_history_cv_hotspot.txt`。

#145：cf97bb1真NPU CV门在D64/Q6/context511出现1024/2304 NaN，候选尚未进入模型性能比较。当前源码确认两个32行score块之间缺MTE3→MTE2所有权依赖；只替换这道事件方向，保留数学与冻结容差。重复NaN工作区回归覆盖36/66/102行。相关主机回归24 passed、28 NPU skipped；目标CV数值、图、性能必须由完整`git pull --ff-only && bash scripts/probe_concurrency.sh`重新验收，不能以CPU-debug通过解锁。C04/C05/E01仍未完成，E06仍失败/待复验。

#145本机复验：CANN ascend910b4编译通过，官方CPU-debug38/38；证据`reports/cv_score_handoff_validation.json`。该模拟也能通过修复前的同形Q6，故真机数值与完整K4速度结论仍由下一轮一键日志确认。

#148：用户确认fe0精度正确（自有LongBenchv2为53.54%、22:22）；后续34639ab为48.03%、20:15，已按用户要求回到fe0，不保留这些后续数学改动。新C4算子只复用四组完全同域历史的解包，fe0原生产kernel逐字节不变、默认仍fe0。CANN ascend910b4编译和官方CPU-debug51/51通过；相关主机95 passed、28 NPU skipped、4 subtests passed。证据`reports/history_reuse_cpu_validation.json`及`reports/target_longbench_regression.txt`。两个过重CPU模拟器配置超时记录保留，不写成NPU错误。新入口`install_observe_serve.sh --variant candidate`先过同输入逐位/冻结oracle/图/速度门再启动候选；被动观察用户负载，不自动重跑127题。C04/C05/E01的新候选NPU/图仍待测，E06追平原生仍未通过；用户已认可的fe0精度不因本候选未测而撤销。42个稳定checkpoint编号不变。设计、计时口径与一键命令见`docs/history_reuse_experiment.md`。


2026-09-30 striped 候选：B4 数值失败已完整回退（#154）；新 D256 无损 INT2 排列、短 q4/q1 M32/KV64 与 SIMD metadata guard 接入共享 candidate，直启及 observe 均启用，GDN 保持原生。官方 CPU 字节/oracle 与 CANN/CAModel 分列，8K 同源 q4 task 周期 3,195,883→1,525,119（2.096 倍模拟算子收益）。新增真实 writer/readers/图/速度门，冻结阈值不变。C04/C05/E01 新候选设备完成及图仍待认证，E06 整轮追平未通过；不以周期模拟宣称 8 分钟已达成。范围与复现实证见 `docs/striped_cache_candidate.md`。42 个 checkpoint 编号不变。

2026-09-30 #155回传：用户确认127请求/K32/均长20K整轮16→14分钟，原生8分钟；保留729baa5有效组合。新striped writer比较把未写BF16 NaN的相同位模式判为不同，本地改为严格按位比较（不同NaN payload、正负零仍失败），设备复验待定。两份完整采样与840/480秒粗模型见`reports/whole_run_findings_20260930.md`；统计时间边界不一致、prompt首输出延迟记账、MTP工作量不同，不能从两个总耗时唯一拟合算子占比。共享历史原型同核数仅约1.096倍，拒绝把原先核心数混杂的3.595倍纳入整轮预算。整条准入/current-only/FP32大分块仅本地实验，生产candidate开关未变；E06仍未通过，未推送未证实的8分钟方案。CPU、编译、CAModel均不代替C04/C05/E01真NPU/图验收。

2026-10-06断点续作：独立wide FP32 B512/B1024原型官方CPU 8/8、CANN编译通过，修复QR/输出缓冲的跨管道复用并显式拒绝不支持的grid；证据`reports/wide_fp32_validation_20261006.md`。仅受控SDK/数学可行性，不以逐row原型与批量生产Softmax做速度比较；新NPU/图/模型/性能均未验收。首次MTP零历史suffix的因果集合已按原生proposer核实，后续实验与主模型分流各自记录；两固定入口仍未启用这些本地优化，GDN保持原生。整轮收益预算已禁止重复使用605.2秒残差或删除仍需执行的store成本。

2026-10-06本轮收口：首次MTP/current-only代码与真实NPU短门已准备，统一登记为research开关，candidate默认off、native/baseline清除，直启仍无probe；最后93项相关主机回归通过，未假写NPU门通过。wide批量V2受控CPU12项与CANN通过后，同M126/D256/B512/grid1 CAModel真实A/B为KV256 188,961→wide228,229 ticks（慢20.78%），已停止该方向推广，未换shape追漂亮比值；见`reports/wide_fp32_simd_ab_result_20261006.md`。E06八分钟目标依旧未验收，无commit/push，42个checkpoint编号不变。

2026-10-07持续迭代（非新增真机条目）：当前SIMD decode的显式指令标记确认部分KV块存在明显mask开销；同一q4历史任务三个Softmax区间为7178/5537/85416周期。CAModel的SYS_CNT恒零已识别，不用于相位归因；完整标记及嵌套时间核算见`reports/decode_marker_v2_camodel_20261007/`。组合保持FP32/KV256历史顺序，包含历史流水重叠、临时INT16行布局、窗口批量读取、精确区间mask和precise源补零工作裁剪。20项CPU整算子用例逐位/冻结oracle通过；另有当前striped base/balanced/C4/C16四条路径的完整CPU A/B通过。完整单请求20K周期2464632→1488538，完整四请求20/23/27/30K、N128/S3/20核周期3327234→2065063（1.6112倍），均保留全部source/task且输出逐位一致。它们不是32请求、NPU或整轮模型速度结论。

实际部署CANN库与Torch扩展已通过完整编译链接，六个新设备入口已用符号表核实；来源签名和日志见`reports/decode_integrated_build_20261007/`。新增q4/q1图门、first-MTP current门和混合请求分流整forward门，检查真实设备完成、冻结精度、缓存字节、后续q1、完整case及产物签名，失败阻断服务。两条一键入口已共同提供有效特性/预算摘要，显式全组合配置的计划接线已验证；自动candidate推广仍待整体收益论证。原生GDN与参考树未修改，精度门未放宽，42个checkpoint编号不变；E06仍未通过。32请求完整模拟正在继续，状态与下一步见`reports/decode_progress_20261007.json`。

2026-10-07用户要求本轮收口推送：完整K32 q4的部署库CAModel对照已通过，16,290,667→9,589,788周期（1.69875×），partial/LSE/status逐位、冻结oracle通过。用户随后明确停止扩大测速，采用当前方案进入真机认证。两个candidate一键入口现共同默认启用decode bundle、current-only、first-MTP current、later-MTP compact、mixed decode partition和whole-prefill；未验收的weighted-owner试验不纳入。216项关键本地主机回归通过；C04/C05/E01新真NPU/图与E06整轮8分钟仍待认证，不因用户授权推送而改为通过。交付说明见`docs/decode_candidate_20261007.md`。

#157（2026-10-12 真机回传；2026-10-13复审修正）：已确认冻结 status_guard Trap 与 MTP attention 族归因；没有确切错误码回传。旧记录中依靠低 generation 判纯 prefill、prefix hit=0 排除 align/自身窗口、将错误5写作已收口根因的判断均撤回，原始记录保留于档案。E06/NPU/图/质量/整轮性能仍未验收。

2026-10-13 c5b2ad40 修复：撤掉每层 slot/table 全扫描及“解析失败即discard”；外部 proposer 作用域绑定当前原生 `discard_request_mask.gpu`，metadata builder 在模型调用前只给明确 discard 行写插件自有 padding 副本。活行非法slot与非负padding尾部原样保留给设备guard；首draft、主模型不变，不改GDN/冻结算子。固定地址副本随当前批次更新，scope异常退出恢复。07a分族同步保留，a0c内容回读撤回。主机100项关键调用/错误域检查通过，真NPU/图/服务反馈待认证；没有从删除重复工作声明性能倍率。见 `docs/kimi_commit_review_20261013.md`。

2026-10-22 physical-page 窗口扩展（档案 #27/#34/#36/#37–49/#127–129；非新增真机故障）：
`codex/oscar-bf16-sink1024-recent2048` 支持 1024/2048/MTP3，超出 native padding 时使用独立、32B页对齐的精确快照；原生分组/跨rank协调前计入实际分配，别名只计一次。源码及CPU回归432 passed、2 subtests passed，q1/q4/C4/C16指针接线及冻结数值合同通过。本地CANN9.3设备核编译链接通过；Torch2.14要求C++20，与目标工程C++17不同，完整扩展构建未通过，未改目标构建规则。设备分配/图捕获/图回放/模型质量/速度防退化均未验收；没有NPU连接或性能实验。42个稳定checkpoint编号与既有真机状态不变。见`docs/sink1024_recent2048.md`和`reports/snapshot_windows_20261022.json`。
