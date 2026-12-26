# 通用 Agent SLIFE2 的设计特色

SLIFE2 是一个终端里的通用 Agent：它和语言模型对话，通过 MCP 把工具交给模型，并经由本机的插件进程触达外部世界。它同时是一个 context engineering 的科研与实验平台：上下文工程是 `context.yaml` 里按 surface 组织的策略，每个 surface 独立定义并选择自己的策略；`slife2.lab.*` 提供 rebuild trace、离线 replay 和真实流水线上的 live eval lane。它的设计不追求堆叠框架，而是围绕一个判断收敛——**智能属于模型，系统只守边界**。下面十七项特色，是这个判断在不同层面的展开。

## 一、插件化架构：一套能力，多个 Agent

SLIFE2 把能力做成插件（plugin）。这是它自己的术语：插件是 SLIFE2 启动并共享的 MCP server，走 loopback 上的 Streamable HTTP；配置里的外部 MCP server 不算插件。

- **进程即边界。** 一个能力只要持有凭据、SDK 或他人的连接，就必须是插件进程。模型 API key 只存在于使用它的模型后端进程里；Agent 循环和终端不持有凭据，也不 import 任何 provider SDK。只操作文件的能力则可以是库，不必多一个进程。
- **配置即系统描述。** `slife2.yaml` 声明一个 home "存在什么"：哪些 provider、哪些工具家族、两个 a2a 网络及其 broker（`a2a_subagent:` / `a2a_peer_agent:`）。机器级单例事实——`servers:`、`file-tunnel:`、`wsl_port_offset:`——在 `~/.slife2/machine.yaml`（或 `SLIFE2_MACHINE_CONFIG`；开发环境为检出根的 `machine.yaml`），因为插件按设计由整台机器共享；一台机器可以有多个 broker 实例，所以 broker 不是机器配置。启动器据此推导需要启动的服务器清单；同一 wire protocol 的多个 provider 共用一个模型后端进程；没人使用的协议不会启动。配置按轮次读取，改一个条目，下一轮就生效。
- **机器级共享。** 服务器是机器级基础设施：第二个 SLIFE2 实例会附着到已运行的服务器上，而不是再起一套；最后一个客户端退出时才统一停止。能力只部署一次。
- **多 Agent，互不串味。** 每个 Agent 用 `--agent NAME` 声明身份，同一台机器可以同时运行多个独立实例；它们共享能力服务，但状态按 `(home, agent, subagent)` 的 conversation key 隔离——两个 home 下的同名 Agent、两个 Subagent、两个对话，都碰不到彼此的状态。

## 二、渐进式工具加载：目录很大，上下文有预算

模型看到的不是"系统里存在的所有工具"，而是它**已经加载的工具**。

- **目录与工具集分离。** `tool_search` 在完整目录里按关键词和语义检索，`tool_list` 分页浏览；目录可以很大——插件工具、外部 MCP/REST 工具、技能、CLI 条目、job 都在其中。技能和 CLI 条目同样可被检索，但它们不是可调用函数工具，没有加载状态。
- **默认不加载。** 只有 `tool_schema.tool_load` 的 `autoload` 里的少数核心工具随每个请求发送；其余工具在第一次被看到时处于未加载状态。一个模型从不调用的工具，不该占用每一次请求的 prompt。
- **调用即加载。** 模型调用一个未加载的名字时，系统在同一轮里先加载、再执行。目录行是"这个工具存在"的权威，参数由工具自己的 server 校验。模型从历史里记住的名字不会因为预算淘汰而失效，加载后的声明也一直摆在模型面前。
- **有上限的集合。** 已加载集合默认以 100 个函数工具为界，超出时淘汰最久未被调用的；`autoload` 中的名字永不被淘汰，也不能被模型卸载。
- **重启恢复。** 已加载集合持久化在目录里，重启后恢复的是"离开时的样子"，而不是一个全新的初始状态。

## 三、Job：代码写成的工具，也是确定性的 workflow

job 是 home 的 `jobs/<name>.py` 里的一个 Python 函数：它成为一个新工具 `job__<name>`；当这段代码按写定的顺序调用工具、模型和 Agent，它就是一个 workflow。SLIFE2 不为两者准备两套机制——**代码是唯一的形式，区别只在代码做了什么**。

- **函数就是工具定义。** 文件 stem 与模块级函数同名，job 以这个名字暴露为 `job__<name>`；docstring 是工具描述，类型注解生成参数 schema，没有额外的 manifest。
- **写入即生效。** `job_set` 在同一个调用里写入、加载并注册；无法加载的写入被拒绝，上一版随之恢复。目录里加载失败的 job 保留为一条 `error` 行，`job_read` 仍可读出代码。新工具在下一次 `tool_search` 就可被发现，不需要重启。
- **按工具协议被使用。** `job__<name>` 是目录里一个真正的函数工具：模型检索它、加载它、按 schema 调用它，hub 像路由外部 server 的工具一样把它路由给声明它的插件。它也可以被另一个 job 用 `call_tool` 调用——对调用者来说，job 就是一个工具，不是一段要特殊执行的代码。`job__` 前缀是固定的：job 可以叫 `turn_read`，但永远以 `job__turn_read` 出现，不会顶替同名的系统工具。
- **能力不被枚举。** job 通过 `slife2.job` 的三个句柄触达系统，模块里没有一个能力清单：`call_tool(name, args)` 走 hub 的完整目录——插件工具、外部 MCP/REST 工具、其他 job；`call(server, tool, args)` 按 `servers:` 的键直达任何 server 的完整表面，包括一次完整的 Agent 轮次（`agent.send_message`，拥有自己的上下文与工具集）和一次原始模型调用（provider 的 `stream_chat`）；`servers()` 报出此刻存在的 server。新插件或新工具在存在的那一刻就对 job 可用。
- **控制流确定，叶子不确定。** 循环、分支、重试和并发由 Python 写死，模型调用与工具结果只是叶子；校验、断言、重试与清晰的错误，让"每次都按同样的方式执行"成为代码的承诺，而不是提示词里的希望。句柄携带调用方的 `(agent, subagent)` 身份，job 读到的对话正是它为之工作的那个；句柄只在 job 运行期间有效。
- **在既有边界内运行。** 代码在 jobs 插件中以调用方的身份运行，不持有凭据：每个需要凭据的调用都由持有凭据的插件代做。它不是沙箱，顶层工具调用就是审批点——一次 `_approve` 批准"运行这段代码"，内部的调用不再逐条询问。每次都该以同样方式做的事固化为 job，价值在每一步判断的任务留给技能。

## 四、异步工具调用：调用先返回，结果后送达

每个函数工具都接受 `_async`：调用立即返回一个任务 id，工具在后台运行；完成时，结果作为一条带 `[AgentToolResult:{…}]` 标记的消息回到发起它的 Agent 的对话，可能已经是之后的一轮，而不是让模型在这一轮里等待。

- **后台就是离开这一轮。** 调用不再占用本轮的等待，也不受本轮取消的影响；harness 不设时限，唯一的时限是调用自带的 `_timeout`。任务只存在于进程内存里，进程退出即消失。
- **结果自己回来。** 完成、失败或取消都会以一条消息送回对话；送不到窗口时，结果留给 `check_async`。`check_async` 报告任务的状态，`cancel_async` 放弃一个运行中的调用；模型不必轮询。
- **任务 id 不是能力。** 每个任务记录它被调度所在的对话；`check_async` 和 `cancel_async` 只在该对话里回答，另一个对话拿同一个 id 来问，得到的拒绝与未知 id 没有区别。
- **结果仍守上下文预算。** 后台结果回到对话时同样经过 `messages.tool_result` 策略的窗口截断（头部，或头尾）与 dump，不因为来自后台就多占上下文。

## 五、Agent Task：异步分身，只做一轮

agent task 是发起它的对话（Agent 自己的，或某个 Subagent 的）的一个独立轮次：模型用名字和一段描述启动它，立即拿到任务 id，答案稍后作为一条带 `[AgentTaskResult:{…}]` 标记的消息送达。它不是 Subagent——没有自己的地址，不记录自己的轮次，也不接受第二条消息。

- **上下文是克隆。** 任务读取发起对话的上下文，并自行决定这一轮跑在什么之上；它不写回对话存储的上下文，任务结束后对话仍按原来的样子继续。
- **描述必须自足。** 任务拿不到"启动它的那一轮"——轮次在结束时才写入——因此它看不到刚刚发生的那次交流，描述必须自己复述相关背景。
- **身份随发起方。** 任务以 `(agent, subagent)` 的身份运行：Agent 的任务使用 Agent 的 system prompt、模型和工具；Subagent 的任务使用 Subagent 的 prompt、角色和模型。Subagent 没有窗口，它的任务答案投递到其 Agent 的对话。
- **名字是句柄。** `agent_task_start` 立即返回；同一个名字同时只能有一个运行中的任务。名字是它的句柄：`agent_task_status` 和 `agent_task_cancel` 按名字找到它，`agent_task_list` 列出这个 Agent 的任务。
- **完成意味着送达。** 任务的答案就是产物，不保留副本；答案没有窗口接收时，任务以 `failed` 结束。`agent_task_status` 只报告状态，从不返回结果。
- **只做一轮。** 任务没有第二轮接收 `_async` 的结果，循环对后台调用直接给出纠正；prompt 声明不要再启动一个任务，而 `agent_task_start` 仍留在工具列表里——嵌套由 prompt 阻止，不是靠从目录里拿走工具。

## 六、A2A over MQTT：对等网络与本地子网络

SLIFE2 用已发布的 A2A-over-MQTT profile 0.1（基于 A2A v1.0.0）承载 Agent 间通信。

- **对等网络。** 每个 Agent 在 MQTT 上有一个身份，通过本机或远程 broker 发现彼此、收发任务。模型看到的是语义化的 `peer_agent_*` 工具；协议名 `a2a` 不出现在模型读到的任何地方。
- **本地子网络。** Subagent 使用同一套实现，但位于独立的本地网络。它不是对等网络的成员，没有微信登录，也没有对外身份，只能通过创建它的 Agent 到达；它共享创建者的工具集和调度账本，但拥有自己的系统提示词、角色、对话与数据目录。
- **任务是完整的。** 任务有提交、完成、失败、拒绝，也能以 `input-required` / `auth-required` 暂停，再由发起方继续；撤回优先于迟到的结果；发送失败不会被偷偷重试；一个无人应答的发送以 `UNREACHABLE` 结束。
- **文件按 A2A 语义传输。** 消息和完成产物可以用 `Part.raw`（base64）或 `Part.url` 携带文件；接收方把文件存进自己的 `a2a-files/`，送达文本给出可打开的路径。审批文件时，被审批调用点名的文件随审批请求一起到达审批岗位。
- **群组是名册。** 组有拥有者，群消息定向、即发即忘——"发出"只代表已经发出，不代表有人回答。需要回答时用直接发送任务。
- **一个 Agent 一个身份。** 同名实例在加入网络前就被拒绝，避免两个进程轮流抢会话、把同一个任务执行两遍。

## 七、A2UI：终端里的声明式交互

模型可以用 `ui_catalog` 和 `ui_surface` 在终端里画出一张交互界面：确认、短表单或选择。界面由声明式 A2UI JSON 描述，由十种终端原生控件渲染——Text、Row、Column、Card、Divider、Button、TextField、CheckBox、ChoicePicker、Slider。

- **提交就是工具结果。** 阻塞式界面会挂起这次工具调用，直到用户提交；提交的 action 直接成为工具结果，`Esc` 则返回取消。模型拿到的是用户的选择，而不是一段需要再解析的文本。
- **只在有窗口的地方。** 只有带窗口的轮次（`watched`）能画界面；微信、对等网络、定时任务或 Subagent 的轮次没有窗口，调用会被拒绝，而不是挂起等一个不存在的人。
- **短暂存在。** 界面不写入轮次记录，也不会重放；轮次保留的是工具调用和用户提交的结果。
- **目录是配置。** 终端 catalog 是一份与渲染器共享的 JSON 文档；指名一个终端画不出的组件，会在加载时被拒绝。

## 八、可编辑的上下文：没有会话，只有长驻的 Agent

传统 Agent 框架用"会话"承载上下文：会话开始，上下文累积，会话结束，一切消失。SLIFE2 没有会话这个概念——Agent 是一个长期存在的身份，而不是一段对话的容器；上下文可以像文件一样被重新编排。

- **轮次日志是永久的。** 每一轮都完整记录在案，不会因为装不进上下文而被删除。
- **上下文是每轮的选择。** 每轮开始时，系统做一次上下文决策：`keep`（保留哪些历史轮次）与 `recall`（从日志里召回什么），两者的并集加上正在运行的这一轮，就是本轮要跑的上下文。模型也可以自己调用 `_context_rebuild` 重新选择。这次决策本身是一次模型调用——这是可编辑上下文的价格。
- **压缩只是视图。** 一轮内容过于庞大时，`_context_compact` 把不再需要的消息从"本轮后续请求"里隐藏；日志和下一轮仍从完整对话开始。重建是持久的编辑，压缩是临时的视图。
- **重启不丢。** 关闭窗口、重启服务或空闲清理都不会开启"新会话"；对话、已加载工具集、计划都按离开时的样子恢复。

## 九、工具输出自动 dump：留全部，给头尾

一个工具的输出再大，也不会把上下文撑破。超过 `messages.tool_result` 策略 `bytes`（默认 32 KiB）的结果整个存进 cabinet，成为一条 dump；对话里只保留一个窗口和一枚 `[DUMP:{…}]` 标记：`keep_head_tail_dump` 把地址之外的字节对半分给头尾、省略中部，`keep_head_dump` 只保留头部。标记给出工具调用 id、文件字节数和相对数据目录的路径，模型用 `dump_read` 或 `dump_grep` 读回其余部分。

- **固定窗口，不替模型挑重点。** 让模型挑选哪些行重要，意味着每个超长结果多付一次携带它的模型调用，而且那次调用的输入本身可能就是整个输出——本该保护上下文的一步反而会撑破它。固定窗口截断成本固定，被截掉的部分模型可以自己读回来；窗口本身也告诉模型这是什么输出（文本、JSON、日志，还是根本不是文本）。
- **边界是字节，不是 token。** 这是对单个结果的容量上限，不是对整段对话的记账——token 守卫在上下文决策的 `ceiling`。字节一个表达式就能量出，跨书写系统也比字符量得准。
- **地址沿用已有的东西。** 标记里的 call id 就是工具调用 id，对话里的工具消息和 cabinet 里的 dump 行本来就都带着它，无需另造名字，也不会失步；路径相对数据目录，home 搬家后标记仍然有效。
- **回读本身有界。** `dump_read` 按行号或字符偏移分页，`dump_grep` 在单行内字面、忽略大小写匹配，每个命中同时给出行号与字符偏移两种地址；两个工具的输出同样受预算约束，所以读回不会把上下文再次撑破。

## 十、本地文件的公网地址：一条链接，钉住一个文件

视觉模型看不到 `D:\pictures\cat.png`，只接受链接的聊天 API 也读不了本机磁盘。`slife2-file-tunnel` 插件把本地文件变成公网 HTTPS URL：`expose_local_file(path)` 返回 `https://<tunnel>/share/<token>`；文件原地服务，不复制、不移动，`unexpose_local_file` 随时收回。文件变化或进程退出会让链接失效，而一条分享可以活过创建它的那一轮对话。

- **公网上只有 `/share/{token}`。** 隧道指向一个独立的 loopback 监听器，该端口只回答这一条路由；MCP endpoint 不在公网上——知道域名的人不能借机调用任何工具。
- **token 钉死一个文件。** 每次服务都重新核对设备、inode、大小与 mtime；文件被替换，或路径后来变成指向别处的符号链接，旧链接一律拒绝，而不是悄悄把新内容送给所有拿着旧链接的人。
- **像凭证的文件按名拒绝。** 名字像私钥、`.env`、保存的密码的文件按名拒绝；被判定的是 resolve 之后真正会被服务的那个文件，改过名的符号链接绕不过去。
- **三种隧道，择一。** ngrok、localhost.run、cloudflared 任选其一，未启用的保持配置但不占进程；URL 在发给模型之前先探活——发布一个从外面打不开的链接，不如直接说没起来。

## 十一、微信接入：Agent 在终端之外

`slife2-wechat` 让一个 Agent 拥有自己的微信身份：通过 iLink 托管桥接扫码登录，一个 Agent 一个账号，token 保存在该 Agent 的 `wechat.yaml`，下次启动直接读取。Agent 因此不只在终端里存在：它可以在微信里被找到、被交代事情、给出答复。

- **消息是一轮。** 来自微信的消息成为该 Agent 对话中的一轮，带 `[Wechat:{…}]` 标记记录来源；回复是模型自己的动作——调用 `wechat_send_message`，系统不会自动把答案发回去。
- **在线是状态，不是轮次。** 轮次运行期间，对方看到"正在输入"；连接的上下线是状态行。
- **登录会过期。** 登录约一天有效；`wechat_check_status` 报告剩余时间和回复对象，重新扫码即可接回。

## 十二、极简计划模式：只有一份计划

SLIFE2 的"计划模式"几乎没有模式：没有开关、没有状态机，只有一份模型随时可以写的计划。

- **四种状态，模型自己声明。** 计划是一行一条的清单，状态只有 `pending`、`active`、`done`、`blocked`；`plan_write` 一次写整份，空列表即清空。状态是模型自己的声明，不是 harness 的推断。
- **一份文件，每轮回放。** 计划存在对话目录的 `plan.yaml` 里，每轮通过 `[TURN-PROMPT:{…}]` 回放；上下文重建不会把它丢掉，也不破坏 prompt cache 的前缀。
- **harness 不替模型管理任务。** 它只负责存储、校验、回放和显示；不推导状态、不把工具调用映射到条目、不把任何一条标记为过期。计划的价值是让模型和多轮工作保持一条主线。

## 十三、极简 harness：把判断交给模型

这是 SLIFE2 最根本的一条：**harness 只执行对每一种选择都成立的约束——身份、隔离、预算、投递——从不替模型做工具选择。**

- **harness 只加带标记的地址。** 它加到对话里的东西是 `[TURN-PROMPT:{…}]`、`[TURN:{…}]`、消息来源标记、harness 工具调用对——不是指令，也不是隐藏策略。
- **约束优先写进 schema。** 参数、类型、必填项由 JSON schema 在调用时校验；能放进 schema 的约束，不写成提示词里的一句话。
- **审批是模型的判断，不是策略表。** 需要时在调用里带上 `_approve`：classic 下终端弹出一行审批，无人值守的通道没有可问的人就直接执行；组织模式把审批变成岗位之间的私有任务（见第十四节），由岗位章程决定机器裁决还是人工签名，没有按工具写死的允许/拒绝表。
- **没有兜底，失败就是失败。** 一个 fallback 要么自愈并且说出来，要么让需要它的操作硬失败；把失败读成成功是 bug。
- **前提是强模型。** 上下文决策、审批判断、计划维护都由模型完成，harness 不替它兜底。这套设计要求 DeepSeek 或同等及以上能力的模型；模型越强，它越简洁，模型越弱，它越没有藏身之处。

## 十四、组织模式：岗位、值守和两级审批

组织模式把 Agent 之间的 peer 关系提升为组织：**岗位是固定的角色，担任岗位的 Agent 可以变动**。岗位章程是 `description`、`principal` 和 `approvals`（`machine` / `human`），属于岗位而不属于名字。它是 opt-in 的：**没有 `--post` 就是 classic**，没有章程、没有审批规则，行为与本文件其他部分完全相同。

- **岗位和名字脱钩。** Agent 名是它的记忆和 mesh 身份，岗位只是这次运行担任的角色：`--post coder.dev` 表示以 `dev` 组织的 `coder` 岗位上岗。运行中可以用 `peer_agent_take_post` 上岗、用 `peer_agent_leave_post` 下班；下一轮的提示词、卡片、花名册和 `_approve` schema 跟着走，而对话、记忆和地址始终属于 Agent 名。换人担任同一岗位不会割裂记忆。
- **一个岗位同时只有一个担任者。** 别处 online 的卡片占着它时，启动时的 `--post` 和运行中的上岗都会被拒绝。上岗/下班会重新发布 retained 卡片，同 profile 中持有岗位的 Agent 由 harness 以 `⚑` 的 PeerAgent channel 消息唤醒，运行一轮；提示词里的值守句子随之重渲染，classic peer 和共用 mesh 的其他 profile 不被打扰。
- **同一岗位，两种值守。** `--agent finance` 是人坐在窗口前，`--headless` 是同一条窗口、同一个身份、同一套轮次，只是没有人；值守是持有这个名字的实例的事实，不是岗位的。
- **审批找岗位，不找人。** `_approve` 可以指定岗位和类别；发起方把岗位解析成当前担任它的 Agent，审批请求是一条私有的 A2A 任务，该 Agent 按岗位章程裁决——`machine` 可机签，`human` 必须由有人值守的实例在终端签名，headless 模式签不了，模型也不能替人签；级别由章程决定，发起方不能自选。
- **换班和缺席是持久的。** 审批请求在 `submitted` 前写进岗位的 inbox，重启后重新提供；岗位的 MQTT 会话是持久的，岗位不在时 broker 替它排队。无论岗位来自启动时的 `--post` 还是运行中的 `peer_agent_take_post`，这两条都成立：跨越 classic/岗位边界会重建 mesh，因为会话和 inbox 是构造事实。
- **组织图可读。** `peer_agent_list` 的每一行带 `description`、`staffing` 和岗位名；`organization_list` 直接给出 `holders`、`waiting_for` 和 `staffed`（所有岗位都有 online 担任者）——这是 mosquitto 域内的共享信息，也是 leader 分配工作前的门。
- **组织图可改。** `organization_list/get/set/remove/create` 读取和修改域里的岗位，`organization_create` 是首次发布或接管。一个 home 可以同时有多个组织（每个 profile 一个），一次运行用 `--post post.profile` 选一个；域文档由一台 home 发布，其他 home 读同一份。

## 十五、定时任务：触发不是一轮模型调用

定时任务是模型写下的名字、描述和 cron 表达式，存在该 Agent 的 `schedule.db` 里；`slife2-schedule` 在 slife2 运行期间按到期时刻触发它。一次触发就是一次运行，账本记下每次运行走到了哪里。

- **触发不花模型调用。** 到期的工作直接成为一个名为 `<task>@<due time>` 的 agent task，由调度器发起；不会为一个按钮开一轮 turn，也不消耗一次模型调用来决定要不要做。同一任务两次重叠的运行自然是两个任务。
- **账本是特性。** 每次运行从 `pending` 走到 `ran`、`failed`、`missed` 或 `skipped`；行在询问窗口之前写入，因此同一次触发不会在下一次轮询里重来。`ran` 表示任务完成且回答到达了对话；不会发生的运行由 `schedule_run_skip` 带原因关闭。
- **没有窗口就是 `missed`。** 到期时调度器先问有没有窗口正在显示该 Agent：没有窗口，回答将无处送达，这次运行记为 `missed`；终端问不到或派发失败记为 `failed`。停止的进程留下的未结束运行在下次启动时被扫描收口。
- **cron 只有一处。** 解析和时区规则集中在 `expressions.py`：五字段、分钟粒度，日期和星期的限制取并集，`0 9 31 2 *` 这种永不触发的表达式在写入前被拒绝；任务可带 IANA 时区，省略时使用机器当前的时钟。下一个到期时间与轮询使用同一套规则，所以列表不会承诺一次不会发生的运行。
- **停机不补跑，但账本记得。** 任务只在 slife2 运行期间触发；停机期间错过的触发只记录最新一次，`schedule_runs` 按状态列出它们，补跑是一个明确的 `schedule_run_now(name, due_at)` 动作。

## 十六、文件柜：文件就是文档

文件柜是每个 Agent（以及每个 Subagent）自己的存储，保存笔记、日记、已保存文件、报告、dump 和图片。六种行共用一张表，模型读到的文档都是磁盘上的文件。

- **文件就是文档。** 笔记、日记的某一天和报告的正文写在各自文件里，先写入旁侧临时文件、落盘并替换到位，再提交行；行只存元数据和地址，不存第二份正文。每个回答都带着相对数据目录的 `path`，所以模型能直接把同一份文件交给 `rg`、`pandoc` 或 shell。
- **语义只给模型写的东西。** 语义检索按全文覆盖笔记、日记的某一天和报告；已保存的文件只按词找到，dump 和图片则通过轮次中的 marker 寻址。
- **dump 和图片由 harness 写。** 过大的工具输出按工具调用 id 存为 dump，图片按内容摘要存进 `pictures/` 并留下 `[Image:…]` 引用；模型读回分别用 `dump_read`/`dump_grep` 和 `attach_image`，没有面向模型的写入工具。
- **回读有界。** `file_read` 和 `dump_read` 按行号或字符偏移分页，返回下一个窗口的位置；`file_grep` 和 `dump_grep` 在单行内做字面匹配，同时给出行号和字符偏移。PDF、图片或压缩包按有界转义渲染，所有回答都不超过 `messages.tool_result` 策略的 `bytes`。
- **保存是复制，不是移动。** `file_save` 复制本地文件或抓取 `http(s)` URL；本地文件保持原位，抓取拒绝 URL 里的凭据、`localhost` 和不可全局路由的地址，并检查每一次重定向。一次调用里的多个来源各自独立，成功的落盘、失败的列出原因。

## 十七、Context Engineering 科研与实验：同一套流水线

SLIFE2 的科研能力不是外挂的模拟器，而是通用 Agent 的上下文流水线对外开放的实验界面：策略可定义、过程可观测、结果可离线重放、在真实流水线上可度量。

- **策略即定义，粒度到 surface。** 没有总的 context policy：`context.yaml` 是一棵 surface 树，每个 surface（今天 `tool_schema.tool_load`、`messages.tool_result`、`messages.live_context`）各自定义并选择自己的策略，每个定义是一个 `kind` 加该 surface 的参数。`messages.live_context` 的策略是双粒度契约——turn 粒度的重建与消息粒度的压缩，联合使用（参数 `ceiling`、`recall_page_limit`、`min_similarity`、`keyword_weight`、`rerank_min_score`、`compact_at`）；`tool_schema.tool_load` 当前只有 autoload + unload 一个默认策略；`messages.tool_result` 是保留窗口并 dump 到文件的策略：`keep_head_dump` 保留头部，`keep_head_tail_dump` 把剩余字节对半分给头尾、省略中部（随附配置选中后者）。同一 kind 可以用不同名字定义多份做对比——一个实验是“定义 + 一行选择”，不是改代码；`slife2.lab.eval` 还能直接把这组定义作为 live 矩阵的条件，每个条件运行该 `live_context` 定义的完整契约（重建算术及其 `compact_at` 压缩阈值）。
- **观测即数据。** `trace.enabled: true` 时，context 插件每次 rebuild 在 `turns.db` 之外写一条 JSONL 事件：事件 id、slife2 版本、policy 名与 kind、决策、embedding/rerank 模型信息、带相似度与 rerank 分数的候选、每轮成本、预算算术、选择结果与渲染估算。
- **离线 replay。** `slife2.lab.replay` 从记录的决策与候选漏斗重算 ceiling、`min_similarity`、`rerank_min_score`、成本、fit 与 render，报告溢出、token、利用率、headroom、超预算和匹配情况，附带 bootstrap 置信区间和策略间配对检验。无法离线重跑的检索参数（`keyword_weight`、`recall_page_limit`）显式继承并标记；记录时 `no_headroom` 的事件在被放大 ceiling 重放时报告 `pool_missing`，不伪装成空 recall。
- **带 ground truth 的召回评估。** `slife2.lab.labels` 读取 JSONL 相关性标注；replay 据此计算漏斗各阶段的 Recall@k、MRR、nDCG@k 以及每个 policy 的 context recall/precision/hit rate，并列出未匹配的标注键。
- **live eval lane。** `slife2.lab.eval` 读取 YAML case 文件（可选 `history`、初始 `context`、任务 `turns`、确定性 `expect` 判据与 `relevant` 轮次），让每个 case 在真实 agent/context/toolhub 流水线上按每个具名 policy 运行；`RecordingBackend` 录制模型调用，自动保存 rebuild trace 和供 replay 使用的 labels，报告每次运行的 success、context recall、token 成本、迭代数、上下文大小、rebuild 次数与耗时，以及 policy 间配对比较。示例见 `context-eval/eval-cases.yaml`。
- **统计与复现。** 连续指标用 percentile bootstrap 区间和 sign-flip 排列检验，二值指标用精确 McNemar 检验；seed、slife2 版本、策略定义、cases/trace digest 与重采样参数写入报告，CSV 导出汇总表和逐事件/逐运行表。

---

**一句话概括**：SLIFE2 把智能留给模型，把边界留给系统——插件划定进程与凭据的边界，job 让模型把确定的步骤固化为工具，异步工具与 Agent Task 把等待移出当前这一轮，工具加载与 dump 划定上下文的边界，定时任务用账本把触发与执行分开，文件柜把一份份文件当作文档和地址，A2A 划定 Agent 之间的边界，组织模式把这条 peer 关系变成岗位、值守和可签名的授权边界，harness 只守住那些对每一种选择都成立的少数不变量，context engineering 则以具名策略、可重放 trace 与 live eval lane 成为同一流水线上可测量、可复现的实验能力。
