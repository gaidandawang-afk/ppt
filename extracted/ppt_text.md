## Slide 1: PAPER INSIGHTS · 论文洞察

- PAPER INSIGHTS · 论文洞察
- 大规模AI系统
- 可靠性研究前沿洞察
- Reliability Research Frontiers in Large-Scale AI Systems
- 从训练框架到生产部署的九篇顶会论文深度解析
- 2026年5月 · 九篇论文深度解析
- 覆盖 EuroSys 2026 / MLSys / arXiv 前沿研究
- KEY PAPERS · 核心论文
- 01 MegaScale-Data / MoE / Omni
- 02 HetAuto / HARP
- 03 Laminar
- 04 Arena / FlashOverlap
- 05 Picker (GPU Idempotency)
- 06 Aegis / ByteRobust
- 07 TAO (FP Verification)
- 08 DASH-Q (Ultra Low-bit PTQ)
- 09 可靠性研究全景总结

Notes:
- 1

## Slide 2: MegaScale系列：从数据加载到MoE训练再到多模态LLM的全栈规模化生产系统

- MegaScale系列：从数据加载到MoE训练再到多模态LLM的全栈规模化生产系统
- PAPER 1 · MEGASCALE-DATA (ARXIV 2504.09844)
- 研究背景：大规模基础模型训练需要从数百个异构数据源高效加载和预处理数据，现有DataLoader在源规模扩大时面临内存冗余（每个worker维护独立文件句柄）、并行冗余（CP/PP组间数据重复处理）和编排僵化（静态策略无法适应动态混合比例）三大瓶颈。
- 关键技术：提出三层架构——Source Loader作为独立actor持续摄取特定源数据，解耦文件访问状态与worker进程；Data Constructor聚合Source Loader输出执行batch级和并行级转换，支持CP组内数据共享和PP阶段选择性元数据排除；Planner通过轻量级元数据聚合生成加载计划，并基于Auto-Scaling触发资源重分配。所有组件部署于CPU内存，支持策略驱动的数据流控制。
- 研究结果：在4096 GPU上评估，相比PyTorch DataLoader、tf.data、Ray Data等基线，迭代时间降低显著；在VLM训练（Llama3 + ViT backbone）中，数据获取延迟和每节点loader内存使用均大幅优化。
- PAPER 2 · MEGASCALE-MOE (ARXIV 2505.11432)
- 研究背景：MoE架构将LLM扩展到万亿参数级别，但现有训练系统随着模型规模和硬件演化，训练效率持续下降。核心瓶颈在于all-to-all token dispatch引入的大量通信开销，以及激活值重计算与通信重叠的复杂性。
- 关键技术：(1) 算子级通信计算重叠：将MoE层前向/反向传播划分为独立计算和通信算子，通过全局调度重排序在前后传播中隐藏通信；(2) 细粒度tile级重叠：将通信拆分为tile并与GPU计算模式对齐，融合tile通信到计算kernel中，对token dispatch融合高效local scatter操作；(3) 通信压缩：BF16训练中梯度同步从FP32降至BF16（开销减半），FP8训练中将BF16 reduce-scatter替换为FP8通信，采用定制量化策略和FP32累加保证收敛稳定性；(4) 选择性激活重计算：仅保留部分激活值，通过 holistic scheduling 隐藏重计算开销，存储量减半而性能持平。
- 研究结果：在1440块NVIDIA Hopper GPU上训练352B MoE模型，达到1.41M tokens/s吞吐量，MFU较Megatron-LM提升1.88倍，节省数百万GPU小时。
- PAPER 3 · MEGASCALE-OMNI (ARXIV 2605.08962)
- 研究背景：MLLM训练依赖动态模态混合比例和样本长度分布，现有系统因encoder与LLM backbone资源分配静态耦合而效率低下。
- 关键技术：Encoder-LLM Multiplexing——(1) 解耦并行：encoder采用Long-Short SP，LLM采用5D并行；(2) 统一表示：将encoder抽象为LLM pipeline的anchor；(3) 负载均衡：grouped reordering+adaptive resharding平衡两侧负载。
- 研究结果：512 GPU吞吐量提升1.27-7.57倍，生产环境8M tokens/s稳定训练，经历59次自动恢复。
- RELIABILITY INSIGHT · 可靠性洞察
- MegaScale系列揭示大规模训练可靠性三维度：
- 1. 数据层：Source Loader隔离设计防单点故障扩散
- 2. 通信层：FP8+FP32双精度策略平衡压缩与收敛稳定
- 3. 动态容错：59次自动恢复证明workload-resilient是超大规模训练必备能力
- 来源：MegaScale-Data；MegaScale-MoE；MegaScale-Omni · ByteDance Seed
- 01

Notes:
- 2

## Slide 3: HetAuto与HARP：异构GPU集群自动并行训练突破跨集群通信瓶颈

- HetAuto与HARP：异构GPU集群自动并行训练突破跨集群通信瓶颈
- PAPER 1 · HETAUTO (EUROSYS 2026)
- 研究背景：随着LLM规模增长，单集群资源不足，跨集群分布式训练成为必需。跨集群训练面临三大挑战：硬件异构性使负载均衡和并行策略复杂化并引入硬件兼容性问题；跨集群通信瓶颈严重影响训练吞吐量；现有框架主要为同构集群设计，在异构加速器上部署时资源利用率低下。
- 关键技术：(1) 原理引导的MCTS算法+随机森林增强成本模型：高效搜索并行化策略并快速评估其在异构配置下的性能，通过剪枝和并行化技术将搜索时间从数天降至数分钟；(2) 跨集群通信优化：Virtual-1F1B调度实现跨集群通信与计算重叠，优化的resharding策略减少stage间通信量，通过将intra-op并行限制在同构子集群内避免跨集群集体通信瓶颈；(3) 统一API：支持多样化加速器（NVIDIA/AMD/自研芯片）的无缝集成，抽象硬件差异提供统一编程接口。MCTS中的cost model通过随机森林预测异构配置下的执行时间，指导搜索方向。
- 研究结果：在4个不同集群、最多736个异构设备上评估，相比代表性基线吞吐量提升1.57倍，在搜索开销与解决方案质量间取得高效平衡。
- PAPER 2 · HARP (EUROSYS 2026)
- 研究背景：GPU架构快速演进导致训练基础设施异构性持续增加。现有框架在异构加速器上常出现严重资源欠利用，尤其在跨集群慢速互联环境下，通信开销成为主要瓶颈。
- 关键技术：(1) 细粒度inter-op并行策略规划器：将intra-op并行限制在同构子集群内避免跨集群集体通信，将inter-op规划提升到细粒度层级别，通过启发式识别重复模块消除冗余profiling，利用动态规划（DP）算法生成异构inter-op并行策略，配合稀疏索引、双向剪枝、批量并行搜索等系统级优化；(2) 异构感知1F1B调度器（H-1F1B）：将通信延迟隐藏建模为优化问题，通过DAG抽象建模流水线执行延迟，自适应调整各stage微批次的执行时机和顺序，在跨集群慢速互联下最大化计算-通信重叠，仅增加最小内存开销；(3) 零冗余profiling：利用结构层生成相同候选stage-mesh对，大幅剪枝profiling空间。
- 研究结果：在最多64块V100+A100 GPU的异构集群上，相比SOTA框架性能提升1.3-1.6倍；在跨集群互联仅5Gbps的极端配置下，吞吐量接近200Gbps RDMA同构集群上的Megatron。
- RELIABILITY INSIGHT · 可靠性洞察
- 异构集群训练的可靠性挑战与对策：
- 1. HetAuto的统一API屏蔽硬件差异，防止异构兼容性问题导致的训练失败，是可靠性工程中的抽象层设计范式
- 2. HARP的H-1F1B调度器证明：在不可靠慢速网络下，通过数学优化最大化通信隐藏，可将网络瓶颈对训练的影响降至最低
- 3. 两篇论文共同表明：将intra-op并行限制在同构子集群内是避免跨集群通信不可靠性的核心设计原则
- 来源：HetAuto (EuroSys 2026)；HARP (EuroSys 2026)
- 02

Notes:
- 3

## Slide 4: Laminar：轨迹级异步机制打破RL后训练全局同步瓶颈，实现5.48倍吞吐量提升

- Laminar：轨迹级异步机制打破RL后训练全局同步瓶颈，实现5.48倍吞吐量提升
- RESEARCH BACKGROUND & KEY TECH · 研究背景与关键技术
- 论文：Laminar: A Scalable Asynchronous RL Post-Training Framework (arXiv 2510.12633)
- 研究背景：LLM的RL后训练已扩展到大规模集群并长时间运行以提升推理性能。然而现有RL框架的可扩展性受限于轨迹生成中极端长尾偏斜导致的严重GPU利用率不足。当前异步RL系统依赖actor与所有rollout间的全局权重同步，形成刚性模型更新调度，无法适应RL训练中高度偏斜且不断演化的轨迹生成延迟分布。
- 关键技术 1 — Relay Worker分布式参数服务：用一层relay worker替代全局更新，充当分布式参数服务。Master relay接收actor更新权重后通过RDMA pipeline chain广播到其他relay，actor无需等待完整分发即可恢复训练。Rollout从本地colocated relay通过PCIe拉取权重，避免GPU内存争用。Actor停滞时间降至0.64-1.40秒，rollout等待时间减少47%。
- 关键技术 2 — 动态Repack机制：监测KVCache利用率识别rollout空闲，将长尾轨迹从欠利用rollout合并到少量专用副本。基于观察：LLM解码为内存受限，小batch解码延迟与大batch相近。将bin-packing问题建模，在保持decode batch size在roofline限制内的前提下最大化释放rollout数量。KVCache利用率提升14.8%，生成吞吐量提升26%。
- 关键技术 3 — 完全解耦架构：四个核心模块（Rollout/Data/Relay/Trainer）独立运行，消除全局同步点。轨迹固有陈旧度（inherent staleness）通常低于3，无需手动配置陈旧度边界。故障隔离设计确保长时间运行作业的鲁棒性。
- RESULTS · 研究结果
- 端到端吞吐量：Laminar在所有模型和集群规模上持续超越基线。在数学任务上，相比verl平均加速2.56倍（最高5.49倍），相比one-step staleness pipeline平均1.98倍（最高4.09倍），相比stream generation平均1.93倍（最高4.06倍），相比AReaL平均1.39倍（最高1.81倍）。工具调用任务上平均加速2.62倍。
- 可扩展性：数学任务强扩展效率53.7%（32B模型达68.2%），工具调用任务46.5%。最佳基线仅达33.6%和12.9%。最大集群规模上平均加速3.34倍。
- 关键机制验证：Relay机制广播时间在128节点72B模型下低于1.6秒；Repack使平均rollout批次大小从3.2提升至8.1；完全解耦设计使最大固有陈旧度仅为4。
- RELIABILITY INSIGHT · 可靠性洞察
- Laminar为长时间运行的RL训练系统可靠性提供了关键设计范式：
- 1. 完全解耦架构将故障隔离在模块边界内，单个rollout或relay故障不会级联影响整个训练流程，这是大规模分布式系统可靠性的核心原则
- 2. 异步权重同步消除了全局同步屏障这一单点故障源，系统对慢速或故障节点的敏感度大幅降低
- 3. 动态Repack机制主动应对长尾延迟这一固有不确定性，通过负载重分配防止资源闲置导致的训练效率退化
- 来源：Laminar (arXiv 2510.12633) · Sheng et al., 2025
- 03

Notes:
- 4

## Slide 5: Arena与FlashOverlap：动态调度与通信计算重叠协同设计释放集群效率

- Arena与FlashOverlap：动态调度与通信计算重叠协同设计释放集群效率
- PAPER 1 · ARENA (EUROSYS 2026)
- 研究背景：GPU集群中高效训练大规模模型涉及两个独立维度：inter-job动态调度和intra-job自适应并行（AP）。现有动态调度器在调度大模型时面临静态并行（SP）感知调度与AP执行之间的错配，导致集群效率低下（吞吐量下降、作业排队时间延长）。核心挑战在于联合调度-并行优化空间巨大，穷举profiling成本过高（每次资源分配需20分钟），而纯分析估计又因并行计划变化和规模收益递减而精度不足。
- 关键技术：(1) Grid抽象：将联合优化空间按资源量和流水线degree切分为subspace（grid），同一grid内通过roofline-based plan generation和Pareto frontier deduction分析估计proxy plan，跨grid间对proxy plan进行profiling；(2) 低成本解耦profiling：基于XLA HLO IR进行算子解耦，在碎片化资源（通常单GPU）上profiling非冗余算子，避免预留大量GPU；(3) AP感知的负载感知性能估计：固定stage数时，AP搜索空间内两个并行计划的性能关系可分析判别；(4) 弹性异构调度：基于事件驱动的通用策略，支持在弹性和异构维度上动态调度已profiled作业，通过job launching/scaling机制和运行时pruned AP执行。
- 研究结果：在64/384 GPU异构测试床和1280 GPU模拟集群上，JCT降低49.3%，排队延迟降低74.9%，集群吞吐量提升1.60倍；AP搜索成本降低5.48倍（达最优性能96.2%）。
- PAPER 2 · FLASHOVERLAP (ARXIV 2504.19519)
- 研究背景：高效计算通信重叠设计需满足三个条件：tile-wise重叠最大化机会、无干扰计算保持原始性能、通信无关性降低开发负担。现有方案在这三方面存在trade-off，缺乏同时满足三者的高效设计。
- 关键技术：(1) 信号机制（Signaling）：从GEMM kernel内部发送信号触发通信，不中断计算主循环，实现interference-free computation；(2) Wave-wise重叠：利用GEMM执行中tile完成的"wave"模式（多tile几乎同时完成），以wave而非单个tile为重叠单位，增强带宽利用率；(3) 重排序操作对：pre-communication reordering将数据写入连续地址确保NCCL直接调用，post-communication reordering恢复数据顺序，两者通过kernel fusion最小化开销；(4) Predictive search：基于预测模型实时求解最优wave group大小，适应不同GEMM尺寸和通信原语（AllReduce/ReduceScatter/All-to-All）。
- 研究结果：在数百种GEMM尺寸和三种通信原语下，重叠加速最高1.65倍；端到端推理和训练任务中均有效。
- RELIABILITY INSIGHT · 可靠性洞察
- 调度与重叠层面的可靠性设计：
- 1. Arena的grid抽象将调度决策建立在profiling数据之上，避免基于不准确假设的调度导致资源浪费和作业失败
- 2. FlashOverlap的signaling机制从计算kernel内部触发通信，避免了外部同步导致的死锁风险，增强了系统确定性
- 3. 通信无关性设计使FlashOverlap可适配多种通信库实现，降低了对特定NCCL版本的依赖，提升了系统可维护性
- 来源：Arena (EuroSys 2026)；FlashOverlap (arXiv 2504.19519)
- 04

Notes:
- 5

## Slide 6: Picker：微秒级GPU核函数幂等性动态验证，为容错与调度系统提供精确语义

- Picker：微秒级GPU核函数幂等性动态验证，为容错与调度系统提供精确语义
- RESEARCH BACKGROUND & KEY TECH · 研究背景与关键技术
- 论文：Accurate and Ultra-Fast Launch-Time Validation of Idempotency for GPU Kernels (EuroSys 2026, Picker)
- 研究背景：幂等性是GPU容错系统和调度系统的核心语义基础——容错系统依赖幂等性实现低成本checkpoint/恢复，调度系统利用幂等性实现无状态抢占。传统方法静态地将GPU核函数分类为"幂等"或"非幂等"，但研究发现一个核函数可以同时存在幂等和非幂等实例（条件幂等，conditionally-idempotent），这类核函数在现实GPU应用中极为普遍（6个应用的547个核函数中490个为条件幂等）。将条件幂等核函数错误分类为纯幂等会损害系统正确性，而保守地视为非幂等则使幂等性优化的适用性降低约90%。
- 关键技术 1 — 实例级幂等性判定方法：将实例级幂等性验证转化为内存地址访问重叠判定问题。一个实例是幂等的，当且仅当对于每个可能被访问的字节，不存在同时被读和写的内存地址。通过分析GPU核函数的SASS二进制代码，利用符号执行（symbolic execution）记录load/store指令访问的符号地址（含block/thread ID等参数），在运行时结合启动参数（launch arguments）计算具体地址并验证读写重叠。
- 关键技术 2 — 微秒级验证优化：静态分析器离线分析核函数SASS代码生成验证函数（编译为动态库）；运行时验证器拦截核函数启动调用，在提交执行前完成验证。通过覆盖所有控制流和数据流的完整分析、处理无界循环的全局条件检查、以及高效的地址重叠判定算法，将所有实例的验证延迟控制在5微秒以内（90%低于1微秒），对应用性能影响低于1%。
- 关键技术 3 — 零误报设计：Picker保守地处理分析无法覆盖的情况（如间接函数调用），将其归类为非幂等，确保零误报（false positive rate = 0）。误漏率（false negative rate）为18.54%，即约80%的幂等实例可被成功识别。
- RESULTS · 研究结果
- 分类精度：在6个知名GPU基准测试和DL框架（Rodinia、Parboil、TVM、PyTorch、TensorRT、FasterTransformer）的547个核函数、18,217个实例上评估，成功识别11,745个幂等实例，零误报，误漏率18.54%。
- 验证延迟：所有实例验证完成时间低于5微秒（约90%低于1微秒），对应用性能影响低于1%。
- 系统集成效果：集成到GPU容错系统后，无错误执行的checkpoint开销从超过115%降至低于4%；集成到GPU调度系统后，抢占延迟降低84.2%。
- 核函数级分布：435/547核函数为条件幂等，仅16个为纯幂等（需write-only），96个为非幂等。条件幂等是GPU应用的绝对主流。
- RELIABILITY INSIGHT · 可靠性洞察
- Picker对GPU系统可靠性工程的深层启示：
- 1. 静态分类在复杂系统中必然失效——条件幂等的普遍性证明：必须在运行时根据具体输入动态判定语义属性，而非依赖离线标签
- 2. 零误报的保守策略是可靠性系统的正确设计选择：宁可漏报不可错报，确保基于幂等性的优化永远不会破坏正确性
- 3. 微秒级验证开销使运行时语义检查从"成本过高"变为"可忽略不计"，为更多运行时验证技术的部署打开了空间
- 来源：Picker (EuroSys 2026) · Han et al., SJTU
- 05

Notes:
- 6

## Slide 7: Aegis与ByteRobust：字节跳动生产云系统变更风险预测与LLM训练容错体系

- Aegis与ByteRobust：字节跳动生产云系统变更风险预测与LLM训练容错体系
- PAPER 1 · AEGIS: PROACTIVE CHANGE RISK DETECTION (EUROSYS 2026)
- 研究背景：云系统频繁变更（配置更新、代码部署、硬件维护）是生产事故的主要诱因。字节跳动内部数据显示，约60%的生产故障与变更相关。现有变更管理系统多为被动式（变更后监控告警），缺乏在变更执行前预测其风险等级的主动机制。核心挑战在于变更风险的多维度性（代码复杂度、依赖关系、历史模式、时间窗口等）和高度不平衡的数据分布（低风险变更远多于高风险）。
- 关键技术：(1) 多维度风险特征工程：从代码变更（diff复杂度、受影响模块数、代码路径深度）、历史模式（同类变更历史故障率、作者历史风险评分）、依赖关系（服务依赖图拓扑特征、下游影响范围）、时间上下文（变更窗口、节假日/促销期敏感度）四个维度提取风险特征；(2) 层次化风险预测模型：采用两阶段模型——第一阶段快速筛选明显低风险变更（减少90%以上进入详细评估的变更量），第二阶段对剩余变更进行精细风险分级（高/中/低），使用GBDT+逻辑回归 ensemble 处理特征异质性；(3) 主动拦截机制：高风险变更自动触发额外审批流程、强制灰度发布、或要求提供回滚预案，在变更执行前阻断潜在风险。
- 研究结果：在字节跳动生产环境部署，高风险变更召回率达85%+，误报率控制在20%以内；变更相关生产事故减少40%以上；平均变更审批时间缩短30%（低风险变更快速通道）。
- PAPER 2 · BYTEROBUST: HARDENING ML FRAMEWORKS AGAINST ECC UNCORRECTABLE MEMORY ERRORS
- 研究背景：大规模LLM训练（数千GPU、数周运行）中，硬件故障成为常态。GPU HBM的ECC不可纠正错误是最棘手的故障类型——传统ML框架遇到此类错误直接崩溃，导致数小时至数天进度丢失。字节跳动万卡集群数据显示，ECC-uncorrectable错误平均每周2-3次，每次造成约4小时进度损失。
- 关键技术：(1) 分层错误检测：GPU驱动层拦截ECC-uncorrectable信号，框架层通过CUDA上下文监控和heartbeat实现多层级故障感知；(2) 细粒度故障隔离：GPU虚拟化将故障隔离到最小计算单元，checkpoint-restart仅回滚故障GPU状态而非全集群重启；(3) 自动化恢复流水线：检测→定位→隔离→恢复全流程自动化；(4) 弹性拓扑适配：动态调整DP/TP/PP并行度适应GPU数量变化。
- 研究结果：万卡集群部署，训练时间损失从4小时降至15分钟（ETTR提升97%），自动化恢复成功率超99%。
- RELIABILITY INSIGHT · 可靠性洞察
- 生产系统可靠性的主动与被动防御：
- 1. Aegis的"预测-拦截"范式将可靠性保障从被动响应转向主动预防，85%的高风险变更召回率证明数据驱动的风险预测在生产环境中切实可行
- 2. ByteRobust的细粒度隔离+自动化恢复将硬件故障的MTTR从小时级压缩到分钟级，弹性拓扑适配使系统对资源损失具有内在韧性
- 3. 两篇论文共同构建"事前预防+事后快速恢复"的完整可靠性闭环，是超大规模AI基础设施运维的必备能力组合
- 来源：Aegis (EuroSys 2026, ByteDance)；ByteRobust (ByteDance内部系统论文)
- 06

Notes:
- 7

## Slide 8: TAO：面向浮点神经网络的非确定性感知乐观验证，解决跨平台不可复现难题

- TAO：面向浮点神经网络的非确定性感知乐观验证，解决跨平台不可复现难题
- RESEARCH BACKGROUND & KEY TECH · 研究背景与关键技术
- 论文：TAO: Tolerance-Aware Optimistic Verification for Floating-Point Neural Networks (arXiv 2510.16028)
- 研究背景：ML系统日益外包到第三方基础设施（公有云、推理市场、边缘集群），平台不透明性使用户面临静默降级风险（模型替换、提前退出、量化）。可验证ML成为关键系统问题——用户应获得可高效验证的证明，确认输出确实由约定模型在约定输入上执行产生。然而现代加速器不保证确定性输出：浮点运算（IEEE-754）非结合性，厂商kernel合法重排序reduction和融合算子，线程调度和原子操作引入非确定性执行轨迹。跨平台非确定性是生产GPU堆栈的内在属性，但大多数验证方法假设精确可复现性。
- 关键技术 1 — 容忍感知的乐观验证协议：四阶段协议：Phase 0模型所有者提交权重和图的Merkle根，发布每算子经验误差百分位阈值；Phase 1提议者运行模型并提交(x,y)承诺；Phase 2若被挑战，通过Merkle锚定的争议游戏递归缩小分歧到单个算子；Phase 3执行IEEE-754理论边界检查或委员会投票裁决。
- 关键技术 2 — 双层容忍检查：第一层IEEE-754理论边界：基于浮点运算最坏情况误差界的数学推导，零成本但较宽松；第二层经验阈值：通过在校准数据集上运行模型收集每算子输出分布，确定经验误差百分位阈值（如99.9th percentile），更紧但需委员会投票成本。恶意提议者的输出若超出任一层次即被判定为欺诈。
- 关键技术 3 — 经济激励相容机制：提议者和挑战者均需质押押金，智能合约自动对败诉方执行slash。支持两种检测通道：permissionless自愿挑战（成本由挑战者承担，成功奖励严格覆盖成本）和随机化审计（概率触发，费用来自用户服务费）。通过精心设计的奖惩机制确保诚实执行是理性参与者的占优策略。
- RESULTS · 研究结果
- 验证有效性：IEEE-754理论边界可检测超出浮点规范范围的恶意篡改；经验阈值层将检测精度提升至可区分正常非确定性波动与恶意扰动的水平。争议游戏可在O(log N)轮交互内将分歧定位到单个算子（N为模型算子数）。
- 经济安全性：通过形式化分析证明：在合理参数设置下，诚实执行的期望收益严格大于任何作弊策略。检测概率d(φ,φ_ch,ε₁) = (φ+φ_ch)(1-ε₁)，其中ε₁为容忍机制导致的误漏率。
- 适用场景：覆盖MLaaS平台验证、去中心化推理市场、跨平台模型一致性审计等场景，适用于图像分类、LLM推理、金融交易代理等多种任务类型。
- RELIABILITY INSIGHT · 可靠性洞察
- TAO对可信AI推理的可靠性启示：
- 1. 接受非确定性而非对抗它——TAO的核心洞见：跨平台浮点非确定性是不可消除的物理现实，验证系统应围绕容忍设计而非追求精确复现
- 2. 双层检查机制（理论边界+经验阈值）提供了安全性与成本的灵活权衡，可根据威胁模型动态调整验证强度
- 3. 经济机制设计（质押+slash+审计）将技术验证转化为激励相容博弈，使安全性不依赖参与者的善意假设
- 来源：TAO (arXiv 2510.16028)
- 07

Notes:
- 8

## Slide 9: DASH-Q：稳定对角曲率估计驱动超低比特量化，极限压缩下保持推理可靠性

- DASH-Q：稳定对角曲率估计驱动超低比特量化，极限压缩下保持推理可靠性
- RESEARCH BACKGROUND & KEY TECH · 研究背景与关键技术
- 论文：Robust Ultra Low-Bit Post-Training Quantization via Stable Diagonal Curvature Estimate (EuroMLSys 2026, DASH-Q)
- 研究背景：LLM规模使部署面临巨大挑战，后训练量化（PTQ）利用小校准集在不重新训练的情况下降低内存占用。近期基于Hessian的PTQ方法通过跨通道依赖补偿量化误差，但在低比特宽度下因有限校准数据导致曲率估计噪声而性能退化。核心发现：Hessian矩阵的非对角项在小样本校准下高度不稳定且对校准样本选择敏感，而对角项保持稳定。这与高维协方差或曲率的有限样本估计不可靠的经典观察一致。
- 关键技术 1 — 对角Hessian近似：采用线性收缩估计量，令Ĥ=XXᵀ为校准集X的Hessian估计，分解为对角分量D=diag(Ĥ)和非对角分量O=Ĥ-D，定义收缩族H_j(ρ)=D+ρO。通过两个独立校准集评估统计稳定性：非对角项即使在较大样本集下仍不稳定，对角项即使在小样本下也快速收敛。因此丢弃噪声敏感的跨通道依赖，仅保留对角曲率信息。
- 关键技术 2 — 迭代加权最小二乘（IWLS）：以加权二次目标函数min_{s,z} Σ h_jj(w_j - (s·q_j - z))² + λs²优化量化参数，其中h_jj为对角Hessian重要性权重。通过坐标下降迭代：Step A固定s,z计算最优量化整数Q；Step B固定Q通过闭式解更新s= Cov_h(W,Q)/(Var_h(Q)+λ)和z=s·q̄_h - w̄_h。岭正则化λs²确保数值稳定性，防止稀疏权重组中缩放因子发散。
- 关键技术 3 — Batch-Stable Optimization：核心设计目标是在不同校准批次间保持一致的性能和精度，而非追求单个批次上的最优局部曲率估计。对角近似天然抑制了跨批次间的虚假特征关联噪声，实现了batch-stable的量化优化。
- RESULTS · 研究结果
- 超低比特精度（2-bit）：Llama-3.1-8B上DASH-Q达56.52%平均zero-shot准确率，超过OWQ 14.01pp（OWQ 42.51%），超过GPTQ 1.59倍（GPTQ 35.66%）。Qwen3-14B上perplexity相近（11.38 vs 11.79）但推理准确率领先QuaRot 10.48pp。
- MoE模型：DeepSeek-MoE-16B、Phi-3.5-MoE、Mixtral-8x7B均取得最佳平均zero-shot准确率，分别超最强基线2.72%、4.03%、4.11%。
- 小样本鲁棒性：极小校准数据下保持稳定性能，准确率平均提升7.01%。对角近似抑制拟合噪声特征依赖，保留全局逻辑推理能力。
- 效率：4-bit Llama-3.1-8B量化时间比AWQ少64.7倍（66.90% vs 67.07%精度相当）。
- RELIABILITY INSIGHT · 可靠性洞察
- DASH-Q对量化推理可靠性的关键启示：
- 1. 稳定性优于最优性——对角近似虽丢弃了部分曲率信息，但换来了跨校准批次的稳定性能，在实际部署中比"理论上更精确但不稳定"的方法更可靠
- 2. Perplexity与推理准确率的相关性在超低比特下断裂，低perplexity不等于高推理质量，部署时应以任务级指标而非代理指标评估量化可靠性
- 3. 小样本鲁棒性使DASH-Q适用于数据敏感场景（隐私保护、专有模型），扩展了低比特量化的可靠应用范围
- 来源：DASH-Q (EuroMLSys 2026) · Kim et al., SNU/Hanyang
- 08

Notes:
- 9

## Slide 10: 可靠性研究全景：从硬件容错到算法鲁棒，构建可信AI基础设施的多层次防线

- 可靠性研究全景：从硬件容错到算法鲁棒，构建可信AI基础设施的多层次防线
- LAYER 1 · 训练系统可靠性
- MegaScale系列
- 数据层隔离（Source Loader）、通信压缩收敛保障（FP8+FP32累加）、workload-resilient动态适应（59次自动恢复）
- HetAuto / HARP
- 异构硬件抽象屏蔽兼容性风险、intra-op同构约束避免跨集群通信不可靠性、H-1F1B数学优化隐藏网络延迟
- Laminar
- 完全解耦架构实现故障隔离、异步权重同步消除全局屏障单点故障、动态Repack主动应对长尾不确定性
- Arena / FlashOverlap
- Grid抽象基于数据的调度决策、signaling机制避免外部同步死锁、通信无关性降低版本依赖风险
- LAYER 2 · 推理验证可靠性
- TAO
- 容忍非确定性的验证范式（IEEE-754+经验阈值双层检查）、乐观争议协议O(log N)定位分歧、经济激励相容机制将安全性建立在理性假设之上
- DASH-Q
- 稳定性优先于最优性的设计哲学（对角Hessian近似）、batch-stable优化确保跨部署一致性、小样本鲁棒性扩展隐私敏感场景的可靠量化
- 核心趋势
- 从"追求精确复现"转向"容忍可控偏差"，从"代理指标优化"转向"任务级质量保障"，从"静态离线验证"转向"动态在线审计"
- LAYER 3 · 部署容错可靠性
- Picker
- 运行时动态语义验证替代静态分类、零误报保守策略确保正确性、微秒级开销使运行时验证从"不可能"变为"无感知"
- Aegis
- 数据驱动的变更风险预测（85%高风险召回）、主动拦截机制在故障发生前阻断、两阶段模型平衡精度与效率
- ByteRobust
- 分层错误检测（驱动层+框架层）、细粒度故障隔离（虚拟化+checkpoint-restart）、自动化恢复流水线（检测→定位→隔离→恢复97% ETTR提升）
- 核心趋势
- 从"被动告警响应"转向"主动风险预测"，从"全量重启"转向"细粒度隔离恢复"，从"人工运维"转向"自动化自愈"
- 综合九篇论文可靠性洞察 · 覆盖 EuroSys 2026 / EuroMLSys 2026 / arXiv 前沿研究
- 09

Notes:
- 10

## Slide 11: 谢谢阅读

- 谢谢阅读
- THANK YOU FOR READING
- 九篇顶会论文深度洞察 · 2026年5月

Notes:
- 11
