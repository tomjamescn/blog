---
title: Online Ensemble Learning for Sector Rotation（论文翻译）
published: 2025-12-20
description: 无梯度框架下的在线集成学习：用行业轮动做实证，附中文翻译与英文原文。
tags:
  - 论文
  - 行业轮动
  - 集成学习
  - 翻译
category: 论文
draft: false
---
## Online Ensemble Learning for Sector Rotation: A Gradient-Free Framework

> 中文名称

[arxiv](https://arxiv.org/abs/2304.09947)

[markdown格式](/posts/2025-12-20-online-ensemble-sector-rotation/)

[原文翻译](https://docsify.cdertcn.xyz/#/%E8%AE%BA%E6%96%87/AlphaSAGE/%E5%8E%9F%E6%96%87%E7%BF%BB%E8%AF%91)

[精读](/posts/2025-12-20-online-ensemble-sector-rotation/)

## AlphaSAGE: 基于GFlowNets的结构感知Alpha挖掘用于鲁棒探索

**作者：**
- Binqi Chen♠,♢
- Hongjun Ding♡
- Ning Shen⋆
- Taian Guo♠,♢
- Jinsheng Huang♠,♢
- Luchen Liu♢,✉
- Ming Zhang♠,✉

**机构：**
- ♠ 北京大学计算机科学学院，多媒体信息处理国家重点实验室，PKU-Anker LLM实验室，中国
- ♢ 正韧量化，北京，中国
- ♡ 纽约市立大学巴鲁克学院
- ⋆ 英属哥伦比亚大学统计系

**联系方式：**
{cbq, taianguo, hjs}@stu.pku.edu.cn, hongjun.ding.baruchmfe@gmail.com,
ning.shen@stat.ubc.ca, liulc@zhengrenquant.com, mzhang_cs@pku.edu.cn

✉ 通讯作者

---

### 摘要

预测信号（即alpha因子）的自动化挖掘是量化金融中的核心挑战。虽然强化学习（RL）已成为生成公式化alpha因子的有前景的范式，但现有框架从根本上受到三个相互关联问题的阻碍。首先，它们存在奖励稀疏性问题，即只有在完成完整公式后才能获得有意义的反馈，导致低效和不稳定的探索。其次，它们依赖于数学表达式的语义不充分的序列表示，无法捕获决定alpha行为的结构。第三，标准RL目标是最大化期望回报，这本质上驱使策略趋向单一最优模式，直接与实践中对多样化非相关alpha组合的需求相矛盾。

为了克服这些挑战，我们引入了**AlphaSAGE**（Structure-Aware Alpha Mining via Generative Flow Networks for Robust Exploration），这是一个基于三个核心创新构建的新框架：
1. 基于关系图卷积网络（RGCN）的结构感知编码器
2. 使用生成流网络（GFlowNets）的新框架
3. 密集的多方面奖励结构

实证结果表明，AlphaSAGE在挖掘更多样化、新颖且高度预测性的alpha组合方面优于现有基线，从而提出了自动化alpha挖掘的新范式。

**代码地址：** https://github.com/BerkinChen/AlphaSAGE

---

### 1. 引言

量化交易的主要目标是识别和利用市场低效性，这一追求集中在"alpha因子"的挖掘上。这些alpha因子是预测信号，通常表示为数学表达式，旨在预测资产收益，因此是系统化交易策略的基石。¹ 因此，alpha挖掘（高质量alpha因子的高效构建）构成了量化研究的核心：高质量的alpha因子能够实现更准确的收益预测、改进的风险调整组合构建，并最终获得卓越的超额收益。

传统上，alpha挖掘一直是一个手动的、假设驱动的过程。研究人员提出金融或经济假设，将其转化为候选alpha因子，并通过统计检验或回测验证其预测能力。虽然这一流程带来了有影响力的发现，如价值、动量和质量alpha因子（Kakushadze, 2016），但它存在可扩展性有限和对人类直觉的强烈依赖。随着金融市场复杂性的增加，假设驱动范式难以应对高维数据中的大量非线性交互，使得发现新颖且不相关的信号变得越来越具有挑战性。

![图1：Alpha因子的不同形式](https://arxiv.org/html/2509.25055v2/x1.png)

**图1：** Alpha因子的不同形式：(a) 公式化alpha；(b) Alpha的表达式树；(c) Alpha的逆波兰表示法（RPN）

最近的进展推动了向自动化alpha挖掘的转变，其中机器学习算法系统地搜索可能公式的巨大组合空间。早期努力通常依赖于遗传算法（GA）（Chen等，2021；Zhang等，2020；Cui等，2021），该算法使用突变和交叉算子进化候选公式。尽管产生了可解释的公式，但GA方法在计算上可能效率低下，并且如果突变率没有精心设计，往往会收敛到局部最优。最近，强化学习（RL）（Yu等，2023；Zhu & Zhu，2025；Zhao等，2024；Xu等，2024）已成为一种强大的替代方案，将alpha构建框架化为顺序决策过程，其中智能体逐步构建公式。基于RL的方法承诺更高的效率和可扩展性，但也继承了几个关键挑战，包括奖励稀疏性、结构表示不足和生成alpha的多样性有限。

将RL直接应用于alpha挖掘通常充满了限制其效能的重大障碍。首先，当前方法通常存在严重的"冷启动"问题，因为奖励信号——通常基于alpha的信息系数（IC）——极其稀疏（Zhao等，2025）。其次，大多数现有方法将alpha表达式表示为简单的token序列，通常由序列模型（如LSTM）处理。这种表示无法捕获公式中固有的逻辑和层次结构。最后，传统RL旨在最大化单一奖励函数，往往产生相对统一的alpha挖掘路径，缺乏构建鲁棒组合所必需的多样性（Tang等，2025）。

为了克服这些限制，我们提出了**AlphaSAGE**（Structure-Aware Alpha Mining via Generative Flow Networks for Robust Exploration），这是一个全面的框架，旨在解决alpha挖掘中探索、语义理解和多样性的核心问题。为了评估模型的有效性，我们基于中国和美国股票市场的真实历史数据进行了广泛的实验。实验结果表明，该模型在不同市场上均优于现有模型。

**我们的贡献总结如下：**

- 我们引入了基于关系图卷积网络（RGCN）（Schlichtkrull等，2018）的**结构感知编码器**，该编码器在alpha的抽象语法树（AST）表示上操作，以捕获其语义和组合性质。

- 我们提出了使用**生成流网络**（GFlowNets）（Bengio等，2021；Malkin等，2022；Bengio等，2023）的生成框架，该框架学习采样多样化的候选集，直接解决了对多样化alpha组合的需求。

- 我们提出了一个**密集的多方面奖励函数**，结合了终端性能与结构完整性和新颖性的内在奖励，以有效指导GFlowNet的探索。

---

### 2. 背景和相关工作

#### 2.1 Alpha挖掘与组合

在量化金融中，**alpha因子**是将历史市场数据确定性转换为旨在预测未来收益的信号。当表示为符号程序（例如，抽象语法树）时，alpha因子保持可解释性和可审计性。Alpha质量通常由基于相关性的指标（例如，IC）来总结，该指标在alpha输出和后续收益之间计算。

早期的发现流程是手动的和假设驱动的。最近的自动化——最显著的是遗传算法（GA）（Chen等，2021；Zhang等，2020；Cui等，2021）和强化学习（RL）（Yu等，2023；Zhu & Zhu，2025；Zhao等，2024；Xu等，2024）——扩大了搜索空间，但引入了三个反复出现的挑战：稀疏和延迟的奖励、alpha结构的弱编码以及向少数相似解决方案的模式崩溃。由于单个alpha因子通常在时间和市场上不稳定，从业者会组装一个alpha库并将它们组合成组合级别的信号。简单的线性组合在实践中很普遍，但alpha之间的高相关性会使系数估计不可靠，并降低鲁棒性和可解释性。

这些观察激发了联合优化预测能力和多样性的框架。我们的设计遵循这一原则：它在生成过程中鼓励结构不同的alpha，并用透明的、自适应加权的方案组合它们，该方案强调低alpha间依赖性。更多细节见附录B.1。

#### 2.2 图神经网络

图神经网络（GNN）（Scarselli等，2008；Yao等，2019；Schlichtkrull等，2018）通过从邻居收集信息然后使用该上下文细化节点的表示来更新每个节点。堆叠层允许信息在多个跳跃上传播，因此节点捕获局部属性和更广泛的结构关系。当因子候选表示为图——例如公式化alpha的树——时，GNN可以比序列模型更自然地编码语义相似性和结构约束。这使得它们对于学习因子的嵌入、指导符号表达式的搜索以及在表示级别测量多样性具有吸引力。更多细节见附录B.2。

#### 2.3 生成流网络

生成流网络（GFlowNets）（Bengio等，2021；Malkin等，2022；Bengio等，2023）是逐步构建对象的生成学习器，旨在采样多样化的高奖励解决方案集，而不是崩溃到单一最优解。它们将生成视为在有向无环状态空间中从初始空状态移动到终端有效对象。通过学习互补的前向和后向策略并匹配通过状态的"流"，GFlowNets近似由下游奖励塑造的采样分布。实际上，这产生了既具有奖励意识又寻求多样性的探索，产生具有不同结构和竞争性质量的候选组合——这些特性与alpha发现和组合的需求非常一致。更多细节见附录B.3。

---

### 3. 方法论

#### 3.1 框架概述和问题表述

自动alpha发现的主要目标是在潜在数学表达式（即"alpha因子"）的巨大组合搜索空间 $\mathcal{X}$ 中导航。每个alpha $\alpha \in \mathcal{X}$ 是一个函数，将第 $d$ 天的 $N$ 个资产的 $M$ 个特征的历史市场数据（表示为 $X_d \in \mathbb{R}^{N \times M}$）映射到预测信号向量 $z_d = \alpha(X_d) \in \mathbb{R}^N$。这些信号的质量根据未来资产收益 $y_d \in \mathbb{R}^N$ 进行评估。

现有的RL框架将此建模为顺序决策问题，以构建协同的alpha组合。在这种范式中，智能体迭代生成新的alpha以添加到不断发展的池 $\mathcal{F}$ 中。生成新alpha $\alpha_{\text{new}}$ 的奖励是其对在更新池上训练的组合模型 $c(\cdot)$ 性能的边际贡献。每一步的目标是找到一个最大化这种改进的alpha：

$$\alpha^*_{\text{new}} = \arg\max_{\alpha \in \mathcal{X}} \mathbb{E}[R(\alpha|\mathcal{F})]$$

其中奖励定义为 $R(\alpha|\mathcal{F}) = \text{IC}(c(X; \mathcal{F} \cup \{\alpha\})) - \text{IC}(c(X; \mathcal{F}))$。这种表述创建了一个非平稳马尔可夫决策过程，因为任何给定alpha的奖励在池 $\mathcal{F}_t$ 更新时都会改变。虽然这种方法鼓励单一贪婪构建的组合内的协同作用，但它不会学习所有高质量alpha的全局分布。

我们将alpha发现重新表述为学习生成策略 $P_\theta(\alpha)$ 的问题，该策略直接在整个空间 $\mathcal{X}$ 上建模高质量alpha的分布。策略经过训练，使得采样任何alpha的概率与精心设计的奖励函数 $R(\alpha)$ 成正比，该函数反映其内在质量和新颖性：

$$P_\theta(\alpha) \propto R(\alpha), \quad \forall \alpha \in \mathcal{X}$$

通过从这个学习的全局分布中采样，而不是遵循单一构建路径，我们可以生成更多样化和鲁棒的候选alpha组合。

#### 3.2 通过生成流网络生成Alpha

为了满足对多样化组合的需求，我们提出了使用GFlowNets的新框架。GFlowNet是一种概率生成模型，旨在学习从空间 $\mathcal{X}$ 中采样对象 $\alpha$ 的随机策略，概率 $P(\alpha)$ 与给定奖励函数 $R(\alpha)$ 成正比。

alpha的构建被建模为在表示为有向无环图（DAG）的状态空间中的轨迹 $\tau = (s_0 \to s_1 \to \cdots \to s_n = \alpha)$。

- **状态** $(s \in \mathcal{S})$：部分构建的AST。初始状态 $s_0$ 是空树。终端状态是完整且有效的AST，形成空间 $\mathcal{X} \subset \mathcal{S}$。

- **动作** $(a \in \mathcal{A})$：向部分AST的开放叶节点添加新token（算子或特征）。根据状态 $s$，无效动作被屏蔽，下一个token从屏蔽分布中采样。

- **完整轨迹**：完整轨迹对应于构建有效的表达式树。只有这样的轨迹被认为是终端的并有资格进行评估。

为了防止表达式过度增长或在超过最大token长度后被强制终止到无效状态，我们引入了**早停机制**。具体来说，当当前堆栈已经形成有效表达式时，生成过程可能以以下概率停止：

$$p = \frac{\text{Len}(s_t)}{\text{MaxLen}}$$

其中 $\text{Len}(s_t)$ 是 $s_t$ 中的节点数，$\text{MaxLen}$ 是允许的最大长度。这种机制在探索更长表达式和产生语法上有效公式的效率之间取得平衡。

![图2：AlphaSAGE概述](https://arxiv.org/html/2509.25055v2/x2.png)

**图2：AlphaSAGE概述。** (a) **AlphaGenerator**：从空状态开始，GNN编码器嵌入部分表达式树；GFlowNet策略在有效编辑上产生屏蔽的动作logits。我们采样下一个token，在触发时通过强制SEP应用早停，并继续直到形成终端有效alpha。生成的公式 $\alpha_n$ 和其嵌入 $e_n$ 被保留用于评估。(b) **AlphaEvaluator**：每个 $\alpha_n$ 使用 $R_{\text{SA}}$（嵌入-行为对齐）、$R_{\text{NOV}}$（相对于现有alpha集的新颖性）、$R_{\text{IC}}$（预测相关性）和熵正则化器 $L_{\text{ENT}}$（来自动作logit缓冲区）进行评分。这些组件连同轨迹平衡项 $L_{\text{TB}}$，被聚合到最终训练目标中。

GFlowNet学习用于构建对象的前向策略 $P_F(s_{t+1}|s_t; \theta)$ 和用于解构的后向策略 $P_B(s_t|s_{t+1}; \theta)$。训练目标在整个状态空间中强制执行流匹配条件，确保生成完整alpha $\alpha$ 的概率与目标分布匹配：

$$P(\alpha) = \sum_{\tau: s_n = \alpha} P_F(\tau) = \frac{R(\alpha)}{Z}$$

其中 $Z = \sum_{\alpha' \in \mathcal{X}} R(\alpha')$ 是表示总流或配分函数的可学习参数。

虽然存在几种损失函数，但我们使用**轨迹平衡（TB）损失**，它特别适合我们的场景，因为它关注完整轨迹。给定轨迹 $\tau$ 的TB损失为：

$$L_{\text{TB}}(\tau) = \left( \log Z_\theta + \sum_{t=1}^{n} \log P_F(s_t|s_{t-1}; \theta) - \log R(s_n) - \sum_{t=1}^{n} \log P_B(s_{t-1}|s_t; \theta) \right)^2$$

其中 $Z_\theta$ 是近似总流的可学习标量。在采样轨迹上最小化此损失训练策略，产生一个产生多样化高奖励alpha集的模型。

#### 3.3 GNN嵌入和结构感知奖励

现有方法的一个根本限制是它们依赖于在扁平表示（如逆波兰表示法）上操作的序列编码器（例如，LSTM）。这种方法无法捕获数学表达式的层次结构，将逻辑上等价的公式（例如，`close + open` 和 `open + close`）视为不同的序列。为了克服这一点，我们首先将每个公式化alpha $\alpha$ 解析为其对应的AST，表示为 $T_\alpha = (V_\alpha, E_\alpha)$，其中 $V_\alpha$ 是节点集（算子和特征），$E_\alpha$ 是表示计算层次结构的边集。这种表示对语义上无关紧要的句法变化是不变的。

为了捕获 $T_\alpha$ 中不同类型的算子和特征之间关系的异质性，我们采用**RGCN**作为编码器。与将所有边统一对待的标准GNN不同，RGCN明确建模多种关系类型，这对于区分（例如）时间算子和特征之间的边与时间算子和其窗口长度之间的边至关重要。

每个节点 $v \in V_\alpha$ 用特征向量 $h_v^{(0)}$ 初始化。在第 $l$ 层，节点 $v$ 的隐藏表示更新为：

$$h_v^{(l)} = \text{ReLU}\left( \sum_{r \in \mathcal{R}} \sum_{u \in \mathcal{N}_r(v)} \frac{1}{c_{v,r}} W_r^{(l)} h_u^{(l-1)} + W_0^{(l)} h_v^{(l-1)} \right)$$

$$e_\alpha = \text{MaxPooling}\{h_v^{(L)}\}_{v \in V_\alpha}$$

其中 $\mathcal{R}$ 是关系类型集，$\mathcal{N}_r(v)$ 表示通过关系 $r$ 连接的节点 $v$ 的邻居，$c_{v,r}$ 是归一化常数（例如，$|\mathcal{N}_r(v)|$），$W_r^{(l)}$ 是特定于关系 $r$ 的可训练权重矩阵，$W_0^{(l)}$ 是自环变换矩阵。这种嵌入提供了alpha的关系感知和结构感知表示。

为了确保学习的嵌入不仅具有结构感知性，而且对alpha的实际行为具有预测性，我们引入了**结构感知（SA）奖励**。目标是进一步确保具有相似结构嵌入的alpha表现出相似的行为模式。

设 $Z_i \in \mathbb{R}^{D \times N}$ 为 $\alpha_i$ 的横截面归一化输出的时间序列向量，$Z_i(d) \in \mathbb{R}^N$ 为第 $d$ 天的输出。我们基于 $\alpha_i$ 和 $\alpha_j$ 的输出定义行为距离：

$$d_{\text{behav}}(\alpha_i, \alpha_j) = \frac{1}{D} \sum_{d=1}^{D} (Z_i(d) - Z_j(d))^2$$

$$w_{ij} = \frac{\exp(-\|e_{\alpha_i} - e_{\alpha_j}\|^2)}{\sum_{k \in \mathcal{N}_K(\alpha_i)} \exp(-\|e_{\alpha_i} - e_{\alpha_k}\|^2)}, \quad j \in \mathcal{N}_K(\alpha_i)$$

$$R_{\text{SA}}(\alpha_i) = \exp\left( -\sum_{j \in \mathcal{N}_K(\alpha_i)} w_{ij} \cdot d_{\text{behav}}(\alpha_i, \alpha_j) \right)$$

其中 $\mathcal{N}_K(\alpha_i)$ 是 $\alpha_i$ 的K最近邻。

#### 3.4 多方面奖励函数和训练目标

GFlowNet的有效性关键取决于奖励函数 $R(\alpha)$ 的设计。为了解决奖励稀疏性并有效指导探索，我们设计了一个密集的多方面奖励函数，该函数动态组合几个组件。

在训练步骤 $T$ 对完成的 $\alpha$ 的总奖励是三个组件的加权和：

1. **终端性能奖励** $(R_{\text{IC}})$：alpha预测能力的主要度量，定义为其信息系数：

$$R_{\text{IC}}(\alpha) = \text{IC}(\alpha, y) = \left| \mathbb{E}_d\left[ \frac{\text{Cov}(\alpha(X_d), y_d)}{\sqrt{\text{Var}(\alpha(X_d)) \cdot \text{Var}(y_d)}} \right] \right|$$

2. **结构感知奖励** $(R_{\text{SA}})$：如公式10所定义，该奖励为对齐alpha的结构嵌入与其行为提供了密集信号。

3. **新颖性奖励** $(R_{\text{NOV}})$：为了鼓励发现新颖的alpha，我们引入了新颖性奖励。它惩罚与动态更新的先前发现的高质量alpha库 $\mathcal{F}_{\text{known}}$ 的相似性。定义为：

$$R_{\text{NOV}}(\alpha) = 1 - \max_{\alpha' \in \mathcal{F}_{\text{known}}} |\text{IC}(\alpha, \alpha')|$$

这些奖励组件使用时间相关的加权方案进行组合，以在整个训练过程中平衡不同的目标。最终奖励函数为：

$$R(\alpha, T) = R_{\text{IC}}(\alpha) + \lambda(T) R_{\text{SA}}(\alpha) + \eta(T) R_{\text{NOV}}(\alpha)$$

其中 $\lambda(T) = (1 - \frac{T}{T_{\text{anneal}}}) \cdot \lambda_{\max}$ 是逐渐降低结构感知奖励权重的调度函数，$\eta(T) = (1 - \frac{t}{T_{\text{anneal}}}) \cdot \eta_{\max}$ 是新颖性奖励的权重。

此外，为了防止过早收敛并鼓励动作级别的细粒度探索，我们在最终训练目标中添加了策略熵奖励。目标是最小化由前向策略的熵正则化的期望轨迹平衡损失：

$$L_{\text{ENT}} = -\mathbb{E}_{\tau \sim P_F(\tau; \theta)}\left[ \sum_{t=0}^{n-1} H(\pi_\theta(\cdot|s_t)) \right]$$

$$L_{\text{final}} = \mathbb{E}_{\tau \sim P_F(\tau; \theta)}[L_{\text{TB}}(\tau)] + \beta \cdot L_{\text{ENT}}$$

其中 $H(\pi_\theta(\cdot|s_t))$ 是状态 $s_t$ 处动作选择策略的熵，$\beta$ 是控制熵正则化强度的超参数。这个综合目标指导AlphaSAGE学习生成策略，产生多样化、新颖且高度预测性的alpha因子组合。

#### 3.5 Alpha组合

对于组合阶段，我们遵循AlphaForge（Shi等，2025a）提出的方法。具体来说，该框架不是固定静态的alpha集，而是执行动态重新选择和挖掘alpha的线性组合。在每个时期，通过简单的线性回归过滤并重新加权最近有效的alpha，产生一个时变的"Mega-Alpha"。

这种设计是有利的，因为它快速适应制度变化，同时保持可解释性：alpha贡献保持透明，组合通过丢弃陈旧或冗余信号来避免过拟合。与复杂的非线性组合器相比，该方法在鲁棒性、效率和解释清晰度之间提供了平衡。

---

### 4. 实验和结果

#### 4.1 实验设置

**评估指标**

基于先前的工作（Yu等，2023；Tang等，2025）和实际交易场景，我们采用了两类指标进行模型评估：

1. **相关性指标**：包括信息系数（IC）、IC信息比率（ICIR）、排名信息系数（RIC）、RIC信息比率（RICIR）

2. **组合指标**：包括年化收益（AR）、最大回撤（MDD）、夏普比率（SR）

所有指标越高越好。详细定义和回测设置见附录C.1。

**数据集**

我们从两个主要市场选择了三个重要子集（Yang等，2020）：中国市场的沪深300和中证500，以及美国市场的标普500。中国市场的训练集/验证集/测试集划分定义如下：2010-01-01至2020-12-31 / 2021-01-01至2021-12-31 / 2022-01-01至2024-12-31。美国市场：2010-01-01至2016-12-31 / 2017-01-01至2017-12-31 / 2018-01-01至2020-12-31。² 详细的超参数设置见附录C.2。

**基线方法**

我们将AlphaSAGE与几种基线方法进行比较：

1. 传统机器学习方法包括MLP（Murtagh，1991）、LightGBM（Ke等，2017）和XGBoost（Chen & Guestrin，2016）

2. 基于GA的方法包括GP（Chen等，2021）

3. 基于RL的方法包括AlphaGen（Yu等，2023）和AlphaQCM（Zhu & Zhu，2025）

4. 基于生成对抗网络的方法包括AlphaForge（Shi等，2025a）

基线的详细信息见附录C.3。

#### 4.2 整体性能

表1总结了沪深300/500和标普500的结果：AlphaSAGE在所有相关性指标上排名第一，ICIR/RICIR明显更高，这些收益转化为最佳的组合结果（最高年化收益、最低回撤、最高夏普比率）。

**表1：不同方法在沪深300、中证500（中国）和标普500（美国）上的性能比较。** 粗体和下划线数字分别表示所有比较方法中的最佳和次佳性能。

| 数据集 | 方法 | 相关性指标 | | | | 组合指标 | | |
|--------|------|------|------|------|------|------|------|------|
| | | **IC** | **ICIR** | **RIC** | **RICIR** | **AR** | **MDD** | **SR** |
| **沪深300** | MLP | 0.020 | 0.158 | 0.019 | 0.142 | 3.54% | -20.9% | 0.68 |
| | LightGBM | 0.011 | 0.124 | 0.006 | 0.064 | 2.61% | -18.5% | 0.53 |
| | XGBoost | 0.031 | 0.243 | 0.033 | 0.248 | 5.40% | -17.5% | 1.26 |
| | GP | 0.026 | 0.215 | 0.028 | 0.216 | <u>6.80%</u> | -17.6% | <u>1.55</u> |
| | AlphaGen | <u>0.058</u> | <u>0.414</u> | <u>0.057</u> | <u>0.360</u> | 4.00% | -22.6% | 0.76 |
| | AlphaQCM | 0.043 | 0.262 | 0.042 | 0.246 | 1.95% | -24.8% | 0.36 |
| | AlphaForge | 0.041 | 0.259 | 0.052 | 0.306 | 3.90% | <u>-21.9%</u> | 0.88 |
| | **AlphaSAGE(ours)** | **0.079** | **0.496** | **0.094** | **0.583** | **7.62%** | **-17.3%** | **1.71** |
| **中证500** | MLP | 0.017 | 0.185 | 0.020 | 0.233 | 1.56% | -24.3% | 0.27 |
| | LightGBM | 0.024 | 0.305 | 0.021 | 0.264 | 4.61% | -17.5% | 0.89 |
| | XGBoost | 0.039 | 0.365 | 0.052 | 0.528 | 5.50% | -17.1% | 1.15 |
| | GP | 0.014 | 0.238 | 0.022 | 0.233 | 3.04% | -19.4% | 0.56 |
| | AlphaGen | 0.032 | 0.270 | 0.031 | 0.230 | 1.15% | -32.4% | 0.19 |
| | AlphaQCM | 0.048 | <u>0.378</u> | <u>0.073</u> | <u>0.546</u> | 4.06% | -24.0% | 0.75 |
| | AlphaForge | <u>0.053</u> | 0.345 | 0.083 | 0.600 | <u>4.18%</u> | <u>-16.7%</u> | <u>0.93</u> |
| | **AlphaSAGE(ours)** | **0.054** | **0.379** | **0.084** | **0.637** | **5.53%** | **-16.0%** | **1.20** |
| **标普500** | MLP | 0.035 | 0.287 | 0.020 | 0.143 | 12.85% | -5.6% | 3.35 |
| | LightGBM | 0.023 | 0.196 | 0.018 | 0.165 | 11.11% | <u>-5.1%</u> | 4.22 |
| | XGBoost | 0.016 | 0.159 | 0.026 | 0.168 | 13.25% | -8.3% | 3.61 |
| | GP | 0.032 | 0.308 | 0.002 | 0.016 | 13.39% | -13.0% | 3.15 |
| | AlphaGen | <u>0.044</u> | <u>0.396</u> | 0.013 | 0.127 | 10.31% | -5.5% | 3.96 |
| | AlphaQCM | 0.038 | 0.262 | 0.010 | 0.071 | 13.86% | -13.0% | 3.30 |
| | AlphaForge | 0.039 | 0.422 | <u>0.031</u> | <u>0.324</u> | <u>17.24%</u> | -5.0% | <u>6.30</u> |
| | **AlphaSAGE(ours)** | **0.052** | **0.493** | **0.038** | **0.382** | **19.47%** | **-4.2%** | **6.32** |

² 由于数据源的限制，本研究中使用的美国市场数据截止于2020-12-31。

![图3：沪深300累积收益](https://arxiv.org/html/2509.25055v2/x3.png)

**图3：沪深300（2022-2024）的累积收益。** AlphaSAGE（我们的方法）、所有基线和沪深300指数基准之间的比较。

图3进一步显示，在沪深300（2022-2024）上，AlphaSAGE在累积收益方面保持持续领先，回撤更平滑，恢复更快，反弹捕获更强；沪深300指数始终落后，凸显了主动因子发现和组合的价值。

#### 4.3 消融研究

表2显示，普通GFlowNet基线最弱；仅添加早停（ES）进一步恶化，暗示ES需要更强的编码器。用GNN替换序列编码器在相关性和风险指标上提供了最大的单次提升，突出了结构感知表示的价值。添加结构感知奖励（SA）改善了排名稳定性（ICIR/RICIR）并收紧了回撤。引入新颖性奖励（NOV）通过减少因子之间的冗余提高了信号质量和可交易性。最后，熵正则化器（ENT）产生最佳整体结果——更高的IC/RIC、AR和夏普比率以及受控的MDD——表明改进的探索而不脆弱，并支持方法对组件选择的鲁棒性。

**表2：沪深300上的消融研究。** 基础模型是GflowNets，其中ES表示早停，GNN表示是否使用GNN或LSTM作为编码器，SA代表结构感知奖励，NOV代表新颖性奖励，ENT表示熵损失。

| 包含的组件 | | | | | 相关性指标 | | | | 组合指标 | | |
|-----------|---|---|---|---|------|------|------|------|------|------|------|
| **ES** | **GNN** | **SA** | **NOV** | **ENT** | **IC** | **ICIR** | **RIC** | **RICIR** | **AR** | **MDD** | **SR** |
| ✗ | ✗ | ✗ | ✗ | ✗ | 0.048 | 0.393 | 0.057 | 0.437 | 3.63% | -22.9% | 0.72 |
| ✓ | ✗ | ✗ | ✗ | ✗ | 0.046 | 0.313 | 0.060 | 0.397 | -0.47% | -24.8% | -0.11 |
| ✓ | ✓ | ✗ | ✗ | ✗ | 0.070 | 0.495 | 0.088 | 0.554 | 5.58% | -19.4% | 1.25 |
| ✓ | ✓ | ✓ | ✗ | ✗ | 0.071 | 0.453 | 0.088 | 0.566 | 4.68% | -17.6% | 1.14 |
| ✓ | ✓ | ✓ | ✓ | ✗ | 0.075 | 0.494 | 0.092 | 0.614 | 6.77% | -17.8% | 1.53 |
| ✓ | ✓ | ✓ | ✓ | ✓ | **0.079** | **0.496** | **0.094** | **0.583** | **7.62%** | **-17.3%** | **1.71** |

#### 4.4 敏感性分析

我们在沪深300上改变新颖性奖励（$R_{\text{NOV}}$）和结构感知奖励（$R_{\text{SA}}$）的权重（图4）。对于 $R_{\text{NOV}}$，相关性和组合指标在小到中等水平时有所改善，并在新颖性占主导地位之前保持在广泛的平台期。对于 $R_{\text{SA}}$，改进在相关性和组合指标上大多是单调的，回撤稳定。总体而言，AlphaSAGE表现出平滑的响应，没有突然的性能下降，表明对广泛的超参数选择具有鲁棒性，并且在操作区域周围具有低敏感性。

![图4：敏感性分析](https://arxiv.org/html/2509.25055v2/x4.png)

**图4：沪深300上$R_{\text{NOV}}$和$R_{\text{SA}}$权重的敏感性分析。** 对于y轴，IC、RIC、AR和MDD参考左侧轴；ICIR、RICIR和SR参考右侧轴。

---

### 5. 结论

我们介绍了AlphaSAGE，一个用于公式化alpha发现和组合的结构感知、寻求多样性的框架。该方法统一了用于符号表达式的GNN编码器、探索多个高奖励模式的GFlowNet生成器，以及耦合预测质量、表示-行为对齐、新颖性压力和基于熵的正则化的多信号训练目标。然后，透明的、动态的线性组合器将候选alpha转化为可交易的组合信号，同时保持可解释性。

从经验上看，AlphaSAGE在沪深300/500和标普500上提供了一流的相关性指标，并始终将这些收益转化为卓越的组合结果。在沪深300（2022-2024）上，其累积收益曲线保持持续领先，回撤更平滑，恢复更快，反弹捕获更强，突出了跨市场制度的鲁棒泛化。消融研究将最大的单次提升归因于结构感知编码（GNN），自监督对齐改善了排名稳定性和风险控制，新颖性奖励提供了有用的多样性，提高了信号质量和可交易性，熵正则化锐化了探索而不脆弱。敏感性研究显示，在新颖性和对齐权重的广泛范围内响应平滑，表明调整负担低和实际鲁棒性。

总的来说，这些结果表明，耦合结构感知表示、寻求多样性的生成和有原则的多信号监督，可以在信号质量及其转化为实现收益方面产生可靠的改进，同时保持因子如何生成和组合的透明度。

---

### 致谢

本文得到了国家重点研发计划（项目编号2023YFC3341203）和国家自然科学基金（NSFC项目编号62276002）的部分支持。

---

### 参考文献

- Bengio, E., Jain, M., Korablyov, M., Precup, D., & Bengio, Y. (2021). Flow network based generative models for non-iterative diverse candidate generation. Advances in neural information processing systems, 34, 27381-27394.
- Bengio, Y., Lahlou, S., Deleu, T., Hu, E. J., Tiwari, M., & Bengio, E. (2023). Gflownet foundations. Journal of Machine Learning Research, 24(210), 1-55.
- Bronstein, M. M., Bruna, J., Cohen, T., & Veličković, P. (2021). Geometric deep learning: Grids, groups, graphs, geodesics, and gauges. arXiv preprint arXiv:2104.13478.
- Chen, T., Chen, W., & Du, L. (2021). An empirical study of financial factor mining based on gene expression programming. In 2021 4th International Conference on Advanced Electronic Materials, Computers and Software Engineering (AEMCSE) (pp. 1113-1117). IEEE.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785-794).
- Cui, C., Wang, W., Zhang, M., Chen, G., Luo, Z., & Ooi, B. C. (2021). AlphaEvolve: A learning framework to discover novel alphas in quantitative investment. In Proceedings of the 2021 International Conference on Management of Data (pp. 2208-2216).
- Kakushadze, Z. (2016). 101 formulaic alphas. arXiv preprint arXiv:1601.00991.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In Advances in Neural Information Processing Systems (Vol. 30).
- Malkin, N., Jain, M., Bengio, E., Sun, C., & Bengio, Y. (2022). Trajectory balance: Improved credit assignment in gflownets. Advances in Neural Information Processing Systems, 35, 5955-5967.
- Murtagh, F. (1991). Multilayer perceptrons for classification and regression. Neurocomputing, 2(5-6), 183-197.
- Scarselli, F., Gori, M., Tsoi, A. C., Hagenbuchner, M., & Monfardini, G. (2008). The graph neural network model. IEEE transactions on neural networks, 20(1), 61-80.
- Schlichtkrull, M., Kipf, T. N., Bloem, P., Van Den Berg, R., Titov, I., & Welling, M. (2018). Modeling relational data with graph convolutional networks. In European semantic web conference (pp. 593-607). Springer.
- Shi, H., Song, W., Zhang, X., Shi, J., Luo, C., Ao, X., ... & Seco, L. A. (2025a). Alphaforge: A framework to mine and dynamically combine formulaic alpha factors. In AAAI-25 (pp. 12524-12532).
- Tang, Z., Chen, Z., Yang, J., Mai, J., Zheng, Y., Wang, K., ... & Lin, L. (2025). Alphaagent: Llm-driven alpha mining with regularized exploration to counteract alpha decay. In Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining (Vol. 2, pp. 2813-2822).
- Xu, F., Yin, Y., Zhang, X., Liu, T., Jiang, S., & Zhang, Z. (2024). Alpha²: Discovering logical formulaic alphas using deep reinforcement learning. arXiv preprint arXiv:2406.16505.
- Yang, X., Liu, W., Zhou, D., Bian, J., & Liu, T. Y. (2020). Qlib: An ai-oriented quantitative investment platform. arXiv preprint arXiv:2009.11189.
- Yao, L., Mao, C., & Luo, Y. (2019). Graph convolutional networks for text classification. In Proceedings of the AAAI conference on artificial intelligence (Vol. 33, pp. 7370-7377).
- Yu, S., Xue, H., Ao, X., Pan, F., He, J., Tu, D., & He, Q. (2023). Generating synergistic formulaic alpha collections via reinforcement learning. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining.
- Zhang, T., Li, Y., Jin, Y., & Li, J. (2020). AutoAlpha: an efficient hierarchical evolutionary algorithm for mining alpha factors in quantitative investment. arXiv preprint arXiv:2002.08245.
- Zhao, J., Zhang, C., Qin, M., & Yang, P. (2024). QuantFactor REINFORCE: Mining steady formulaic alpha factors with variance-bounded REINFORCE. arXiv preprint arXiv:2409.05144.
- Zhu, Z., & Zhu, K. (2025). Alphaqcm: Alpha discovery in finance with distributional reinforcement learning. In Forty-second International Conference on Machine Learning.

---

### 附录

#### 附录A：大型语言模型（LLM）的使用声明

我们声明，在起草本手稿期间使用大型语言模型（LLM）仅限于语言相关的帮助，例如句子润色和语法更正。所有实质性内容均由作者独立撰写，并在基于LLM帮助的任何修改后经过严格审查和验证。本研究不涉及任何其他依赖于大型语言模型的过程。

---

#### 附录B：相关工作的补充背景

##### B.1 Alpha挖掘与组合

**搜索范式**

早期工作强调手动的、假设驱动的公式化alpha构建；自动化搜索后来通过遗传算法（在表达式树上进行突变/交叉）（Chen等，2021；Zhang等，2020；Cui等，2021）和强化学习（在token空间上的顺序决策）（Yu等，2023；Zhu & Zhu，2025；Zhao等，2024；Xu等，2024）得到扩展。此外，还有基于大型语言模型（LLM）的方法（Cao等，2025；Shi等，2025b；Tang等，2025；Li等，2024；Chen，2023；Ren等，2025），使用LLM生成alpha或细化现有alpha。

**组合和多重共线性**

给定alpha库 $\{z_{i,t}^{(k)}\}_{k=1}^K$，线性组合因其透明度而在实践中很普遍：

$$s_{i,t} = \sum_{k=1}^{K} w_k z_{i,t}^{(k)}, \quad w \in \mathbb{R}^K$$

然而，高alpha间相关性会使估计器方差膨胀。正则化和约束可以缓解这一点：

$$\min_w \sum_t \|y_{t+\Delta} - Z_t w\|_2^2 + \lambda_2 \|w\|_2^2 + \lambda_1 \|w\|_1 \quad \text{s.t.} \quad \mathbf{1}^\top w = 1, \|w\|_0 \leq s$$

其中 $Z_t = [z_{\cdot,t}^{(1)}, \ldots, z_{\cdot,t}^{(K)}]$ 堆叠alpha列，可选约束控制周转或暴露。诊断如条件数或方差膨胀因子（VIF）有助于监测共线性。除了静态权重，实践中通常使用滚动或制度条件的重新加权。

##### B.2 图神经网络（GNN）

**消息传递视角**

广泛的GNN类别可以写为：

$$m_{u \to v}^{(\ell)} = \phi_{\text{msg}}^{(\ell)}(h_u^{(\ell)}, h_v^{(\ell)}, e_{uv})$$

$$a_v^{(\ell)} = \square_{u \in \mathcal{N}(v)} m_{u \to v}^{(\ell)}$$

$$h_v^{(\ell+1)} = \phi_{\text{upd}}^{(\ell)}(h_v^{(\ell)}, a_v^{(\ell)})$$

其中 $\square$ 是排列不变的聚合器（求和/平均/最大或注意力）。经典实例包括GCN（Yao等，2019）、GraphSAGE（Hamilton等，2017）、GAT（Veličković等，2017）、GIN（Xu等）、MPNN系列（Gilmer等，2017）以及关系/异质变体（RGCN）（Schlichtkrull等，2018）。

**谱视角（GCN）**

设 $\hat{A} = A + I$，$\hat{D} = \text{diag}(\sum_j \hat{A}_{ij})$。逐层传播为：

$$H^{(\ell+1)} = \sigma(\hat{D}^{-1/2} \hat{A} \hat{D}^{-1/2} H^{(\ell)} W^{(\ell)})$$

可解释为图上的低通滤波器。重复平滑有过度平滑的风险，其中节点嵌入变得难以区分；残差连接、归一化和谨慎的深度可以缓解这一点（Bronstein等，2021）。

**注意力和异质性**

GAT计算邻居上的注意力权重 $\alpha_{uv}$：

$$\alpha_{uv} = \frac{\exp(\text{LeakyReLU}(\mathbf{a}^\top [Wh_u \| Wh_v]))}{\sum_{w \in \mathcal{N}(v)} \exp(\text{LeakyReLU}(\mathbf{a}^\top [Wh_w \| Wh_v]))}$$

$$h_v' = \sigma\left(\sum_{u \in \mathcal{N}(v)} \alpha_{uv} Wh_u\right)$$

R-GCN引入关系特定参数：

$$h_v^{(\ell+1)} = \sigma\left(\sum_{r \in \mathcal{R}} \sum_{u \in \mathcal{N}_r(v)} \frac{1}{c_{v,r}} W_r^{(\ell)} h_u^{(\ell)} + W_0^{(\ell)} h_v^{(\ell)}\right)$$

**表达能力和读出**

GIN将消息传递与Weisfeiler-Lehman测试联系起来，并使用求和聚合MLP在1-WL制度中实现最大判别能力（Xu等）。图级输出使用读出：

$$h_G = \text{READOUT}\{h_v^{(L)}\}_{v \in G}$$

例如，求和/平均/最大。位置或结构编码（例如，拉普拉斯特征向量、距离编码）可以进一步增强全局意识（Li等，2020）。实际训练依赖于采样和分区以实现规模化（Chiang等，2019；Zheng等，2020），OGB基准标准化评估（Hu等，2020）。

**过度平滑和过度压缩**

深层堆叠可能导致过度平滑；基于曲率的重连接、残差连接和归一化层是常见的应对措施。过度压缩——指数级数量的远距离信号压缩到固定大小消息中——可以通过注意力/边权重、图重连接和基于子图的编码器来缓解（Bronstein等，2021）。

##### B.3 生成流网络（GFlowNets）

**目标：与奖励成比例地采样**

给定终端对象集 $\mathcal{X}$ 和非负奖励 $R: \mathcal{X} \to \mathbb{R}_{\geq 0}$，GFlowNets寻求一种策略，使得采样 $x \in \mathcal{X}$ 时：

$$P_\theta(x) \propto R(x), \quad P_\theta(x) = \sum_{\tau \in \mathcal{T}(x)} P_\theta(\tau)$$

其中 $\tau = (s_0 \to \cdots \to x)$ 是状态DAG中的轨迹，$\mathcal{T}(x)$ 是以 $x$ 结束的轨迹集（Bengio等，2021；2023）。

**详细平衡（DB）和轨迹平衡（TB）**

设 $F_\theta(s) > 0$ 表示通过状态 $s$ 的可学习流。DB强制局部守恒：

$$F_\theta(s) P_\theta(s'|s) = F_\theta(s') P_\theta(s|s') \quad \text{对于边} \, s \leftrightarrow s'$$

TB提供了连接前向/后向策略和标量 $Z_\theta$（配分函数）的路径条件：

$$L_{\text{TB}} = \mathbb{E}_\tau\left[\left(\log P_\theta(\tau) + \log Z_\theta - \log R(x)\right)^2\right]$$

最小化时鼓励 $P_\theta(x) \propto R(x)$（Malkin等，2022）。子轨迹平衡（SubTB）将TB推广到部分路径以进行信用分配（Madan等，2023）。

**前向/后向策略和配分函数**

典型参数化因式分解：

$$P_\theta(\tau) = \prod_{t=0}^{T-1} P_\theta(s_{t+1}|s_t)$$

为DB/SubTB学习 $P_\theta(s_t|s_{t+1})$，并将 $Z_\theta$ 视为可学习标量（或函数）估计 $\sum_x R(x)$。估计稳定性可以通过基线、方差减少和正则化来改善。

**模式覆盖 vs. RL/EBM/MCMC**

与在稀疏奖励下通常偏好单一高回报模式的标准RL目标不同，GFlowNets学习覆盖多个模式的分布。与基于能量的模型（EBM）和MCMC相比，GFlowNets通过学习的策略摊销采样，减少了对长链的需求，同时保留了奖励形状的目标（LeCun等，2006；Salimans等，2015；Bengio等，2023）。实证应用涵盖分子设计、程序合成和离散结构生成（Zhang等，2023；Jain等，2022），持续的工作涉及离线训练、重放缓冲区和信用分配（Lahlou等，2023）。

---

#### 附录C：实验细节

##### C.1 指标详细定义

对于所有评估指标，我们提供定义和简要解释。设：

$$\rho_d = \frac{\text{Cov}(\alpha(X_d), y_d)}{\sqrt{\text{Var}(\alpha(X_d)) \text{Var}(y_d)}} \quad \text{(第} d \text{天的横截面相关性)}$$

设 $R_d$ 表示第 $d$ 天从 $\alpha$ 构建的组合收益，$K$ 为每年的周期数（例如，日频率 $K=252$），$r_{f,d}$ 为无风险利率，并且：

$$W_t = \prod_{u \leq t} (1 + R_u) \quad \text{(累积财富)}$$

**1. 信息系数（IC）**

见公式(11)。

**解释：** 因子的横截面预测能力——$\alpha(X_d)$ 与下一期结果 $y_d$ 的对齐程度。使用绝对值隔离幅度而不是符号（多空方向可以翻转）。更高的IC表示更有信息的日期排名，是构建有利可图的多空组合的先决条件。

**2. IC的信息比率（ICIR）**

$$\text{ICIR} = \frac{\mathbb{E}_d[\rho_d]}{\sqrt{\text{Var}_d(\rho_d)}}$$

**解释：** 横截面预测能力的时间序列一致性：平均IC相对于其波动性。在弱依赖性下，ICIR近似于信噪比（类似于 $\mathbb{E}[\rho_d]$ 的t统计量），偏好一致工作而不是偶尔工作的因子。

**3. 排名信息系数（RankIC）**

$$\text{RankIC} = \left|\mathbb{E}_d[\rho_d^{\text{rank}}]\right|$$

$$\rho_d^{\text{rank}} = \frac{\text{Cov}(\text{rank}(\alpha(X_d)), \text{rank}(y_d))}{\sqrt{\text{Var}(\text{rank}(\alpha(X_d))) \text{Var}(\text{rank}(y_d))}}$$

**解释：** IC的Spearman式对应物，评估较高排名的信号是否对应于较高排名的结果。RankIC对异常值和 $\alpha$ 的单调变换具有鲁棒性，与基于排名的组合构建一致。

**4. RankIC的信息比率（RankICIR）**

$$\text{RankICIR} = \frac{\mathbb{E}_d[\rho_d^{\text{rank}}]}{\sqrt{\text{Var}_d(\rho_d^{\text{rank}})}}$$

**解释：** 基于排名的预测能力的时间序列稳定性，优先考虑其横截面排序在时间上保持可靠的因子。

**5. 年化收益（AR）**

$$\text{AR} = K \cdot \mathbb{E}_d[R_d]$$

**解释：** 由 $\alpha$ 诱导的组合规则产生的经济价值。当复利重要时，通过 $W_t$ 的几何年化是首选。

**6. 最大回撤（MDD）**

$$\text{MDD} = -\max_t \left(1 - \frac{W_t}{\max_{u \leq t} W_u}\right)$$

**解释：** 财富过程的最坏峰到谷损失；仅方差无法捕获的轨迹和尾部风险指标。它对杠杆、风险限制和投资者体验至关重要。

**7. 夏普比率（SR）**（年化，超过无风险）

$$\text{SR} = \frac{\sqrt{K} \, \mathbb{E}_d[R_d - r_{f,d}]}{\sqrt{\text{Var}_d(R_d - r_{f,d})}}$$

**解释：** $\alpha$ 诱导组合的每单位波动性的风险调整收益，使跨方法、领域和再平衡频率的公平比较成为可能。

**报告约定**

(i) 我们报告绝对值的IC/RankIC（参见公式11、29），因为因子符号直到反转都是任意的。

(ii) 对于SR，我们使用超额收益 $R_d - r_{f,d}$；为了确保公平比较同时简化过程，我们为可比性设置 $r_{f,d}=0$ 并明确说明此选择。

(iii) 由于沪深300/500指数和标普500之间的规则不同，在沪深300/500上回测时，我们每个交易日购买排名前20%的股票，并在20天后卖出（仅多头头寸）；对于标普500，我们每个交易日购买排名前10%的股票并在20天后卖出，同时卖空排名后10%的股票并在20天后回购（多空组合）。

##### C.2 超参数设置

AlphaSAGE的超参数设置列在表3中。

**表3：AlphaSAGE的超参数设置**

| 名称 | 描述 | 值 |
|------|------|-----|
| Max Length | $s_t$ 中的最大token数 | 20 |
| Hidden Dim | 隐藏状态的维度 | 128 |
| Encoder Layer | RGCN编码器中的层数 | 2 |
| Entropy Coef | $L_{\text{ENT}}$ 的权重 | 0.01 |
| Learning Rate | 优化 $\theta$ 的学习率 | 0.0001 |
| SA Weight | $R_{\text{SA}}$ 的权重 | 1.0 |
| NOV Weight | $R_{\text{NOV}}$ 的权重 | 0.3 |
| Pool Capacity | alpha池中的最大alpha数 | 50 |
| Episodes | 轨迹采样实例数 | 10000/20000³ |

³ 取决于数据集

##### C.3 基线方法详细说明

我们选择了七种方法作为基线：

**1. MLP**（Murtagh，1991）

将表格特征映射到收益目标的前馈神经网络，捕获非线性交互。它是一个强大的通用基线，但如果没有仔细的正则化可能会过拟合，并提供有限的可解释性。

**2. LightGBM**（Ke等，2017）

具有基于直方图的分裂和叶向生长的梯度提升决策树学习器，非常适合大型、稀疏或异质金融特征。它训练快速并自然处理缺失值，尽管叶向生长可能会在小样本上过拟合而没有约束。

**3. XGBoost**（Chen & Guestrin，2016）

使用二阶信息、收缩、列子采样和显式正则化优化的提升树。在表格alpha特征上可靠，但集成仍然难以在结构上解释，并且可能对标签泄漏或分布偏移敏感。

**4. GP**（Chen等，2021）

遗传编程通过突变和交叉进化表达式树执行符号回归，产生人类可读的公式。它探索大搜索空间，但容易膨胀，并且在稀疏、延迟的奖励下可能收敛缓慢。

**5. AlphaGen**（Yu等，2023）

提出通过直接优化下游组合模型的性能来挖掘协同的公式化alpha集。使用强化学习探索表达式搜索空间，将组合/组合器性能的改进分配为RL收益，因此生成器优先发现协同工作的alpha。

**6. AlphaQCM**（Zhu & Zhu，2025）

将协同alpha发现框架化为非平稳、奖励稀疏的MDP，并采用分布式RL方法。学习Q函数和分位数，然后应用分位条件矩方法获得无偏方差估计；学习的价值和方差共同指导非平稳性下的探索，提高了大领域上的搜索效率。

**7. AlphaForge**（Shi等，2025a）

引入了一个两阶段框架，将因子提议的生成-预测神经模块（鼓励广泛、多样化的探索）与动态组合阶段耦合。组合器根据最近的性能选择并随时间调整权重，解决固定权重集成的不一致性和刚性，并在实证测试中产生更强的组合结果。

---

#### 附录D：实现细节

##### D.1 伪代码

AlphaSAGE（挖掘框架核心）的伪代码显示在算法1中。代码可在 https://github.com/BerkinChen/AlphaSAGE 获得。

**算法1：AlphaSAGE**

```
输入：股票特征 X，股票趋势标签 y，动作集 A
输出：最终alpha池 F

1  初始化：GFN参数 θ；概率缓冲区 B_prob ← ∅；嵌入缓冲区 B_emb ← ∅；
           alpha池 F ← ∅；

2  for 步骤 t = 1, 2, ..., T_max do
3      解析当前状态 s_t → ast_t；
4      计算状态嵌入 e_t ← f_GNN(ast_t);  // 公式(7)
5      输出动作分布 π_θ(·|ast_t)；附加到 B_prob；
6      if rand() ≥ p_es(s_t) then
7          a_t ← SEP;
8      else
9          从 π_θ(·|ast_t) 采样或选择 a_t ∈ A；
10     if a_t = SEP then
11         构建表达式 α ← BuildExpr(s_t);
12         计算alpha z ← ComputeAlpha(α, X);
13         计算相关性奖励 R_IC ← IC(z, y);  // 公式(11)
14         计算相对池成员的新颖性 R_NOV ← Novelty(z, F);  // 公式(12)
15         在终端嵌入 e_t 上对池嵌入运行KNN：
            N ← KNN(e_t, Emb(F), k);
16         构建距离-权重矩阵 W ← Dist2Weight(N) 和性能相似度
            sim ← PerfSim(s, N, W);
17         SA奖励 R_SA ← SAReward(sim);  // 公式(10)
18         总奖励 R ← Combine(R_IC, R_NOV, R_SA, t);  // 公式(13)
19         if PassThreshold(R) then
20             F ← F ∪ {α};
21             将 e_t 附加到 B_emb；
22         轨迹平衡损失 L_TB ← TrajectoryBalance(B_prob, R);  // 公式(5)
23         熵正则化器 L_ent ← EntropyReg(B_prob); 清空 B_prob;  // 公式(14)
24         总损失 L_final ← L_TB + λ_ent L_ent;  // 公式(15)
25         更新 θ ← θ - η∇_θ L_final;
26         重置 S_{t+1} ← InitState(); 清空 B_prob;
27     else
28         状态转换 S_{t+1} ← Transition(S_t, a_t);

29 return F;
```

##### D.2 RGCN的关系类型

为了表示不同算子和特征之间的组合，我们定义了以下关系：

① 一元算子与操作数
② 可交换算子与操作数
③ 不可交换算子与左操作数
④ 不可交换算子与右操作数
⑤ 滚动算子与特征操作数
⑥ 滚动算子与时间操作数

##### D.3 特征和算子

alpha挖掘期间可用的所有算子和特征列在表4中。

**表4：原始特征和算子**

F：基础市场特征；U/B：一元/二元算子；CS：横截面操作（日内跨资产）；TS：时间序列操作（滚动窗口）。回溯长度 $d$ 表示过去 $d$ 个交易日，$\epsilon$ 仅用于数值稳定性。

| 名称 | 类型 | 描述 |
|------|------|------|
| **基础特征** | | |
| Open | F | 开盘价 |
| Close | F | 收盘价 |
| High | F | 日最高价 |
| Low | F | 日最低价 |
| Vwap | F | 日平均价格，按每个价格的交易量加权 |
| Volume | F | 交易量（股数） |
| **一元算子** | | |
| Abs | U | 输入的绝对值 |
| Slog1p | U | 带符号的对数变换：输入的符号乘以（1加绝对值）的对数 |
| Inv | U | 输入的倒数；添加 $\epsilon$ 以避免除以零 |
| Sign | U | 输入的符号，返回 -1、0 或 1 |
| Log | U | 输入的自然对数；添加 $\epsilon$ 以确保数值稳定性 |
| Rank | U-CS | 一天内的横截面排名归一化，映射到范围 [0, 1] |
| **二元算子** | | |
| Add | B | 两个输入的逐元素加法 |
| Sub | B | 逐元素减法：第一个减去第二个 |
| Mul | B | 逐元素乘法 |
| Div | B | 逐元素除法；在分母上添加小常数以确保稳定性 |
| Pow | B | 逐元素幂：将第一个输入提升到第二个输入的幂 |
| Greater | B | 逐元素比较：如果第一个输入大于第二个则为1，否则为0 |
| Less | B | 逐元素比较：如果第一个输入小于第二个则为1，否则为0 |
| **时间序列一元算子** | | |
| Ref | U-TS | 滞后算子：$d$ 天前的值 |
| TsMean | U-TS | 过去 $d$ 天的滚动均值 |
| TsSum | U-TS | 过去 $d$ 天的滚动求和 |
| TsStd | U-TS | 过去 $d$ 天的滚动标准差 |
| TsIr | U-TS | 过去 $d$ 天的滚动信息比率 |
| TsMinMaxDiff | U-TS | 过去 $d$ 天的滚动范围（滚动最大值减滚动最小值） |
| TsMaxDiff | U-TS | 当前值减去过去 $d$ 天的滚动最大值 |
| TsMinDiff | U-TS | 当前值减去过去 $d$ 天的滚动最小值 |
| TsVar | U-TS | 过去 $d$ 天的滚动方差 |
| TsSkew | U-TS | 过去 $d$ 天的滚动偏度 |
| TsKurt | U-TS | 过去 $d$ 天的滚动峰度 |
| TsMax | U-TS | 过去 $d$ 天的滚动最大值 |
| TsMin | U-TS | 过去 $d$ 天的滚动最小值 |
| TsMed | U-TS | 过去 $d$ 天的滚动中位数 |
| TsMad | U-TS | 过去 $d$ 天的滚动中位数绝对偏差 |
| TsRank | U-TS | 当前值在过去 $d$ 天内的滚动排名，映射到 [0, 1] |
| TsDelta | U-TS | $d$ 天的变化：当前值减去 $d$ 天前的值 |
| TsDiv | U-TS | $d$ 天的比率：当前值除以 $d$ 天前的值 |
| TsPctChange | U-TS | 过去 $d$ 天的百分比变化 |
| TsWMA | U-TS | 过去 $d$ 天的线性衰减加权移动平均 |
| TsEMA | U-TS | 过去 $d$ 天衰减的指数移动平均 |
| **时间序列二元算子** | | |
| TsCov | B-TS | 过去 $d$ 天两个输入之间的滚动协方差 |
| TsCorr | B-TS | 过去 $d$ 天两个输入之间的滚动Pearson相关系数 |

---

#### 附录E：数学证明

**命题E.1（Alpha多样性稳定估计和预测）**

设 $F = [\alpha_1, \ldots, \alpha_N] \in \mathbb{R}^{T \times N}$ 收集 $N$ 个标准化alpha（每列均值为0，方差为1），设 $y \in \mathbb{R}^T$ 为目标收益。定义：

$$\Sigma = \frac{1}{T} F^\top F \in \mathbb{R}^{N \times N}, \quad g = \frac{1}{T} F^\top y \in \mathbb{R}^N$$

OLS估计器为 $\hat{\beta} = \Sigma^{-1} g$。假设 $\epsilon = y - F\beta^*$ 满足 $\mathbb{E}[\epsilon] = 0$ 和 $\text{Var}(\epsilon) = \sigma^2 I_T$。那么：

**1. 估计器方差分解**

写出特征分解 $\Sigma = Q\Lambda Q^\top$，特征值 $1 \geq \lambda_1 \geq \cdots \geq \lambda_N > 0$，我们有：

$$\text{Var}(\hat{\beta}) = \frac{\sigma^2}{T} \Sigma^{-1} \Rightarrow \text{tr}(\text{Var}(\hat{\beta})) = \frac{\sigma^2}{T} \sum_{i=1}^{N} \frac{1}{\lambda_i}$$

因此，随着成对相关性增加，谱变得更加病态（小 $\lambda_{\min}$），总估计方差膨胀。

**2. 预测风险放大**

样本内预测方差满足：

$$\mathbb{E}[\|F(\hat{\beta} - \beta^*)\|_2^2] = \text{tr}(F \text{Var}(\hat{\beta}) F^\top) = \frac{\sigma^2}{T} \text{tr}(F\Sigma^{-1}F^\top) = \sigma^2 N$$

但对于具有相同二阶矩的新设计，样本外风险等于：

$$R_{\text{pred}} = \sigma^2 + \mathbb{E}[(\alpha^\top(\hat{\beta} - \beta^*))^2] = \sigma^2\left(1 + \frac{N}{T}\right)$$

而跨坐标的不确定性分配由 $\Sigma^{-1}$ 控制：更高的多重共线性（更小的 $\lambda_{\min}$）产生更大的 $\hat{\beta}$ 坐标分散，因此可解释性更差。

**3. 对扰动的敏感性**

对于扰动 $(\Delta\Sigma, \Delta g)$，线性系统 $\Sigma\hat{\beta} = g$ 服从经典界限：

$$\frac{\|\Delta\hat{\beta}\|_2}{\|\hat{\beta}\|_2} \lesssim \kappa_2(\Sigma)\left(\frac{\|\Delta g\|_2}{\|g\|_2} + \frac{\|\Delta\Sigma\|_2}{\|\Sigma\|_2}\right)$$

其中 $\kappa_2(\Sigma) = \|\Sigma\|_2 \|\Sigma^{-1}\|_2 = \lambda_{\max}/\lambda_{\min}$。因此，近共线性（大 $\kappa_2$）使 $\hat{\beta}$ 在小数据噪声或分布漂移下高度不稳定。

**4. 双alpha闭式形式**

对于两个相关性为 $\rho$ 的标准化alpha：

$$\Sigma = \begin{pmatrix} 1 & \rho \\ \rho & 1 \end{pmatrix}, \quad \Sigma^{-1} = \frac{1}{1-\rho^2} \begin{pmatrix} 1 & -\rho \\ -\rho & 1 \end{pmatrix}$$

因此：

$$\text{Var}(\hat{\beta}) = \frac{\sigma^2}{T(1-\rho^2)} \begin{pmatrix} 1 & -\rho \\ -\rho & 1 \end{pmatrix}$$

$$\kappa_2(\Sigma) = \frac{1+\rho}{1-\rho}$$

当 $\rho \to 1$ 时，方差和条件数都会爆炸。

**5. 等相关族**

如果 $\Sigma$ 具有对角线外的等相关 $\rho$，则：

$$\lambda_1 = 1 + (N-1)\rho, \quad \lambda_2 = \cdots = \lambda_N = 1 - \rho$$

因此：

$$\text{tr}(\text{Var}(\hat{\beta})) = \frac{\sigma^2}{T}\left(\frac{1}{1+(N-1)\rho} + \frac{N-1}{1-\rho}\right)$$

$$\kappa_2(\Sigma) = \frac{1+(N-1)\rho}{1-\rho}$$

即使是适度的 $\rho > 0$ 也会通过 $(N-1)/(1-\rho)$ 项导致线性于 $N$ 的方差膨胀；促进多样性（较小的 $\rho$）会急剧减少这种膨胀。

**证明**

(1) 由于 $\hat{\beta} = (F^\top F)^{-1} F^\top y = \Sigma^{-1} g$ 和 $y = F\beta^* + \epsilon$，其中 $\text{Var}(\epsilon) = \sigma^2 I_T$，我们有：

$$\text{Var}(\hat{\beta}) = \Sigma^{-1}\left(\frac{1}{T^2} F^\top \text{Var}(y) F\right)\Sigma^{-1} = \Sigma^{-1}\left(\frac{\sigma^2}{T^2} F^\top F\right)\Sigma^{-1} = \frac{\sigma^2}{T}\Sigma^{-1}$$

使用 $\Sigma = Q\Lambda Q^\top$ 产生 $\text{tr}(\text{Var}(\hat{\beta})) = \frac{\sigma^2}{T} \sum_i \lambda_i^{-1}$。

(2) 对于样本内方差：

$$\mathbb{E}[\|F(\hat{\beta} - \beta^*)\|_2^2] = \text{tr}(F \text{Var}(\hat{\beta}) F^\top) = \frac{\sigma^2}{T} \text{tr}(F\Sigma^{-1}F^\top)$$

由于 $F\Sigma^{-1}F^\top$ 和 $\Sigma\Sigma^{-1}$ 具有相同的迹（$\text{tr}(AB) = \text{tr}(BA)$），这等于 $\sigma^2 \text{tr}(I_N) = \sigma^2 N$。对于具有相同二阶矩 $\mathbb{E}[\tilde{\alpha}\tilde{\alpha}^\top] = \Sigma$ 的新抽取 $\tilde{\alpha}$，添加的泛化方差为 $\frac{\sigma^2}{T} \text{tr}(\Sigma\Sigma^{-1}) = \frac{\sigma^2 N}{T}$，给出 $R_{\text{pred}} = \sigma^2(1 + N/T)$；然而，这种不确定性在坐标上的分布由 $\Sigma^{-1}$ 控制，随着病态而恶化，损害了各个 $\hat{\beta}_i$ 的可解释性。

(3) 所述扰动界限遵循标准线性系统敏感性：对于 $\Sigma\hat{\beta} = g$，一阶分析（或Bauer-Fike型论证）给出 $\|\Delta\hat{\beta}\|_2 \lesssim \|\Sigma^{-1}\|_2(\|\Delta g\|_2 + \|\Delta\Sigma\|_2\|\hat{\beta}\|_2)$；通过 $\|\hat{\beta}\|_2$ 归一化并注意 $\|\Sigma^{-1}\|_2 \|\Sigma\|_2 = \kappa_2(\Sigma)$ 产生该主张。

(4)–(5) 双alpha和等相关计算遵循直接反转和已知特征结构：对于等相关，全1向量是具有特征值 $1 + (N-1)\rho$ 的顶部特征向量，正交补空间具有特征值 $1 - \rho$。将这些代入部分(1)给出迹公式和条件数。

总的来说，(1)–(5) 表明，减少对角线外相关性增加了 $\Sigma$ 的特征值，减少了 $\kappa_2(\Sigma)$，缩小了 $\text{Var}(\hat{\beta})$，并改善了稳定性和可解释性——正式证实了对多样化、弱相关alpha的需求。

**推论E.2（正则化作为多样性的代理）**

对于惩罚为 $\lambda > 0$ 的岭回归，$\hat{\beta}_\lambda = (\Sigma + \lambda I)^{-1} g$ 和：

$$\text{Var}(\hat{\beta}_\lambda) = \frac{\sigma^2}{T}(\Sigma + \lambda I)^{-1} \Rightarrow \text{tr}(\text{Var}(\hat{\beta}_\lambda)) = \frac{\sigma^2}{T} \sum_{i=1}^{N} \frac{1}{\lambda_i + \lambda}$$

增加多样性（提高 $\lambda_i$）或增加 $\lambda$ 都会减少方差；显式多样性控制直接针对谱，通常在没有岭回归固有的收缩偏差的情况下实现更低的方差。

---

#### 附录F：附加结果

##### F.1 回测结果

![图5：中证500累积收益](https://arxiv.org/html/2509.25055v2/x5.png)

**图5：中证500（2022-2024）的累积收益。** AlphaSAGE（我们的方法）、所有基线和中证500指数基准之间的比较。

图5显示，在中证500（2022-2024）上，AlphaSAGE提供了最强的期末财富，并在大部分期限内保持明显领先。它在2023年中期经历了更平滑的回撤，从2024年末的压力中更早恢复，并保留了更多的后续反弹；所有基线都落后，而中证500指数在整个期间明显落后。

![图6：标普500累积收益](https://arxiv.org/html/2509.25055v2/x6.png)

**图6：标普500（2018-2020）的累积收益。** AlphaSAGE（我们的方法）、所有基线和标普500指数基准之间的比较。

图6显示，在标普500（2018-2021）上，AlphaSAGE在平静期接近顶部，然后在2020年回撤后恢复更快并复合更高，以最佳累积收益完成。几个基线（例如，AlphaForge）早期有竞争力，但未能匹配后期加速；市场指数到最后仍低于AlphaSAGE。

##### F.2 参数分析

本附录报告了两个实际旋钮：训练步骤和候选池大小。我们跟踪相关性指标（IC/RIC、ICIR/RICIR）和组合指标（AR、MDD、SR）。

**训练步骤**

![图7：学习动态vs.训练步骤](https://arxiv.org/html/2509.25055v2/x7.png)

**图7：学习动态vs.训练步骤。** GFlowNets（GFN）在IC/RIC和ICIR/RICIR方面更早地实现更高的平台期，并且波动性比PPO更小。

如图7所示，在alpha挖掘设置中，**GFlowNets比PPO收敛更快，训练效率更高**。IC/RIC和ICIR/RICIR在早期迭代中急剧上升并达到较高的稳定平台期，方差较低；PPO改进更慢，并且在整个过程中表现出较大的振荡。

**候选池大小**

![图8：候选池大小的影响](https://arxiv.org/html/2509.25055v2/x8.png)

**图8：候选池大小的影响。** 指标在小到中等池大小时快速增加，然后稳定，表明超过适度池后的递减回报。

图8显示，**增加因子池会产生快速收益，然后饱和**。所有相关性指标（IC/RIC、ICIR/RICIR）和组合指标（AR、SR）在从非常小到中等池大小移动时显著改善，然后平稳进入广泛的平台期；MDD单调改善，没有不稳定性。

---

**论文翻译完成**

## 英文原文

## 板块轮动的在线集成学习：一个无梯度框架

**作者**：Jiaju Miao, Paweł Polak

### 摘要

我们提出了一种无梯度在线集成学习算法，该算法根据近期预测性能（通过样本外 $R^2$ 衡量）动态组合来自异构机器学习模型集合的预测。该集成方法与模型无关，不需要梯度访问，专为非平稳环境下的序列预测而设计。它自适应地重新加权16个组成模型：三个线性基准模型——普通最小二乘法（OLS）、主成分回归（PCR）和LASSO——以及13个非线性机器学习模型，包括随机森林、梯度提升回归树和前馈神经网络层次结构（NN1–NN12）。

我们将此框架应用于板块轮动问题，使用通过聚合公司特定特征得出的板块级特征。从经验上看，我们发现板块级收益比个股收益更具可预测性和稳定性，使其非常适合横截面预测。为了利用这种结构，我们的算法构建了板块特定的集成，以滚动窗口方式根据预测准确性为组成模型分配自适应权重。

我们的关键理论贡献是直接用已实现的样本外 $R^2$ 来界定在线预测遗憾，这是一个标准的经验性能指标，在这里作为集成过程中的损失函数。这提供了一个新颖且可解释的保证：集成在预测能力方面几乎与事后最佳模型表现一样好。

实证结果表明，该集成在预测准确性和经济价值方面始终优于单个模型、等权重组合和传统的离线集成方法。当用于构建板块轮动投资组合时，它在风险调整收益方面实现了显著改善，在宏观经济制度中保持稳健性，并在包括COVID-19危机在内的金融压力时期展现出韧性。

**关键词**：模型集成；机器学习；乘法权重更新方法；在线学习；遗憾最小化；板块轮动

---

### 1 引言

机器学习（ML）因其捕捉非线性依赖关系、扩展到高维数据和自动化预测的能力，已成为量化金融的重要组成部分。在资产定价中，ML方法从公司特征中提取预测信号，通常优于CAPM等经典模型。然而，单个ML模型在非平稳环境中可能不稳定，或者当纯粹针对样本内准确性进行优化而没有足够的正则化时可能不稳定。这激发了集成方法的发展，集成方法通过组合模型来减少方差、增强泛化能力并利用模型多样性。

基础模型之间的多样性已成为集成成功的关键决定因素。包括M5挑战赛在内的预测竞赛表明，异构集成始终优于单一模型。诸如AdaNet和Microsoft Azure AutoML等行业系统同样整合了来自不同黑盒模型的预测。

我们提出了一种针对金融时间序列预测量身定制的无梯度在线集成算法。基于乘法权重更新方法（MWUM），它根据最近的预测性能动态更新模型权重，无需重新训练或访问内部模型细节。这使得它适合从异构来源（独立管理者、团队或组织单元）聚合预测，同时保持机密性并降低集成复杂性，非常适合去中心化或隐私保护基础设施，如微预测网络。

该方法采用平衡利用（奖励准确性）和探索（促进多样性）的增益函数，适应结构变化和非平稳性。增益通过样本外性能 $R^2_{oos}$ 定义，我们推导了概率遗憾界限，表明累积预测误差保持接近事后最佳模型的误差。

从经验上看，我们在板块级收益预测中测试了该方法。与依赖宏观指标的传统板块轮动策略不同，我们使用概率PCA聚合公司级特征，并将其输入到不同的ML模型中——线性、基于树和深度网络——在线集成组合这些模型的输出。这种聚合增强了预测信噪比。

板块轮动既具有经济相关性又具有实践相关性。它根据预期表现在行业之间重新配置资本，捕捉增长、情绪和政策的周期性变化。板块级收益表现出比公司级收益更强的持续性和更低的特异性噪声，反映了对宏观经济因素的系统性敞口。这些特性使板块轮动成为ETF、主题基金和战术配置授权等投资工具的核心。

我们的实证结果表明，在线集成比单个模型、简单平均或离线集成（如堆叠回归）实现了更高的样本外 $R^2_{oos}$。由此产生的板块轮动策略相对于基准因子模型提供了显著的阿尔法收益，在子样本和制度中保持稳健，即使在考虑交易成本后也表现良好。

总体而言，本研究通过引入一个理论上有根据的、实用的集成框架，为基于ML的资产定价研究做出了贡献。它提供可解释的性能归因，适应不断变化的预测环境，并为机构资产管理有效扩展。

---

### 2 建模板块收益

我们通过标准行业分类（SIC）代码的前两位数字将资产组织成板块。设 $r_{i,t+1}$ 表示板块 $i$ 从时间 $t$ 到 $t+1$ 的超额收益，其中 $i = 1, \ldots, N$，$t = 1, \ldots, T$。我们计算两种板块级收益指标：(i) 等权重平均，和 (ii) 市值加权平均：

$$
r_{i,t+1} = \begin{cases}
\frac{1}{n_i} \sum_{j=1}^{n_i} r_{i,t+1}^j, & \text{(等权重)} \\
\frac{\sum_{j=1}^{n_i} c_{i,t}^j r_{i,t+1}^j}{\sum_{j=1}^{n_i} c_{i,t}^j}, & \text{(市值加权)}
\end{cases}
\tag{1}
$$

这里 $r_{i,t+1}^j$ 是板块 $i$ 中股票 $j$ 的收益，$c_{i,t}^j$ 是其在时间 $t$ 的市值，$n_i$ 是板块 $i$ 中的公司数量。

我们为板块收益假设以下加法误差模型：

$$
r_{i,t+1} = E_t(r_{i,t+1}) + \epsilon_{i,t+1}, \quad E_t(r_{i,t+1}) = g(z_{i,t})
\tag{2}
$$

其中 $z_{i,t} \in \mathbb{R}^P$ 是板块级预测变量的向量，$g(\cdot)$ 是为每个板块单独估计的（可能非线性的）映射。

板块级模型在宏观经济和公司级建模之间提供了有用的平衡。它保留了公司基本面的横截面结构，同时平均掉特异性噪声，从而产生更稳定和可解释的总体行为预测因子。板块聚合反映了面临类似需求、技术和监管力量的公司的协调响应，并自然地与商业周期动态保持一致。实证研究表明，使用滞后的跨行业信号，行业投资组合显示出可预测性，支持板块级建模桥接微观和宏观收益变化来源的观点。

我们选择聚合公司级特征而不是仅仅依赖宏观经济变量，原因如下。首先，宏观指标发布频率低且存在报告滞后和修正，这限制了它们对短期预测或高频投资组合配置的有用性。相比之下，公司会计和市场数据更及时，并且通常包含前瞻性预期，使聚合信号对变化的基本面更具响应性。

其次，公司级指标——如估值比率、盈利能力指标或投资行为——通常比宏观聚合更快地适应经济或政策制度的变化，后者根据定义涉及延迟和平滑。因此，这些信号的板块级聚合可以作为周期性转折点的领先指标。

第三，聚合过滤掉特异性噪声，同时保留板块内公司共同的系统性变化——如监管转变、供应链重组或板块技术变革。这种过滤稳定了预测信号并降低了过拟合风险，产生的输入结合了微观数据的响应性和更多聚合指标的稳健性——这些特性非常适合针对板块轮动和收益预测的机器学习模型。

为了形成 $z_{i,t}$，我们从大约9,000家公司收集的94个公司级特征开始，跨越60个板块。直接包含所有原始公司级变量将为每个板块产生约14,100个预测变量，考虑到样本量和过拟合风险，这是不可行的。因此，我们对每个特征-板块滚动窗口分别应用概率主成分分析（PPCA）。PPCA通过将其嵌入到潜在变量生成模型中并通过期望最大化算法进行估计来扩展经典PCA，使其能够仔细处理缺失数据。保留每个特征的第一主成分以形成向量 $z_{i,t}$。重要的是，我们在实证测试中发现，包含超过第一个PC通常会降低预测性能，可能是由于过拟合和噪声放大。我们采用这种简约表示——每个特征一个PC——以稳定预测变量空间并将我们的方法论重点放在集成学习架构上，这构成了本工作的主要贡献。

#### PPCA预处理过程算法

**参数说明**：这里 $\tau$ 是滚动窗口的数量，$N$ 是板块数量，$K$ 是公司级特征数量，$n_t$ 是第 $t$ 个滚动窗口中的时间点集合（基数为 $|n_t|$），$n_i$ 是板块 $i$ 中的公司数量。在每个 $(i, t, k)$，PPCA应用于 $|n_t| \times n_i$ 矩阵 $X_{i,t}^{(k)}$，该矩阵包含跨公司和时间的特征-$k$ 值。提取第一主成分 $f_{i,t}^{(k)}$，生成的板块级预测变量向量为 $z_{i,t} = (f_{i,t}^{(1)}, \ldots, f_{i,t}^{(K)})$。

```
1: for t = 1 to τ, and i = 1 to N do
2:   for k = 1 to K do
3:     对矩阵 X_{i,t}^{(k)} = [x_{i,n}^{j(k)}]_{n∈n_t, j=1,...,n_i} 应用PPCA
       维度为 |n_t| × n_i
4:     提取第一主成分（PC1）: f_{i,t}^{(k)}
5:   end for
6:   形成板块级预测变量向量 z_{i,t} = [f_{i,t}^{(1)}, ..., f_{i,t}^{(K)}] ∈ ℝ^K
7: end for
8: return {z_{i,t}}
```

我们构建了16个预测模型的集成，基于板块级特征 $z_{i,t} \in \mathbb{R}^K$ 预测板块级超额收益 $r_{i,t+1}$。模型类别包括三个线性基准：普通最小二乘法（OLS）、主成分回归（PCR）和最小绝对收缩和选择算子（LASSO）。OLS模型假设线性条件均值 $g(z_{i,t}; \theta) = z_{i,t}^{\top}\theta$ 并通过最小化残差平方和估计 $\hat{\theta}$。PCR在拟合线性模型之前使用主成分分析将 $z_{i,t}$ 投影到低维空间。LASSO用 $\ell_1$ 惩罚项增强OLS目标。即，$L(\theta; \lambda) = \frac{1}{T}\sum_{t=1}^T (r_{i,t+1} - z_{i,t}^{\top}\theta)^2 + \lambda \sum_{j=1}^K |\theta_j|$，这在 $\theta$ 中引入稀疏性并提高高维设置中的稳健性。

其余13个模型是非线性机器学习方法。我们包括两种基于树的算法：随机森林（RF），它对在bootstrap样本上训练的去相关决策树的集成进行平均预测；以及梯度提升回归树（GBRT），它顺序拟合加法树以最小化平方损失，$\hat{f}(z_{i,t}) = \sum_{b=1}^B \lambda \hat{f}^{(b)}(z_{i,t})$，其中 $\lambda > 0$ 是收缩参数。其余模型是深度递增的前馈神经网络，表示为NN1到NN12，其中NNk包含k个具有ReLU激活函数的隐藏层：$\text{ReLU}(x) = \max(0, x)$。

最终预测计算为 $g(z_{i,t}; w) = x^{(L-1)\top}w^{(L-1)}$，其中 $x^{(L-1)}$ 是最后一个隐藏层的输出，$w^{(L-1)}$ 是相应的权重。

为了评估样本外预测性能，我们为每个板块 $i$ 在 $\tau$ 个滚动窗口上计算 $R^2_{oos}$ 统计量：

$$
R_{oos}^2(\tau) = 1 - \frac{\sum_{t=1}^{\tau}(r_{i,t} - \hat{r}_{i,t})^2}{\sum_{t=1}^{\tau} r_{i,t}^2}
\tag{3}
$$

其中 $\hat{r}_{i,t}$ 是模型的预测。遵循现有研究，分母省略去均值以避免使用有噪声的样本均值。

由于我们预测板块收益而不是个股，我们的模型促进板块级资本配置而不是资产级优化。对于投资组合构建，我们根据预测选择表现最佳的板块，并按照(1)式为成分股票分配权重。这种方法保留了板块投资组合的结构，并实现了在多样化和预测信号强度之间取得平衡的可行策略。这些投资组合收益用于第4节中板块轮动策略的评估。

---

### 3 性能驱动的模型集成

机器学习模型的预测准确性在不同板块和时间段之间表现出显著差异。在特定时期内某一板块表现不佳的模型可能在不同的背景或制度下优于其他模型。这种异质性激发了使用集成方法来聚合预测。最直接的方法是等权重平均，它为所有模型分配统一权重，而不考虑它们的历史表现。我们在实证分析中采用这种朴素集成作为基准。

设 $\hat{r}_{i,t}^{(l)}$ 表示时间 $t$ 模型 $l$ 对板块 $i$ 的预测，其中 $l = 1, \ldots, L$。集成预测定义为 $\tilde{r}_{i,t} = [\hat{r}_{i,t}^{(1)}, \ldots, \hat{r}_{i,t}^{(L)}]^{\top} p^{(t)}$，其中 $p^{(t)} \in \mathbb{R}_+^L$ 是满足 $\mathbf{1}_L^{\top} p^{(t)} = 1$ 的权重向量。更明智的替代方案是通过求解最大化样本外 $R^2$ 的约束回归来离线计算最优固定权重：

$$
\hat{p}^* = \arg\max_{p \in \mathbb{R}_+^L, \mathbf{1}_L^{\top}p=1} \left\{ 1 - \frac{\frac{1}{\tau}\sum_{t=1}^{\tau}(r_t - \hat{r}_t^{\top}p)^2}{\frac{1}{\tau}\sum_{t=1}^{\tau} r_t^2} \right\}
\tag{4}
$$

这个二次规划有一个闭式解，类似于堆叠回归。

#### 引理1

在标准线性回归假设下，(4)的解为：

$$
\hat{p}^* = \hat{p}_{OLS} - (\hat{R}^{\top}\hat{R})^{-1}\mathbf{1}_L \cdot \frac{\mathbf{1}_L^{\top}\hat{p}_{OLS} - 1}{\mathbf{1}_L^{\top}(\hat{R}^{\top}\hat{R})^{-1}\mathbf{1}_L}
\tag{5}
$$

其中 $\hat{p}_{OLS} = (\hat{R}^{\top}\hat{R})^{-1}\hat{R}^{\top}r$，$\hat{R} = [\hat{r}_1^{\top}, \ldots, \hat{r}_{\tau}^{\top}]^{\top}$，$r = [r_1, \ldots, r_{\tau}]^{\top}$。

**证明**：(4)中的目标函数是二次的，等式约束是线性的。因此，它是一个具有唯一最小化器的凸问题。为了确定它，我们写拉格朗日量：

$$
L(p, \lambda) = \frac{1}{\tau}\sum_{t=1}^{\tau}(r_t - \hat{r}_t^{\top}p)^2 - 2\lambda(\mathbf{1}_L^{\top}p - 1)
$$

其中 $\hat{r}_t \in \mathbb{R}^L$ 表示时间 $t$ 的 $L$ 个模型预测向量。

取一阶条件并以矩阵形式写出，得到 $L+1$ 个方程的系统：

$$
\begin{bmatrix}
\hat{R}^{\top}\hat{R} & \mathbf{1}_L \\
\mathbf{1}_L^{\top} & 0
\end{bmatrix}
\begin{bmatrix}
\hat{p}^* \\
\lambda
\end{bmatrix}
=
\begin{bmatrix}
\hat{R}^{\top}r \\
1
\end{bmatrix}
$$

其中 $\hat{R} = [\hat{r}_1^{\top}, \ldots, \hat{r}_{\tau}^{\top}]^{\top} \in \mathbb{R}^{\tau \times L}$ 是预测收益矩阵，$r = [r_1, \ldots, r_{\tau}]^{\top} \in \mathbb{R}^{\tau}$ 是已实现收益向量。

假设 $\hat{R}^{\top}\hat{R}$ 可逆，我们得到：

$$
\hat{p}^* = \hat{p}_{OLS} - (\hat{R}^{\top}\hat{R})^{-1}\mathbf{1}_L\lambda
$$

其中 $\hat{p}_{OLS} = (\hat{R}^{\top}\hat{R})^{-1}\hat{R}^{\top}r$ 是无约束OLS解。从约束方程我们得到：

$$
\mathbf{1}_L^{\top}(\hat{R}^{\top}\hat{R})^{-1}\mathbf{1}_L \lambda = \mathbf{1}_L^{\top}\hat{p}_{OLS} - 1
$$

这解出 $\lambda$。代入回得到引理1中的闭式表达式。

虽然(5)计算效率高，但它对预测有关键限制。它基于历史表现产生静态权重，假设模型相关性保持不变。这个假设在结构变化和制度转变频繁的金融环境中经常被违反。

此外，离线方法不解决探索-利用问题。它强调过去的准确性，但未能考虑低权重模型是否贡献冗余或互补信号。因此，它可能过度加权历史上占主导地位的模型，同时未充分利用多样化的模型。

为了解决这些问题，我们提出了一种基于乘法权重更新方法（MWUM）的在线集成方法。MWUM仅使用最近的预测误差顺序更新权重。它适应变化的环境，并通过奖励添加非冗余信息的模型来促进多样性。这使其对非平稳设置中的序列预测特别有效。

图1对比了MWUM和标准交叉验证。CV需要未来观测、重新训练和元参数搜索，这在高维中变得不切实际。MWUM通过使用固定规则和过去的预测误差实时顺序更新权重来避免这些问题。

#### 元乘法权重更新算法

**输入**：$L$ 个模型预测收益 $\{\hat{r}_t\}_{t=1}^{\tau}$；学习率 $\eta \in \mathbb{R}_+$

**输出**：集成预测 $\{\tilde{r}_t\}_{t=1}^{\tau}$ 及权重 $p^{(t)}$

1. 初始化权重 $w^{(1)} = [1, \ldots, 1]$
2. for $t = 2$ to $\tau$ do
3.   $p^{(t)} = w^{(t)} / \sum_{l=1}^L w_l^{(t)}$
4.   观察增益 $m^{(t)}$（定义如下）
5.   更新：$w^{(t+1)} = w^{(t)} \odot (1 + \eta m^{(t)})$
6. end for

增益函数 $m^{(t)}(p^{(t)})$ 定义为：

$$
m^{(t)}(p^{(t)}) = \mathbf{1}_L - \frac{(r_t\mathbf{1}_L - \hat{r}_t)^2}{\hat{\sigma}_t^2} - \frac{R_t\mathbf{1}_L}{\hat{\sigma}_t^2}
\tag{6}
$$

其中 $r_t$ 是已实现收益，$\hat{\sigma}_t^2$ 是时间 $t$ 收益方差的一致估计量，$R_t = [\xi_{i,j,t}]$ 是 $L \times L$ 矩阵，其中：

$$
\xi_{i,j,t} = \begin{cases}
\hat{r}_{t,i}\hat{r}_{t,j}p_j^{(t)} & \text{如果 } i \neq j \\
-\hat{r}_{t,i}^2(1 - p_i^{(t)}) & \text{否则}
\end{cases}
$$

所提出的增益函数 $m^{(t)}(p^{(t)})$ 自然分解为两个组成部分，它们控制集成中利用和探索之间的权衡。

**利用**。第一项捕捉每个模型相对于收益估计方差（表示为 $\hat{\sigma}_t^2$）的滚动窗口平方预测误差。在实证分析中，$\hat{\sigma}_t^2$ 从应用于当前滚动窗口内收益的bootstrap过程获得。如果模型 $i$ 实现的预测误差小于 $\hat{\sigma}_t^2$，其增益贡献为正，奖励超过收益波动一个标准差的准确性。当 $\hat{\sigma}_t^2$ 从原始平方收益计算而不去均值时，这与 $R^2_{oos}$ 分母中使用的零均值收益的朴素基准一致。相反，超过 $\hat{\sigma}_t^2$ 的预测误差产生负增益，惩罚差的表现。因此，利用项根据预测准确性动态调整模型权重，系统地偏好持续优于波动性基准的模型。

**探索**。第二项通过比较每个模型的预测与当前加权预测 $\tilde{r}_t = \hat{r}_t^{\top}p^{(t)}$ 来促进集成中的多样性。其行为取决于模型的当前权重：(i) 如果 $p_i^{(t)} \approx 1$，则 $\tilde{r}_t \approx \hat{r}_{t,i}$，探索贡献消失，意味着主导模型不会进一步调整。(ii) 如果 $p_i^{(t)} \approx 0$ 且模型预测与主导模型方向相同（对于某些 $j$ 且 $p_j^{(t)} \approx 1$，$\hat{r}_{t,i}\hat{r}_{t,j} > 0$），它因冗余而受到惩罚。(iii) 如果 $p_i^{(t)} \approx 0$ 且模型预测方向相反（对于某些 $j$ 且 $p_j^{(t)} \approx 1$，$\hat{r}_{t,i}\hat{r}_{t,j} < 0$），则其权重增加——前提是利用项表明误差较小——从而奖励互补信息。

通过这种方式，$m^{(t)}(p^{(t)})$ 偏好既准确又非冗余的模型，平衡利用与探索。这个机制实现了最优的偏差-方差-多样性权衡。

以下结果为我们的增益函数提供了理论依据。它表明在线集成产生的平均增益收敛于样本外 $R^2$ 性能指标，从而验证了 $m^{(t)}(p^{(t)})$ 作为优化的原则性替代目标。

#### 假设1（矩、一致性和有界增益）

我们施加以下温和的正则性条件：

**(A0) 有限二阶矩和遍历性**。收益过程 $(r_t)_{t \geq 1}$ 是严格平稳和遍历的，且 $E[r_t^2] < \infty$。因此，$\frac{1}{\tau}\sum_{s=1}^{\tau} r_s^2 \xrightarrow{a.s.} E[r_1^2]$ 当 $\tau \to \infty$。

**(A1) 矩估计量的一致性**。二阶矩的估计量 $\hat{\sigma}_t^2$ 几乎必然一致，即 $\hat{\sigma}_t^2 \xrightarrow{a.s.} E[r_1^2]$。

**(A2) 有界增益**。存在常数 $C < \infty$，使得对所有 $t$ 和概率单纯形 $\Delta_L$ 中的所有权重向量 $p$，$|1 - m^{(t)}(p)^{\top}p| \leq C$，其中 $m^{(t)}(\cdot)$ 表示(6)中定义的增益向量。

#### 引理2（平均增益与样本外性能的渐近等价性）

设 $\{p^{(t)}\}_{t=1}^{\tau} \subset \Delta_L$ 为任何模型权重序列，设 $\hat{r}_t = (\hat{r}_{t,1}, \ldots, \hat{r}_{t,L})^{\top}$ 表示时间 $t$ 的 $L$ 个模型预测。将集成预测定义为 $\tilde{r}_t = \hat{r}_t^{\top}p^{(t)}$，相应的样本外决定系数为：

$$
R_{oos}^2(\tau) = 1 - \frac{\sum_{t=1}^{\tau}(r_t - \tilde{r}_t)^2}{\sum_{t=1}^{\tau} r_t^2}
$$

对于每个 $t$，设 $\hat{\sigma}_t^2$ 表示 $E[r_1^2]$ 的估计量。则在(6)中定义的 $m^{(t)}(p^{(t)})$ 下，在假设1下：

$$
\left| R_{oos}^2(\tau) - \frac{1}{\tau}\sum_{t=1}^{\tau} m^{(t)}(p^{(t)})^{\top}p^{(t)} \right| \xrightarrow{a.s.} 0 \quad \text{当 } \tau \to \infty
$$

**证明**：我们首先将 $\tau$ 期的 $R^2_{oos}$ 写为：

$$
R_{oos}^2(\tau) = \frac{1}{\tau}\sum_{t=1}^{\tau} \left( 1 - \frac{(r_t - \tilde{r}_t)^2}{\frac{1}{\tau}\sum_{s=1}^{\tau} r_s^2} \right)
\tag{7}
$$

**步骤1. 展开平方误差**：$(r_t - \tilde{r}_t)^2 = r_t^2 - 2r_t\tilde{r}_t + \tilde{r}_t^2 = r_t^2 - 2r_t\hat{r}_t^{\top}p^{(t)} + (\hat{r}_t^{\top}p^{(t)})^2$。

最后一项 $(\hat{r}_t^{\top}p^{(t)})^2$ 在 $p^{(t)}$ 中是非线性的。为了明确其结构，我们将其分解为对角和交叉乘积：

$$
(\hat{r}_t^{\top}p^{(t)})^2 = (\hat{r}_t^2)^{\top}(p^{(t)})^2 + R_t, \quad R_t := \sum_{i \neq j} \hat{r}_{t,i}\hat{r}_{t,j}p_i^{(t)}p_j^{(t)}
\tag{8}
$$

其中 $\hat{r}_t^2 = (\hat{r}_{t,1}^2, \ldots, \hat{r}_{t,L}^2)^{\top}$，符号 $(p^{(t)})^2$ 表示逐元素平方。

**步骤2. 构造线性替代**。项 $(r_t - \tilde{r}_t)^2/\hat{\sigma}_t^2$ 在 $p^{(t)}$ 中是非线性的，这使分析复杂化。为了获得线性形式，考虑加权平均，因为 $\mathbf{1}_L^{\top}p^{(t)} = 1$：

$$
\left[ \frac{(r_t\mathbf{1}_L - \hat{r}_t)^2}{\hat{\sigma}_t^2} \right]^{\top} p^{(t)} = \frac{r_t^2 - 2r_t\hat{r}_t^{\top}p^{(t)} + \hat{r}_t^{2\top}p^{(t)}}{\hat{\sigma}_t^2}
\tag{9}
$$

这在 $p^{(t)}$ 中是线性的。

**步骤3. 通过泰勒展开关联非线性和线性项**。定义辅助双线性函数：

$$
\phi_t(x, y) := \alpha_t + b_t^{\top}x + \frac{R_t}{\hat{\sigma}_t^2}y
$$

其中 $\alpha_t = \left[ \frac{r_t^2\mathbf{1}_L - 2r_t\hat{r}_t}{\hat{\sigma}_t^2} \right]^{\top} p^{(t)}$，$b_t = \frac{\hat{r}_t^2 \odot p^{(t)}}{\hat{\sigma}_t^2}$。符号 $\odot$ 表示Hadamard（逐元素）乘积。函数 $\phi_t$ 在每个参数中是仿射的且总体上是双线性的，这允许在 $(x_0, y_0) = (\mathbf{1}_L, 1)$ 周围进行精确的一阶泰勒展开：

$$
\phi_t(p^{(t)}, y_t) = \phi_t(x_0, y_0) + \nabla_x\phi_t^{\top}(p^{(t)} - \mathbf{1}_L) + \partial_y\phi_t(y_t - 1) + \nabla_x\partial_y\phi_t^{\top}(p^{(t)} - \mathbf{1}_L)(y_t - 1)
\tag{10}
$$

其中 $y_t := \hat{\sigma}_t^2 / (\frac{1}{\tau}\sum_{s=1}^{\tau} r_s^2)$。在两个感兴趣的点评估 $\phi_t$ 得到：

$$
\phi_t(p^{(t)}, y_t) = \frac{(r_t - \tilde{r}_t)^2}{\frac{1}{\tau}\sum_{s=1}^{\tau} r_s^2}, \quad \phi_t(x_0, y_0) = \left[ \frac{(r_t\mathbf{1}_L - \hat{r}_t)^2}{\hat{\sigma}_t^2} \right]^{\top} p^{(t)} + \frac{R_t}{\hat{\sigma}_t^2}
$$

将这些代入(10)并组合项得到：

$$
\frac{(r_t - \tilde{r}_t)^2}{\frac{1}{\tau}\sum_{s=1}^{\tau} r_s^2} = \left[ \frac{(r_t\mathbf{1}_L - \hat{r}_t)^2}{\hat{\sigma}_t^2} \right]^{\top} p^{(t)} + \frac{R_t}{\hat{\sigma}_t^2} + \epsilon_t
\tag{11}
$$

其中 $\epsilon_t$ 收集来自 $(y_t - 1)$ 和 $(p^{(t)} - \mathbf{1}_L)$ 的所有一阶余项。将(11)代入(7)中的 $R^2_{oos}(\tau)$ 表达式得到：

$$
R_{oos}^2(\tau) = \frac{1}{\tau}\sum_{t=1}^{\tau} \left( 1 - \left[ \frac{(r_t\mathbf{1}_L - \hat{r}_t)^2}{\hat{\sigma}_t^2} \right]^{\top} p^{(t)} - \frac{R_t}{\hat{\sigma}_t^2} - \epsilon_t \right)
$$

识别(6)中增益函数 $m^{(t)}(p^{(t)})$ 的定义，这可以紧凑地重写为：

$$
R_{oos}^2(\tau) = \frac{1}{\tau}\sum_{t=1}^{\tau} m^{(t)}(p^{(t)})^{\top}p^{(t)} + \epsilon_{\tau}
\tag{12}
$$

其中聚合余项为：

$$
\epsilon_{\tau} := -\frac{1}{\tau}\sum_{t=1}^{\tau} (1 - m^{(t)}(p^{(t)})^{\top}p^{(t)})(y_t - 1)
$$

**步骤4. 余项的收敛性**。通过假设(A0)–(A1)，$\hat{\sigma}_t^2$ 和 $\frac{1}{\tau}\sum_{s=1}^{\tau} r_s^2$ 都是 $E[r_1^2]$ 的一致估计量。因此，通过连续映射定理，$y_t = \frac{\hat{\sigma}_t^2}{\frac{1}{\tau}\sum_{s=1}^{\tau} r_s^2} \xrightarrow{a.s.} 1$。在假设(A2)下，$|1 - m^{(t)}(p^{(t)})^{\top}p^{(t)}| \leq C$ 对某常数 $C < \infty$。因此：

$$
|\epsilon_{\tau}| \leq \frac{1}{\tau}\sum_{t=1}^{\tau} |1 - m^{(t)}(p^{(t)})^{\top}p^{(t)}| |y_t - 1| \leq C \cdot \frac{1}{\tau}\sum_{t=1}^{\tau} |y_t - 1|
$$

因为 $y_t \to 1$ 几乎必然，Cesàro引理意味着 $\frac{1}{\tau}\sum_{t=1}^{\tau} |y_t - 1| \to 0$ 几乎必然，因此 $\epsilon_{\tau} \to 0$ a.s.。结合上述结果，从(12)我们得到：

$$
\left| R_{oos}^2(\tau) - \frac{1}{\tau}\sum_{t=1}^{\tau} m^{(t)}(p^{(t)})^{\top}p^{(t)} \right| = |\epsilon_{\tau}| \xrightarrow{a.s.} 0
$$

#### 引理3

假设 $r_t \overset{iid}{\sim} N(0, \sigma_r^2)$。则对于任何权重序列 $\{p^{(t)}\}_{t=1}^{\tau}$ 和任何 $\epsilon > 0$：

$$
P\left( \left| R_{oos}^2(\tau) - \frac{1}{\tau}\sum_{t=1}^{\tau} m^{(t)}(p^{(t)})^{\top}p^{(t)} \right| > \epsilon \right) \leq \frac{2(1+L)}{\epsilon \sigma_r \tau^2} \sqrt{8\tau^2 - 6\tau + 1}
$$

**证明**：我们对上次证明中的残差项应用切比雪夫不等式得到：

$$
P\left( \left| \frac{1}{\tau}\sum_t (1 - m^{(t)}(p^{(t)})^{\top}p^{(t)})(y_t - y_0) \right| > \epsilon \right) \leq \frac{E[|Z|]}{\epsilon}
$$

其中 $Z := \frac{1}{\tau}\sum_t (1 - m^{(t)}(p^{(t)})^{\top}p^{(t)})(y_t - y_0)$。

对所有 $\lambda > 0$ 应用Young不等式得到：

$$
E[|Z|] \leq \frac{\lambda^2}{2} E\left[ \left\| \frac{1}{\sqrt{\tau}}(y_{(\cdot)} - \mathbf{1}_{\tau}y_0) \right\|_2^2 \right] + \frac{1}{2\lambda^2} E\left[ \left\| \frac{1}{\sqrt{\tau}}(\mathbf{1}_{\tau} - m_{(\cdot)}(p_{(\cdot)})^{\top}p_{(\cdot)}) \right\|_2^2 \right]
$$

第二项有界：$E[\|\cdot\|_2^2] \leq (1+L)^2$。对于第一项，由于 $y_t = \hat{\sigma}_t^2 / \frac{1}{\tau}\sum_{t=1}^{\tau} r_t^2$ 且 $r_t \sim N(0, \sigma_r^2)$，我们使用逆 $\chi^2$ 分布的标准结果得到：

$$
E\left[ \left\| \frac{1}{\sqrt{\tau}}(y_{(\cdot)} - \mathbf{1}_{\tau}y_0) \right\|_2^2 \right] \leq \frac{4}{\sigma_r^2\tau^2(\tau-2)(\tau-4)}
$$

结合这些，我们得到：

$$
P\left( \left| R_{oos}^2(\tau) - \frac{1}{\tau}\sum_{t=1}^{\tau} m^{(t)}(p^{(t)})^{\top}p^{(t)} \right| > \epsilon \right) \leq \frac{\lambda^2}{2} \cdot \frac{4}{\sigma_r^2\tau^2(\tau-2)(\tau-4)\epsilon} + \frac{(1+L)^2}{2\lambda^2\epsilon}
\tag{13}
$$

关于 $\lambda$ 优化(13)得到所述界限。

这个结果表明，经验 $R^2_{oos}$ 和基于增益的近似之间偏差的概率以 $\tau^{-2}$ 的速率衰减，确认了我们集成学习目标的集中行为。

在第4节的实证分析中，我们进行了跨越35年的滚动窗口回测。考虑到金融市场的结构不稳定性，假设固定的集成规范在如此长的时期内保持最优是不现实的。为了解决这个问题，我们根据最近的预测性能自适应地确定集成的学习率 $\eta > 0$。具体来说，在每个再平衡期，我们从预定义的候选网格中选择一个可行的学习率 $\eta^*$，该学习率在过去12个月内实现了最佳样本外性能。如第4节所示，这种自适应在线集成始终优于单个模型、等权重平均集成和在每个滚动窗口中使用(5)优化的离线集成。

---

### 4 实证研究

我们使用证券价格研究中心（CRSP）的月度股票收益数据进行实证分析，涵盖1957年3月至2021年12月期间。遵循现有研究，我们使用94个公司级预测特征，涵盖过去收益、盈利能力、估值和交易摩擦等类别。其中，61个每年更新，13个每季度更新，20个每月更新。为了防止前视偏差，我们应用标准发布滞后：月度变量一个月，季度变量四个月，年度变量六个月。因此，从 $t$ 到 $t+1$ 的收益使用时间 $t$ 最近可用的数据预测，即分别在 $t-1$、$t-4$ 和 $t-6$ 披露的特征。板块根据标准行业分类（SIC）代码的前两位数字定义。

数据集分为30年训练窗口（1957–1986）和35年样本外测试期（1987–2021）。为了减少计算开销，模型每年重新拟合而不是每月。在每年开始时，训练集扩展一年，并为接下来的12个月生成月度预测。在每个滚动训练窗口（大约360个观测）内，我们应用5折交叉验证来调整模型特定的超参数。

为了确保稳健的集成性能，我们排除了随时间系统性表现不佳的模型。具体来说，我们省略了OLS和少于六层的浅层神经网络，它们通常产生负的样本外 $R^2$ 值，并且被LASSO和更深的网络架构等正则化方法所主导。

我们首先评估单个模型在板块间的预测性能。表1报告了基于(1)式的等权重和市值加权板块收益的平均样本外 $R^2$ 值。在所有模型中，市值加权收益下的性能始终更高，反映了小盘股表现出更多的特异性波动，而我们的预测因子捕捉的是与大型、流动性强的公司更相关的系统性板块级变化。

在单个模型中，LASSO表现出最高的平均样本外 $R^2_{oos}$，其次是更深的神经网络规格。表1进一步报告了三个集成基准的结果。简单平均集成为所有组成模型分配相等权重，作为朴素基准。离线集成实现从(5)中的固定权重解获得的最优静态加权方案。利用集成动态更新权重，但仅依赖(6)中增益函数的利用组件。最后，在线集成使用完整的增益函数自适应调整权重，并在每个滚动窗口内仅基于过去12个月的预测性能选择学习率 $\eta^*$，确保完全可实施性，无前视偏差。

从经验上看，在线集成在所有板块和评估期间始终优于所有单个模型和基准集成，实现了最高的 $R^2_{oos}$。其性能展示了根据模型最近的预测准确性和稳定性动态重新加权模型的有效性。相对于利用集成，改进强调了(6)中探索项的重要性，它促进模型多样性并减轻对瞬态模式的过拟合。因此，所有后续分析——包括板块轮动实验——都使用在线集成生成的预测进行。

表1中几乎所有模型都产生正的 $R^2_{oos}$ 值，表现最佳的集成超过了文献中报告的个股收益值。这突出了在板块级聚合特征和收益的优势，这提高了信噪比并增强了可预测性。

通过跨模型聚合预测，在线集成消除了模型选择的需要，并实现了更稳健的决策。正如我们将在下一节中展示的，在板块间考虑模型异质性进一步提高了板块轮动策略的性能。

#### 表1：预测性能结果汇总

以平均跨板块百分比 $R^2_{oos}$ 表示。列：十个ML模型；简单平均集成；离线集成；利用集成；以及我们的可行在线集成。行：等权重与市值加权板块收益。

| 收益类型 | PCR | LASSO | GBRT | NN6 | NN7 | NN8 | NN9 | NN10 | NN11 | NN12 | 简单平均 | 离线集成 | 利用集成 | 在线集成 |
|---------|-----|-------|------|-----|-----|-----|-----|------|------|------|---------|---------|---------|---------|
| 等权重收益 | -0.62 | 0.95 | 0.56 | -0.06 | 0.83 | 0.53 | 0.24 | 0.77 | 0.62 | 0.75 | 0.90 | 0.93 | 0.99 | **1.19** |
| 市值加权收益 | 0.38 | 1.11 | 0.89 | 0.35 | 0.36 | 1.06 | 0.89 | 0.95 | 0.80 | 0.75 | 1.07 | 1.08 | 1.09 | **1.12** |

为了评估我们集成预测的实际有效性，我们基于可行在线集成的预测收益实施了板块轮动策略。每月，板块按升序排序并分组为五个分位数投资组合："底部5"、"41–55"、"21–40"、"6–20"和"顶部5"。每个板块内的股票使用(1)中定义的相同加权方案持有，我们评估了等权重和市值加权的实施。

作为基准，我们包括跨所有板块的等权重投资组合（1/N）和标准普尔500指数。表2报告了所有分位数投资组合和基准的年化收益、波动性、夏普比率、最大回撤和索提诺比率，涵盖完整的样本外期间（1987–2021；面板I）和COVID-19期间（2020–2021；面板II）。我们单独分析大流行期，因为波动性加剧和板块分散。

在COVID-19崩盘期间，标准普尔500指数在2020年2月至3月下跌了34%，随后迅速但不均衡的复苏。虽然技术、医疗保健和消费必需品板块迅速反弹，但能源、工业和金融等其他板块滞后。集成预测有效捕捉了这些动态，导致"顶部5"投资组合的大幅收益。

该策略显示预测收益和已实现表现之间存在明显的单调关系。在完整样本中，年化收益从"底部5"的6.61%增加到"顶部5"投资组合的14.15%，在大流行期间（面板II.A）从19.15%增加到50.4%，使用等权重收益。"顶部5"投资组合始终实现最高的夏普和索提诺比率，同时保持与基准相当或更好的波动性和回撤。市值加权收益也有类似结果（面板II.B）。

为了考虑交易摩擦，我们在每百分点周转率5、10和15个基点的交易成本下评估"顶部5"策略。即使在成本之后，净收益仍然强劲，确认了策略的稳健性和可实施性。

#### 表2：投资组合统计

（"年化收益"、"年化波动性"、"年化夏普"、"最大回撤"和"年化索提诺"）。预测收益由元策略计算。每月我们根据预测收益将板块按升序排序为分位数投资组合（"底部5"、"41-55"、"21-40"、"6-20"和"顶部5"）。表格还包括基准投资组合市场指数（"标普500"）和（"1/N"），这是50个板块的平均收益。面板I（A-B）：1987-2021。面板II（A-B）：最近的COVID-19期间2020-2021。

**面板I.A. 等权重收益（1987-2021）**

| 统计量 | 标普500 | 1/N | 底部5 | 41-55 | 21-40 | 6-20 | 顶部5 | 5BPs净 | 10BPs | 15BPs |
|-------|---------|-----|-------|-------|-------|------|-------|---------|-------|-------|
| 年化收益 | 0.0889 | 0.1048 | 0.0661 | 0.0921 | 0.0983 | 0.1228 | 0.1415 | 0.1368 | 0.1322 | 0.1275 |
| 年化波动性 | 0.1504 | 0.1971 | 0.2304 | 0.2041 | 0.1951 | 0.1973 | 0.2153 | 0.2152 | 0.2151 | 0.2150 |
| 年化夏普 | 0.5912 | 0.5317 | 0.2869 | 0.4511 | 0.5037 | 0.6225 | **0.6570** | 0.6357 | 0.6143 | 0.5931 |
| 最大回撤 | 0.5256 | 0.6219 | 0.6639 | 0.6716 | 0.6204 | 0.5937 | **0.5233** | 0.5263 | 0.5292 | 0.5321 |
| 年化索提诺 | 0.9487 | 0.9114 | 0.5903 | 0.8105 | 0.8640 | 1.0452 | **1.1465** | 1.1122 | 1.0782 | 1.0443 |

**面板I.B. 市值加权收益（1987-2021）**

| 统计量 | 标普500 | 1/N | 底部5 | 41-55 | 21-40 | 6-20 | 顶部5 | 5BPs净 | 10BPs | 15BPs |
|-------|---------|-----|-------|-------|-------|------|-------|---------|-------|-------|
| 年化收益 | 0.0889 | 0.1094 | 0.0950 | 0.0930 | 0.1117 | 0.1126 | 0.1385 | 0.1342 | 0.1300 | 0.1258 |
| 年化波动性 | 0.1504 | 0.1703 | 0.2064 | 0.1826 | 0.1686 | 0.1686 | 0.1883 | 0.1883 | 0.1883 | 0.1884 |
| 年化夏普 | 0.5912 | 0.6422 | 0.4602 | 0.5093 | 0.6625 | 0.6676 | **0.7355** | 0.7129 | 0.6904 | 0.6679 |
| 最大回撤 | 0.5256 | 0.5464 | 0.5995 | 0.5966 | 0.5617 | 0.4967 | **0.4825** | 0.4862 | 0.4899 | 0.4935 |
| 年化索提诺 | 0.9487 | 1.0245 | 0.8132 | 0.8327 | 1.0657 | 1.0693 | **1.2190** | 1.1832 | 1.1477 | 1.1124 |

**面板II.A. 等权重收益（2020-2021 COVID-19期间）**

| 统计量 | 标普500 | 1/N | 底部5 | 41-55 | 21-40 | 6-20 | 顶部5 | 5BPs净 | 10BPs | 15BPs |
|-------|---------|-----|-------|-------|-------|------|-------|---------|-------|-------|
| 年化收益 | 0.2162 | 0.2847 | 0.1915 | 0.3138 | 0.1925 | 0.3350 | 0.5040 | 0.4957 | 0.4875 | 0.4794 |
| 年化波动性 | 0.1954 | 0.3147 | 0.3623 | 0.3300 | 0.3336 | 0.2837 | 0.3324 | 0.3322 | 0.3320 | 0.3319 |
| 年化夏普 | 1.1067 | 0.9049 | 0.5287 | 0.9507 | 0.5769 | 1.1807 | **1.5163** | 1.4922 | 1.4683 | 1.4444 |
| 最大回撤 | 0.2000 | 0.3524 | 0.4569 | 0.3568 | 0.3896 | 0.2750 | **0.3173** | 0.3181 | 0.3190 | 0.3198 |
| 年化索提诺 | 1.8400 | 1.5121 | 1.0014 | 1.6386 | 1.0437 | 2.0379 | **2.4006** | 2.3646 | 2.3287 | 2.2931 |

**面板II.B. 市值加权收益（2020-2021 COVID-19期间）**

| 统计量 | 标普500 | 1/N | 底部5 | 41-55 | 21-40 | 6-20 | 顶部5 | 5BPs净 | 10BPs | 15BPs |
|-------|---------|-----|-------|-------|-------|------|-------|---------|-------|-------|
| 年化收益 | 0.2162 | 0.2099 | 0.1955 | 0.1335 | 0.2396 | 0.2126 | 0.3073 | 0.3021 | 0.2970 | 0.2920 |
| 年化波动性 | 0.1954 | 0.2457 | 0.3273 | 0.2792 | 0.2361 | 0.2240 | 0.2410 | 0.2410 | 0.2410 | 0.2409 |
| 年化夏普 | 1.1067 | 0.8545 | 0.5973 | 0.4782 | 1.0147 | 0.9495 | **1.2749** | 1.2538 | 1.2327 | 1.2117 |
| 最大回撤 | 0.2000 | 0.2996 | 0.4178 | 0.3489 | 0.2835 | 0.2581 | **0.2300** | 0.2313 | 0.2327 | 0.2340 |
| 年化索提诺 | 1.8400 | 1.3506 | 1.0135 | 0.8278 | 1.6604 | 1.4684 | **2.1066** | 2.0694 | 2.0325 | 1.9959 |

在完整的样本外期间，"顶部5"策略实现了1.14（等权重）和1.21（市值加权）的索提诺比率。在COVID-19期间，性能显著改善，索提诺比率分别上升至2.4和2.1。这一期间的夏普比率也超过了基准和历史顶部5投资组合。这些结果表明，我们的集成引导策略能够动态选择表现优异的板块，即使在严重的市场压力期间也是如此。

虽然表2报告了总体性能指标，但检查策略性能随时间的演变至关重要——特别是对于机器学习方法，随着市场参与者适应或新信息变得广泛可用，它们可能会失去优势。为了评估持续性，我们分析了"顶部5"板块投资组合的月度表现。图2a和2b显示了策略与标准普尔500指数的累积收益、月度收益和回撤，使用(1)中定义的等权重和市值加权收益。结果表明，我们的策略尚未被套利掉。其相对于市场的累积超额表现稳步增长，特别是在结构转变期间——最明显的是在COVID-19危机期间。在此期间，投资者迅速轮动到技术、医疗保健和消费必需品等板块。集成有效捕捉了这一转变，使"顶部5"策略实现了大幅收益。

这两种加权方案都产生了良好的回撤行为。与网络泡沫崩溃（2002年）和全球金融危机（2008年）等主要下跌期间的市场相比，"顶部5"投资组合始终表现出更小的峰谷下跌和更快的复苏。这表明该策略不仅提供超额表现，还提供下行保护。

最后，该策略在加权方案间的稳健性表明其成功不依赖于小盘、非流动性股票。市值加权实施使得可以接触更多流动性名字，提高了可交易性和可扩展性——这对机构投资者来说是重要的考虑因素。

表3报告了我们可行集成的额外性能诊断，包括预测收益、平均超额收益以及从标准资产定价模型回归估计的阿尔法收益：(i) CAPM，(ii) Fama-French三因子模型，以及 (iii) Carhart四因子模型。

集成有效地排名未来板块表现：预测收益、超额收益和估计阿尔法从"底部5"到"顶部5"投资组合单调增加。"6–20"和"顶部5"投资组合的阿尔法为正且统计显著，通常在1%水平，表明该策略捕捉了传统风险因子无法解释的板块级收益成分。

在各种模型中，随着引入额外因子，估计的阿尔法下降，表明规模、价值和动量因子部分解释了投资组合收益。然而，统计显著阿尔法的持续性——特别是对于排名靠前的投资组合——意味着我们的集成策略捕捉了超越这些基准的增量收益可预测性。

#### 表3：元策略选择的投资组合收益

1987年1月至2021年12月按预测收益排序的分位数投资组合（"底部5"到"顶部5"）的平均月度收益。"顶部-底部"显示收益价差。顶行报告平均预测收益；后续行显示来自CAPM、Fama-French和Carhart模型的超额收益和阿尔法。面板A报告等权重，面板B价值加权结果。t值（Newey-West）在括号中。*、**和***分别表示在10%、5%和1%水平上的显著性。

**面板A. 等权重收益**

| 统计量 | 底部5 | 41-55 | 21-40 | 6-20 | 顶部5 | 顶部-底部 |
|--------|-------|-------|-------|------|-------|----------|
| 预测收益 | 0.0019 | 0.0067 | 0.0096 | 0.0125 | 0.0172 | 0.0177 |
| 超额收益 | 0.0076** | 0.0091*** | 0.0095*** | 0.0114*** | 0.0130*** | 0.0079*** |
| | (2.06) | (2.87) | (3.05) | (3.63) | (3.96) | (4.22) |
| CAPM阿尔法 | 0.0014 | 0.0032 | 0.0036* | 0.0054*** | 0.0071*** | 0.0081*** |
| | (0.53) | (1.40) | (1.85) | (2.77) | (3.03) | (4.13) |
| 3F阿尔法 | -0.0016 | 0.0004 | 0.0010 | 0.0028*** | 0.0047*** | 0.0088*** |
| | (-0.99) | (0.27) | (0.93) | (2.62) | (2.97) | (4.59) |
| 4F阿尔法 | 0.0010 | 0.0022 | 0.0026*** | 0.0039*** | 0.0053*** | 0.0068*** |
| | (0.60) | (1.61) | (2.69) | (3.40) | (3.05) | (4.05) |

**面板B. 市值加权收益**

| 统计量 | 底部5 | 41-55 | 21-40 | 6-20 | 顶部5 | 顶部-底部 |
|--------|-------|-------|-------|------|-------|----------|
| 预测收益 | 0.0008 | 0.0055 | 0.0084 | 0.0116 | 0.0178 | 0.0195 |
| 超额收益 | 0.0094*** | 0.0089*** | 0.0101*** | 0.0101*** | 0.0124*** | 0.0054** |
| | (3.04) | (3.66) | (4.16) | (4.56) | (4.81) | (2.47) |
| CAPM阿尔法 | 0.0032 | 0.0027* | 0.0043*** | 0.0043*** | 0.0064*** | 0.0056** |
| | (1.32) | (1.85) | (3.25) | (4.68) | (3.71) | (2.53) |
| 3F阿尔法 | 0.0003 | 0.0001 | 0.0019** | 0.0022*** | 0.0042*** | 0.0064*** |
| | (0.20) | (0.13) | (2.37) | (2.79) | (2.93) | (3.32) |
| 4F阿尔法 | 0.0020 | 0.0010 | 0.0023*** | 0.0023*** | 0.0035** | 0.0039** |
| | (1.35) | (1.05) | (2.67) | (3.00) | (2.20) | (2.10) |

最后，表3的最后一列展示了做多"顶部5"和做空"底部5"板块的市场中性策略的结果。该策略提供高度显著的阿尔法，与仅做多"顶部5"策略相当，进一步加强了我们基于集成的板块排名的稳健性。

---

### 5 结论

我们引入了一种基于乘法权重更新方法的新型无梯度在线集成算法，它通过平衡探索和利用自适应地聚合预测。该方法实现了强大的样本外 $R^2$ 和遗憾界限，接近具有完美事后知识的预言机。

与之前基于梯度的方法不同，我们的框架高效、无波动性，适用于超参数调整和序列预测等实时应用。

从经验上看，我们展示了将公司级特征聚合到板块级特征可以增强收益可预测性。所提出的集成始终优于单个模型，并产生稳健且有利可图的板块轮动策略，即使在交易成本和跨市场制度下也是如此。

未来的研究可能会结合宏观经济信号以进一步提高预测准确性，建立在高维ML背景下现有研究的见解之上。

---

### 参考文献

[1] Ibrahim Alabdulmohsin. Axiomatic Characterization of AdaBoost and the Multiplicative Weight Update Procedure. In Joint European Conference on Machine Learning and Knowledge Discovery in Databases, pages 591–604. Springer, 2018.

[2] Pedro Henrique Melo Albuquerque, Yaohao Peng, and João Pedro Fontoura da Silva. Making the whole greater than the sum of its parts: A literature review of ensemble methods for financial time series forecasting. Journal of Forecasting, 41(8):1701–1724, 2022.

[3] Sanjeev Arora, Elad Hazan, and Satyen Kale. Fast Algorithms for Approximate Semidefinite Programming using the Multiplicative Weights Update Method. In 46th Annual IEEE Symposium on Foundations of Computer Science (FOCS'05), pages 339–348. IEEE, 2005.

[4] Fahiz Baba Yara. Machine learning and return predictability across firms, time and portfolios, 2020.

[5] James P Bailey and Georgios Piliouras. Multiplicative Weights Update in Zero-Sum Games. In Proceedings of the 2018 ACM Conference on Economics and Computation, pages 321–338, 2018.

[6] Leo Breiman. Stacked Regressions. Machine Learning, 24(1):49–64, 1996.

[7] Marco Capó, Aritz Pérez, and José A. Lozano. Lasso for streaming data with adaptative filtering. Statistics and Computing, 33(1), 2022.

[8] Mark M. Carhart. On Persistence in Mutual Fund Performance. The Journal of Finance, 52(1):57–82, 1997.

[9] Luyang Chen, Markus Pelger, and Jason Zhu. Deep Learning in Asset Pricing. Management Science, 0(0), 2023.

[10] P. Cotton. Microprediction: Building an Open AI Network. MIT Press, 2022.

[11] Eugene F. Fama and Kenneth R. French. Common Risk Factors in the Returns on Stocks and Bonds. Journal of Financial Economics, 33(1):3–56, 1993.

[12] Shihao Gu, Bryan Kelly, and Dacheng Xiu. Empirical Asset Pricing via Machine Learning. The Review of Financial Studies, 33(5):2223–2273, 02 2020.

[13] Tugce Karatas and Ali Hirsa. Two-Stage Sector Rotation Methodology Using Machine Learning and Deep Learning Techniques. arXiv preprint arXiv:2108.02838, 2021.

[14] G Andrew Karolyi and Stijn Van Nieuwerburgh. New Methods for the Cross-Section of Returns. Review of Financial Studies, 33(5):1879–1890, 2020.

[15] Markus Leippold, Qian Wang, and Wenyu Zhou. Machine Learning in the Chinese Stock Market. Journal of Financial Economics, 145(2, Part A):64–82, 2022.

[16] Ricardo P. Monti, Christoforos Anagnostopoulos, and Giovanni Montana. Adaptive regularization for lasso models in the context of nonstationary data streams. Statistical Analysis and Data Mining: The ASA Data Science Journal, 11(5):237–247, 2018.

[17] Gianluca De Nard, Simon Hediger, and Markus Leippold. Subsampled Factor Models for Asset Pricing: The Rise of Vasa. Technical Report 3557957, University of Zurich, April 2020.

[18] Philip Ndikum. Machine Learning Algorithms for Financial Asset Price Forecasting. Papers 2004.01504, arXiv.org, March 2020.

[19] Christopher J. Neely, David E. Rapach, Jun Tu, and Guofu Zhou. Forecasting the Equity Risk Premium: The Role of Technical Indicators. Management Science, 60(7):1772–1791, 2014.

[20] Whitney K. Newey and Kenneth D. West. A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. Econometrica, 55(3):703–708, 1987.

[21] Maksim Papenkov. Multi-industry simplex 2.0: Temporally-evolving probabilistic industry classification. arXiv, 2024.

[22] Maksim Papenkov, Chris Meredith, Claire Noel, Jai Padalkar, et al. Multi-industry simplex: A probabilistic extension of gics. arXiv, 2023.

[23] Serge A Plotkin, David B Shmoys, and Éva Tardos. Fast Approximation Algorithms for Fractional Packing and Covering Problems. Mathematics of Operations Research, 20(2):257–301, 1995.

[24] David E. Rapach, Jack K. Strauss, Jun Tu, and Guofu Zhou. Industry interdependencies and cross-industry return predictability, 2015.

[25] David E. Rapach, Jack K. Strauss, Jun Tu, and Guofu Zhou. Industry return predictability: A machine learning approach, 2018.

[26] D.M. Sawyers. Automated Machine Learning with Microsoft Azure: Build Highly Accurate and Scalable End-to-end AI Solutions with Azure AutoML. Packt Publishing, 2021.

[27] William F. Sharpe. Capital Asset Prices: A Theory of Market Equilibrium under Conditions of Risk. The Journal of Finance, 19(3):425–442, 1964.

[28] Michael E. Tipping and Christopher M. Bishop. Probabilistic Principal Component Analysis. Journal of the Royal Statistical Society. Series B (Statistical Methodology), 61(3):611–622, 1999.

[29] Vladimir Vapnik. The Nature of Statistical Learning Theory. Springer: New York, 2000.

[30] Konstantinos Vogklis and Ioannis Nasios. Blending Gradient Boosted Trees and Neural Networks for Point and Probabilistic Forecasting of Hierarchical Time Series. International Journal of Forecasting, 2022.

[31] Alois Weigand. Machine Learning in Empirical Asset Pricing. Financial Markets and Portfolio Management, 33(1):93–104, 2019.

[32] Charles Weill, et al. AdaNet: A Scalable and Flexible Framework for Automatically Learning Ensembles, 2019.

[33] Danny Wood, Tingting Mu, Andrew Webb, Henry Reeve, Mikel Lujan, and Gavin Brown. A Unified Theory of Diversity in Ensemble Learning. arXiv preprint arXiv:2301.03962, 2023.

---

**作者单位**：
- Jiaju Miao：纽约州立大学石溪分校应用数学与统计系
- Paweł Polak：纽约州立大学石溪分校应用数学与统计系
