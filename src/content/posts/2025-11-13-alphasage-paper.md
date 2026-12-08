---
title: AlphaSAGE：结构感知 Alpha 挖掘（论文翻译）
published: 2025-11-13
description: AlphaSAGE 论文全文中文翻译：用 GFlowNets 做结构感知的 alpha 挖掘，配套导读与精读笔记。
tags:
  - 论文
  - AlphaSAGE
  - 因子挖掘
  - GFlowNets
category: 论文
draft: false
---
## AlphaSAGE: Structure-Aware Alpha Mining via GFlowNets for Robust Exploration

> AlphaSAGE: 基于GFlowNets的结构感知Alpha挖掘用于鲁棒探索

[arxiv](https://arxiv.org/abs/2509.25055)

[原文翻译](https://docsify.cdertcn.xyz/#/%E8%AE%BA%E6%96%87/AlphaSAGE/%E5%8E%9F%E6%96%87%E7%BF%BB%E8%AF%91)

[精读](/posts/2025-11-13-alphasage-reading-1-foundations/)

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
