---
title: The Economics of the Cloud（云计算经济学）
published: 2025-11-22
description: 云计算的成本结构为什么和传统软件不同：从经济学角度看规模效应、利用率与边际成本。附中文翻译与英文原文。
tags:
  - 论文
  - 云计算
  - 经济学
  - 翻译
category: 论文
draft: false
---
## The Economics of the Cloud

> 云计算经济学

> 期待 人工智能经济学 / 大模型经济学 ...

[原始论文](https://news.microsoft.com/download/archived/presskits/cloud/docs/The-Economics-of-the-Cloud.pdf)

[原始blog](https://blogs.microsoft.com/on-the-issues/2010/11/11/economics-of-the-cloud/)

[markdown文字版 by claude sonnet 4.5](/posts/2025-11-22-economics-of-the-cloud/)

[markdown文字中文版 by claude sonnet 4.5](/posts/2025-11-22-economics-of-the-cloud/)


### 选择这篇2010年论文的原因：

本月早些时候，微软CEO萨提亚·纳德拉（Satya Nadella）在发送给微软高层的备忘录中提到，他已邀请Rolf Harms担任人工智能经济学顾问，以协助公司业务的转型。

领英页面显示，Harms已在微软供职18年，先后担任“负责企业策略的总经理”、“负责云和AI策略的总经理”以及“云和AI业务的副总裁”。

Harms曾在2010年撰写白皮书《云计算的经济学》（Economics of the Cloud），该文章曾引发微软内部的深刻反思，并为公司日后在云计算领域的成功铺平道路。

纳德拉备忘中表示，Harms在2010年撰写的那份文件“对我们如何彻底重塑商业模式产生了深远影响”——这份白皮书后来被视为云计算发展史上的分水岭。

据纳德拉回忆，当时微软内部曾有人抱怨，称Harms是在“往组织里扔炸弹”。当时Harms的回应是：“这些炸弹本来就在那里，我只是帮你们把它们找出来。”

文中通过数据分析证明，即便存在安全性和可用性方面的担忧，客户最终仍会转向大规模云服务以降低成本，从而为微软的云投资提供了坚实的依据。

纳德拉表示：“这正是当下我们所需要的态度——因为我们的业务正在变得更加资本密集、更加依赖知识。”

纳德拉在备忘录中写道：“我们需要在公司内部迅速重新审视AI的经济模式——正如当年我们为云业务所做的一样，打造一个全新的AI工厂，以及一系列Copilot与智能代理，从而推动AI在整个技术栈中的广泛传播与应用。”

简而言之，纳德拉认为，微软需要为AI时代彻底重塑其商业模式。目前，AI企业正面临一个问题：大规模的基础设施投入是否真的能带来回报？

今年早些时候，微软曾放缓过AI方面的开支，引发了市场对这一问题的担忧。不过在最近几周，微软又通过与OpenAI和Anthropic的大额新交易再次加大了投入。

这样的局面与云计算发展的早期阶段非常相似。当时，大型科技公司同样投入巨资建设数据中心，但回报充满不确定性，一些观察人士也曾担心客户是否会接受这项新技术。

纳德拉写道，AI同样需要一次类似的“重启”。因此，他扩大了Harms的权力，让他与自己及最高管理层密切合作，就如何适应AI的新经济模式提供建议，这些建议可能涵盖从基础设施到平台技术、再到应用层的方方面面。

纳德拉还提到，Harms的“新职责范围将不再仅限于AI基础设施，我们将采取全新方法，深入理解在这场转型过程中，现有类别将如何被重塑、新类别将如何诞生”。

## 云计算经济学

**2010年11月**

**微软公司**

---

### 摘要

计算正在经历从客户端/服务器到云计算的地震式转变,这一转变在重要性和影响力上类似于从大型机到客户端/服务器的转型。关于这个新时代在未来几年将如何演变,业界众说纷纭,IT领导者迫切需要对行业发展方向有清晰的认识。我们相信,形成这种认识的最佳方式是理解驱动长期趋势的基本经济学原理。在本文中,我们将通过深入建模来评估云计算的经济学。然后,我们使用这个框架来更好地理解长期的IT格局。

**联系方式:**
- Rolf Harms (rolfh@microsoft.com)
- Michael Yamartino (michael.yamartino@microsoft.com)

---

### 目录

1. [引言](#1-引言)
2. [云计算经济学](#2-云计算经济学)
   - 2.1 [供给侧规模经济](#21-供给侧规模经济)
   - 2.2 [需求侧规模经济](#22-需求侧规模经济)
   - 2.3 [多租户规模经济](#23-多租户规模经济)
   - 2.4 [整体影响](#24-整体影响)
   - 2.5 [利用云计算经济学](#25-利用云计算经济学)
3. [影响](#3-影响)
   - 3.1 [机遇与障碍](#31-机遇与障碍)
   - 3.3 [私有云](#33-私有云)
   - 3.4 [成本权衡](#34-成本权衡)
   - 3.5 [当前的平衡之道](#35-当前的平衡之道权衡私有云的收益与成本)
   - 3.6 [长远视角:随时间推移的云转型](#36-长远视角随时间推移的云转型)
4. [云之旅](#4-云之旅)

---

### 1. 引言

#### 无马马车综合症

当汽车在20世纪初出现时,人们最初称之为"无马马车"。可以理解的是,人们起初持怀疑态度,他们通过几个世纪以来占主导地位的范式——马车的视角来看待这项发明。最初的汽车看起来也与马车非常相似(只是没有马),因为工程师最初未能理解新范式的新可能性,比如为更高速度或更大安全性而设计。令人难以置信的是,工程师在早期车型中一直设计马鞭架,直到意识到它不再必要。

最初,人们普遍未能充分理解新范式。银行声称,"马会一直存在,但汽车只是新奇事物,一时的时尚"。即使是汽车的早期先驱也没有完全理解他们的工作可能对世界产生的潜在影响。当被认为是汽车发明者的戴姆勒试图估计长期汽车市场机会时,他得出结论,由于汽车的高成本和能干司机的短缺,永远不会有超过100万辆汽车[^1]。

到20世纪20年代,汽车数量已经达到800万辆,今天有超过6亿辆汽车——证明戴姆勒错了数百倍。**早期先驱未能意识到的是,汽车运营成本和复杂性的深刻降低,以及其在日常生活中重要性的急剧增加,将压倒先前的限制,并将汽车带给大众。**

#### 云计算转型

今天,IT正在经历类似的变化:**从客户端/服务器到云的转变**。云不仅承诺更便宜的IT,还承诺更快、更容易、更灵活和更有效的IT。

就像在汽车行业的早期一样,目前很难看到这个新范式将把我们带到哪里。**本白皮书的目标是帮助建立一个框架,使IT领导者能够规划云转型**[^2]。我们在分析中采取长期观点,因为这是评估可能持续数十年的决策和投资时的先决条件。因此,我们专注于云的经济学,而不是特定技术或其他驱动因素(如组织变革),因为经济学通常能更清楚地理解这种性质的转型。

#### 论文结构

- **第2节**:我们概述云的基本经济学,重点关注其与客户端/服务器真正不同的地方
- **第3节**:我们评估这些经济学对IT未来的影响,讨论积极影响和现有障碍
- **第4节**:我们讨论IT领导者在踏上云之旅时需要考虑的重要事项

---

### 2. 云计算经济学

#### 概述

经济学是塑造行业转型的强大力量。今天关于云的讨论很大程度上集中在技术复杂性和采用障碍上。虽然我们承认这些问题确实存在且很重要,但从历史上看,**基本经济学对中断的方向和速度有更强的影响**,因为技术挑战会通过我们已经习惯的快速创新得到解决或克服。

##### 历史背景

**在大型机时代**,客户端/服务器最初被视为"玩具"技术,不能作为大型机的可行替代品。然而,随着时间的推移,客户端/服务器技术找到了进入企业的途径。

**对于虚拟化技术**,当首次提出时,应用程序兼容性问题和潜在的供应商锁定被视为采用障碍。然而,20%到30%节省的基本经济学[^3]迫使CIO克服这些担忧,采用迅速加速。

#### 云技术基础

云服务的出现再次从根本上改变了IT的经济学。云技术:

- **标准化和池化** IT资源
- **自动化**今天手动完成的许多维护任务
- 促进**弹性消费**
- 支持**自助服务**
- 提供**按需付费定价**

#### 三种规模经济来源

云允许将核心IT基础设施引入大型数据中心,在三个领域利用显著的规模经济:

1. **供给侧节省** - 大规模数据中心(DC)降低每台服务器的成本
2. **需求侧聚合** - 聚合计算需求平滑总体变异性,允许服务器利用率提高
3. **多租户效率** - 当转向多租户应用模型时,增加租户数量(即客户或用户)降低每个租户的应用管理和服务器成本

---

### 2.1 供给侧规模经济

#### 结合大型机和客户端/服务器的优点

云计算结合了大型机和客户端/服务器计算的最佳经济特性:

**大型机时代:**
- 以显著的规模经济为特征
- 高前期成本
- 需要专业人员
- 随着计算能力(MIPS)的增加,成本迅速下降
- 只有大型中央IT组织才能证明投资的合理性
- 资源利用率优先于最终用户敏捷性

**客户端/服务器时代:**
- 大大降低了最低购买单位
- 资源变得更容易操作和维护
- 显著降低了提供IT服务的准入门槛
- 根本改善了最终用户敏捷性
- **权衡**:显著的利用率损失
- **当前状态**:数据中心充斥着仅以5%-10%利用率运行的服务器[^4]

**云计算:**
- 不是回到大型机时代
- 提供**超过**大型机的规模经济和效率
- 加上**超越**客户端/服务器技术所提供的模块化和敏捷性
- **消除了**效率和敏捷性之间的权衡

#### 供给侧规模经济的来源

##### 1. 电力成本

- 电力成本正在迅速上升,成为**总拥有成本(TCO)的最大组成部分**[^5]
- 目前占TCO的**15%-20%**
- **能源使用效率(PUE)**[^6]在大型设施中往往明显低于小型设施
- 小型数据中心必须支付当地现行费率
- 大型提供商可以支付**不到全国平均费率的四分之一**,通过:
  - 将数据中心设在电力供应便宜的地方
  - 谈判批量购买协议[^7]
- 拥有多个数据中心的运营商可以利用电价的**地理差异**

##### 2. 基础设施人力成本

- 云计算通过**自动化重复性管理任务**,在任何规模上都显著降低了人力成本
- 较大的设施可以比较小的设施进一步降低成本
- **传统企业**:一个系统管理员可以服务大约**140台服务器**[^8]
- **云数据中心**:同一管理员可以服务**数千台服务器**
- 允许IT员工专注于**更高价值的活动**:
  - 构建新功能
  - 处理每个IT部门都面临的长期用户请求队列

##### 3. 安全性和可靠性

- 经常被认为是公有云采用的潜在障碍
- 对安全性和可靠性的需求增加导致**规模经济**,因为:
  - 所需投资水平基本固定
  - 大型商业云提供商通常能够更好地运用**深厚的专业知识**
- 结果:云系统可以比典型的企业IT部门**更安全、更可靠**

##### 4. 购买力

- 大型数据中心的运营商可以获得**高达30%的硬件购买折扣**
- 通过**标准化有限数量的硬件和软件架构**实现

**历史背景:**
- 大型机时代:10多种不同的架构共存
- 客户端/服务器:近十几种UNIX变体、Windows Server OS、x86和RISC架构
- 在异构环境中难以实现大规模购买力
- 云:基础设施同质性实现规模经济

#### 未来的规模经济

该行业正处于**以前所未有的规模建设数据中心的早期阶段**。最近大型数据中心项目的例子:

| 公司 | 位置 | 成本(百万美元) | 面积(平方英尺) |
|------|------|----------------|----------------|
| Internet Villages (2009年7月) | 苏格兰安南代尔 | 1,600 | 3,000,000 |
| 国家安全局 (2009年7月) | 犹他州威廉姆斯营 | 2,000 | 1,000,000 |
| Lockerbie数据中心 (2009年12月) | 苏格兰洛克比 | 1,500 | N/A |
| 微软 (2009年9月) | 伊利诺伊州芝加哥 | 500 | 700,000 |
| I/O数据中心 (2009年6月) | 亚利桑那州凤凰城 | N/A | 538,000 |
| 苹果 (2009年5月) | 北卡罗来纳州梅登 | 1,000 | 500,000 |
| 微软 (2010年6月) | 爱尔兰都柏林 | 500 | N/A |
| 美国社会保障局 (2009年2月) | 马里兰州巴尔的摩 | 400 | N/A |
| Facebook (2010年2月) | 俄勒冈州普赖恩维尔 | N/A | 307,000 |
| 下一代数据 (2010年3月) | 威尔士卡迪夫 | 301 | N/A |

这些超大型数据中心的大规模聚合将带来:
- 大量持续的研发投入以提高运营效率
- 为客户提供更高的效率
- 大规模数据中心的提供商(运营数据中心是其主要业务目标)比在企业内部运营的小型数据中心更有可能从中受益

---

### 2.2 需求侧规模经济

#### 理解利用率经济学

IT的总成本不仅由**容量成本**决定,还由**容量被有效利用的程度**决定。

我们需要评估需求聚合对实际使用资源(CPU、网络和存储)成本的影响[^9]。

#### 传统的非虚拟化数据中心

- 每个应用程序/工作负载通常在自己的物理服务器上运行[^10]
- 服务器数量随服务器工作负载数量**线性扩展**
- 服务器的利用率传统上极低:约**5%到10%**[^11]

#### 虚拟化

- 使多个应用程序能够在单个物理服务器上运行
- 每个应用程序在其优化的操作系统实例中运行
- **主要好处**:需要更少的服务器来承载相同数量的工作负载
- **问题**:这如何影响规模经济?

#### 可变工作负载的现实

工作负载**随时间高度可变**,通常:
- 一分钟需要大量资源
- 下一分钟几乎不需要

这为通过**需求侧聚合和多样化提高利用率**打开了机会。

#### 五种变异性来源

我们区分五种变异性来源并评估如何减少它们:

##### 1. 随机性

**特征:**
- 最终用户访问模式包含一定程度的随机性
- 例如:人们在不同时间检查电子邮件
- 必须建立容量缓冲区,以应对许多人同时执行特定任务的可能性

**云解决方案:**
- 如果服务器被池化,这种变异性可以减少
- 例如:Exchange Server显示随时间推移的随机CPU利用率模式

##### 2. 时段模式

**特征:**
- 人们行为中的每日循环周期
- 消费者服务往往在晚上达到峰值
- 工作场所服务往往在工作日达到峰值
- 必须建立容量以应对每日峰值
- 在一天的其他时间,容量闲置,导致利用率低

**云解决方案:**
- 在同一台服务器上为**多个时区**运行相同的工作负载
- 在同一台服务器上运行具有**互补时段模式**的工作负载
  - 例如:消费者服务和企业服务

**示例数据**(24小时内的搜索量):
- 英国搜索量在英国工作时间达到峰值
- 日本搜索量在日本工作时间达到峰值
- 通过在同一基础设施上运行两者,利用率得到平滑

##### 3. 行业特定变异性

**特征:**
- 由行业动态驱动
- 零售公司:假日购物季节激增
- 美国税务公司:4月15日前达到峰值
- 行业变异性类型:
  - **周期性和可预测的**:税季、奥运会
  - **不可预测的**:重大新闻事件
- 共同结果:为预期峰值(加上误差范围)建立容量
- 这些容量的大部分时间处于闲置状态

**云解决方案:**
- 行业变异性存在强大的多样化收益

**示例数据:**

| 公司 | 峰值流量/平均流量 |
|------|-------------------|
| 税务服务 | 10x |
| 一般零售 | 4x |
| 体育(NFL) | 2.5x |
| 旅游(航空公司、酒店) | 1.5x |
| 新闻 | 1.5x – 2.0x |

##### 4. 多资源变异性

**特征:**
- 计算、存储和输入/输出(I/O)资源通常以**捆绑包**形式购买
- 服务器包含一定数量的:
  - CPU(计算能力)
  - 存储
  - I/O(网络或磁盘访问)
- 不同的工作负载有不同的资源配置文件:
  - **搜索**:大量CPU,相对较少的存储或I/O
  - **电子邮件**:大量存储,少量CPU

**当前方法的局限性:**
- 可以通过购买针对CPU或存储优化的服务器来调整容量
- 仅在有限程度上解决了问题
- 会降低灵活性
- 从容量角度来看可能不经济
- 除非采用工作负载多样化,否则资源会被闲置

**云解决方案:**
- 将具有**互补资源配置文件**的工作负载一起运行
- 优化不同工作负载类型的整体资源利用率

##### 5. 不确定的增长模式

**特征:**
- 预测未来计算资源需求的困难
- 使容量上线的交付周期长
- 导致利用率低
- 对于初创公司:有时被称为**"TechCrunch效应"**
- 企业和小型企业都需要提前获得IT投资批准
- 大型私营公司面临这一挑战:公司提前**6到12个月**计划采购

**影响:**
- 基于建模:对于拥有多达1000台服务器的企业,服务器**过度配置30%到40%**(相对于公有云服务)
- 对于较小的公司(例如互联网初创公司):影响**更大**

**云解决方案:**
- 通过在多个客户之间的工作负载之间进行多样化
- 一些工作负载的高于预期的需求被其他工作负载的低于预期的需求抵消

#### 需求聚合的理论影响

我们建模了随着服务器数量增加,需求的**随机变异性**对服务器利用率的理论影响[^12]。

**主要发现:**
- 理论上,**1,000台服务器**的池可以在约**90%的利用率**下运行而不违反其SLA
- 这仅在以下假设情况下成立:
  - 随机变异性是唯一的变异性来源
  - 工作负载可以在物理服务器之间即时迁移而不中断
- 随着规模的增加,**更高水平的正常运行时间**(在SLA中定义)变得更容易实现

**模型假设:**
- 蒙特卡罗模拟不同规模的数据中心
- 服务于许多随机工作负载
- 工作负载类似于假设的Web使用模式
- 连续添加工作负载,直到服务器资源的预期可用性下降到:
  - 99.9%的正常运行时间,或
  - 99.99%的正常运行时间
- 最大工作负载数量决定最大利用率

#### 时段变异性减少

云将能够减少时段变异性,程度取决于它们在**地理位置和工作负载类型之间的多样化**。

**在普通组织内:**
- 高峰IT使用率可以是日平均值的**两倍**
- 即使在大型多地域组织中:
  - 大多数员工和用户居住在相似的时区
  - 使他们的日常周期接近同步
- 大多数组织没有相互抵消的工作负载模式
  - 例如:工作时间内的电子邮件、网络和事务处理
  - 不会被午夜同样活跃的工作流所取代

**云优势:**
- 汇集不同类型的组织和工作负载可以抵消峰值和低谷

#### 行业变异性

导致整个公司内**高度相关的峰值和低谷**。

**例子:**
- 零售公司的大多数系统将在假日季节达到峰值容量:
  - Web服务器
  - 事务处理
  - 支付处理
  - 数据库

**数据显示**许多不同行业的行业变异性,峰值范围从**平均使用量的1.5倍到10倍**[^13]。

#### 多资源多样化

微软服务(如Windows Live Hotmail和Bing)通过以下方式利用**多资源多样化**:
- 分层不同的子服务
- 优化具有不同资源配置文件(CPU密集型或存储密集型)的工作负载

**注意:** 很难量化这些好处,因此我们没有在模型中包含多资源多样化。

#### 增长模式变异性

一些**不确定增长模式变异性**可以通过以下方式减少:
- 硬件标准化
- 准时采购
- 虽然可能不完全

#### 未来变异性增加

我们隐含假设变异性程度在我们迁移到云时保持不变。实际上,**变异性将显著增加**,这将进一步增加规模经济。

**变异性增加的两个原因:**

##### 1. 对性能的更高期望

**当前状态:**
- 用户已经习惯了资源限制
- 用户已经学会与之共存
- 例子:
  - 安排复杂计算在夜间运行
  - 避免多次模型迭代
  - 放弃耗时且昂贵的供应链优化

**云业务模型:**
- 为**1台机器运行1,000小时**支付的费用与为**1,000台机器运行1小时**支付的费用相同
- 今天:用户可能会等待1,000小时或放弃项目
- 在云中:选择1,000台机器几乎没有额外成本

**对变异性的影响:**
这将对变异性产生**巨大影响**。

**现实世界例子:皮克斯动画工作室**
- 在Windows Azure上运行计算机动画渲染过程
- 每一帧在单个处理器上需要**8小时**渲染
- 渲染整部电影需要**272年**
- 他们的回应:"我们没有那么有耐心"
- 使用Azure:根据需要快速完成工作
- 结果:皮克斯在按需渲染时对Azure的使用出现**巨大峰值**

##### 2. 批处理将变为实时

**当前状态:**
- 许多流程是批处理驱动的
- 例如:在线零售商的库存可用性

**未来状态:**
- 将转向**实时**
- 以前顺序进行的多阶段流程现在将**同时**发生
- 例如:制造公司可以:
  - 盘点库存
  - 检查订单积压
  - **同时**订购新供应品

**影响:**
这将**放大利用率变异性**。

#### 通过定价进行需求管理

**关键洞察:**
即使是最大的公有云也无法分散**所有变异性**;市场层面的变异性可能仍然存在。

**解决方案:复杂定价**
- 类似于电力市场
- 可以激励客户将需求从高利用率时段转移到低利用率时段

**电力市场示例:**
- 全天可变定价
- 标准固定价格作为基准
- 高峰时段(夏季下午)价格更高
- 非高峰时段(秋季、冬季、春季、夜间)价格更低

**额外好处:**
- 较低的价格由于**需求的价格弹性**刺激客户的额外使用
- 需求管理将进一步增加云的经济效益

---

### 2.3 多租户规模经济

#### 理解多租户

前面描述的供给侧和需求侧规模经济可以**独立于应用架构**实现,无论是:
- 传统的纵向扩展或横向扩展
- 单租户或多租户

然而,还有另一个重要的规模经济来源,只有在**应用程序被编写为多租户应用程序时**才能利用。

#### 单租户与多租户

**单租户方法:**
- 为每个客户运行一个应用程序实例
- 用于本地应用程序
- 用于大多数托管应用程序(例如,Microsoft Office 365的专用实例)

**多租户方法:**
- 多个客户**同时**使用应用程序的**单个实例**
- 例如:共享的Office 365

#### 多租户的两个经济效益

##### 1. 固定应用人力在大量客户中摊销

**单租户实例:**
- 每个客户为自己的应用程序管理付费
- 应用程序管理包括:
  - 与更新和升级管理相关的人力
  - 事件解决
- 相同的活动(例如应用软件补丁)**执行多次** - 每个实例一次

**多租户实例(例如Office 365-S):**
- 成本在**大量客户之间共享**
- 使每个客户的应用人力成本**趋向于零**
- 可以导致**总成本的有意义降低**,特别是对于复杂的应用程序

**检查的数据:**
- 客户
- Office 365-D(专用)
- Office 365-S(共享)

##### 2. 固定的服务器利用率组件在大量客户中摊销

**开销问题:**
对于每个应用程序实例,都有一定数量的**服务器开销**。

**微软IT部门的例子:**
- 日内变异性看似减弱:峰值和谷底之间仅**增加16%**
- 与实际用户访问变异性相比
- 由**应用程序和运行时开销**引起,全天保持恒定

**多租户解决方案:**
- 通过转向具有单个实例的多租户模型
- 这种资源开销可以在**所有客户之间摊销**

**当前状态:**
- 检查了Office 365-D、Office 365-S和Microsoft Live@edu数据
- 从其他变异性中分离出这种影响在技术上具有挑战性
- 其他变异性包括:
  - 用户数量
  - 服务器利用率
  - 应用程序的架构差异
- **因此**:目前在我们的模型中假设这种效应没有好处

#### 实现多租户

**完全多租户应用程序:**
- 完全编写以利用这些好处

**部分多租户:**
- 通过利用云平台提供的共享服务实现
- 使用的共享服务越多,应用程序从多租户规模经济中受益越大

---

### 2.4 整体影响

#### 成本扩展模型

三个因素的结合导致**强大的规模经济**:
1. 服务器容量的供给侧规模经济(在更多服务器上摊销成本)
2. 工作负载的需求侧聚合(减少变异性)
3. 多租户应用模型(在多个客户之间摊销成本)

为了估计规模,我们建立了一个**成本扩展模型**,估计成本的长期行为。

#### 模型结果

**测试场景:** 利用传统服务器10%的工作负载

**关键发现:**
与1,000台服务器的数据中心相比,**100,000台服务器的数据中心**的**总拥有成本(TCO)低80%**。

**可视化表示:**
- 随着服务器数量的增加,每台服务器的成本急剧下降
- 从100到10,000台服务器的减少最为显著
- 继续减少到100,000台服务器
- 标记为"80% TCO降低"

#### 对IT预算的影响

**问题:** 云经济学将对IT预算产生什么影响?

**当前IT支出分解:**

| 类别 | 百分比 |
|------|--------|
| 基础设施 | 53% |
| 现有应用维护 | 36% |
| 新应用开发 | 11% |

**云如何影响每个类别:**

##### 基础设施(超过50%的支出)
- **受影响于:**供给侧和需求侧节省
- 占总支出的一半以上

##### 现有应用维护(约1/3的支出)
- 包括:
  - 更新和补丁人力
  - 最终用户支持
  - 支付给供应商的许可费
- **由以下解决:**多租户效率因素

##### 新应用开发(约11%的支出)
- 即使被视为IT创新的方式
- IT领导者通常希望**增加这方面的支出**
- **云优势:**经济效益将通过释放预算空间来实现这一点

**注意:** 新应用开发成本仅包括设计和编写应用程序的成本,不包括在新基础设施上托管它们的成本。添加这些成本会导致其他地方看到的80%/20%的分配。[^14]

---

### 2.5 利用云计算经济学

#### 挑战

利用上述描述的好处在当今技术条件下**并非易事**。

**历史类比:**
正如工程师在汽车早期必须从根本上重新思考设计一样,开发人员也必须重新思考应用程序的设计。

**关键挑战:**
- 多租户对于开发人员甚至复杂的IT部门来说通常难以自行实现
- 需求侧聚合很复杂
- 如果做得不正确,可能导致:
  - 大幅提高开发应用程序的成本(从而至少部分抵消了新应用开发预算空间的增加)
  - 仅捕获前面描述的节省的一小部分

**最佳方法因以下而异:**
- 打包应用
- 新/定制应用

#### 打包应用程序

##### 虚拟化打包应用程序

**当前方法:**
- 虚拟化打包应用程序并将其移动到云虚拟机
- 例如:虚拟化Exchange

**局限性:**
这种解决方案**远非理想**,无法捕获全部好处。

**为什么?两个原因:**

**1. 可扩展性限制**
- 设计为在单个服务器上运行的应用程序不会轻易扩展
- 需要大量额外编程才能添加:
  - 负载均衡
  - 自动故障转移
  - 冗余
  - 主动资源管理
- **结果:**限制了它们聚合需求和提高服务器利用率的能力

**2. 不是为多租户设计的**
- 传统的打包应用程序不是为多租户编写的
- 简单地将它们托管在云中并不能改变这一点

##### 打包应用的最佳方法

**使用SaaS产品**,如Office365,它们已经:
- 为横向扩展而设计
- 为多租户而设计
- 旨在获取全部好处

#### 新/定制应用程序

##### 基础设施即服务(IaaS)

**能力:**
- 可以帮助获取现有应用程序的一些经济效益

**局限性:**
- 有点像**"无马马车"**
- 底层平台和工具不是专门为云设计的

**完整的云优势:**
只能通过在**智能资源管理方面进行重大投资**才能适当地解锁。

**资源管理器要求:**
必须同时理解:
- 资源的状态(网络、存储和计算)
- 正在运行的应用程序的活动

##### 平台即服务(PaaS)

**对于新应用:** PaaS最有效地获取经济效益。

**PaaS提供:**
- 共享服务
- 高级管理
- 自动化功能

**开发者优势:**
允许开发人员直接专注于:
- 应用逻辑
- 而不是设计其应用程序以进行扩展

##### 现实世界例子:Animoto

**背景:**
一家使用基础设施即服务(IaaS)实现扩展的初创公司

**初步成功:**
- 在短短**3天**内为其容量增加了**3,500多台服务器**
- 为超过**75万新用户**提供服务

**发现的问题:**
- 他们支付的很大一部分资源经常**处于闲置状态**
- 通常超过**50%**,即使在所谓的弹性云中

**解决方案:**
- 重新构建了他们的应用程序
- 最终将运营成本降低了**20%**

**关键教训:**
虽然Animoto是云成功案例,但只有在**对智能资源管理进行投资**之后,他们才能够利用云的全部好处。

**PaaS优势:**
PaaS将**"开箱即用"**地提供许多这些好处,无需任何额外调整。

#### 技术栈比较

**传统IT:**
- 应用程序
- 数据
- 运行时
- 中间件
- 操作系统
- 虚拟化
- 服务器
- 存储
- 网络

**IaaS(基础设施即服务):**
- **客户管理:** 应用程序、数据、运行时、中间件、操作系统、虚拟化
- **提供商管理:** 服务器、存储、网络

**PaaS(平台即服务):**
- **客户管理:** 应用程序、数据
- **提供商管理:** 运行时、中间件、操作系统、虚拟化、服务器、存储、网络

**SaaS(软件即服务):**
- **提供商管理:** 所有(应用程序、数据、运行时、中间件、操作系统、虚拟化、服务器、存储、网络)

---

### 3. 影响

在本节中,我们将讨论:
- 前面描述的云经济学的影响
- 私有云解决一些云采用障碍的能力
- 评估公有云和私有云之间的成本差距

---

### 3.1 机遇与障碍

#### 对创新的影响

第2节中描述的经济学将对IT产生**深远影响**。

**当前问题:**
许多IT领导者今天面临的问题是,**预算的80%用于"维持灯光"**:
- 维护现有服务
- 维护基础设施
- 很少有资源可用于:
  - 创新
  - 解决每个IT部门面临的永无止境的新业务和用户请求队列

**云计算承诺:**
- 将释放大量资源
- 可以重新分配到创新

**历史先例:**
对IT等通用技术的需求历史上已被证明非常具有**价格弹性**。

**例子:存储**
- 2006年:~$110/GB → ~200 EB总出货容量
- 2014年:~$10/GB → ~900 EB总出货容量
- 随着价格下降,总出货容量显著增加

**结果:**
由于云经济学,许多以前成本过高的IT项目现在将变得可行。

#### 创新的四个关键驱动因素

较低的TCO只是将导致IT内创新水平更新的关键驱动因素之一:

##### 1. 弹性是游戏规则改变者

**原则:**
在云中,租用**1台机器1,000小时**几乎等同于租用**1,000台机器1小时**。

**这使得:**
- 用户和组织能够快速完成以前因成本或时间限制而被禁止的复杂任务
- 能够几乎即时地**扩大和缩小**资源强度
- 实现**新型实验和创业**

##### 2. 消除资本支出

**好处:**
- 显著降低项目的**风险溢价**
- 允许更多实验
- 降低**启动运营**的成本
- 降低**失败或退出**的成本

**例子:**
如果应用程序不再需要某些资源,可以**停用而无需进一步支出或核销**。

##### 3. 自助服务配置

**旧方式:**
通过复杂的IT采购和审批链配置服务器

**新方式:**
简单的Web门户

**好处:**
- 降低消费模型中的摩擦
- 实现快速配置和集成新服务
- 允许项目以以下方式完成:
  - 更少的时间
  - 更少的风险
  - 比以前更低的管理开销

##### 4. 降低复杂性

复杂性一直是IT创新的**长期抑制因素**。

**从最终用户角度:**
- SaaS为**用户友好软件**设定了新标准

**从开发者角度:**
- 平台即服务(PaaS)大大简化了编写新应用程序的过程
- 类似于汽车如何通过消除(例如)照顾马匹的需要来大大降低了运输的复杂性

#### IT提供的增值

这些因素将**显著增加**IT提供的增值:

**弹性使以下应用成为可能:**
- 收益管理
- 复杂事件处理
- 物流优化
- 蒙特卡罗模拟
- 这些工作负载表现出对IT资源的**几乎无限的需求**

**结果:**
- 大幅改善的体验
- 包括以下场景:
  - 实时商业智能分析
  - 大众的HPC

#### 当前对云计算的担忧

**调查结果显示重大担忧:**

**主要担忧**(提及次数):
1. **安全和隐私** - 169次提及
2. **性能** - 58次提及
3. **技术不成熟** - 56次提及
4. **监管合规** - 53次提及
5. **集成** - 43次提及
6. **锁定/切换成本** - 32次提及
7. **成本/ROI** - 26次提及
8. **正常运行时间** - 13次提及
9. **技能** - 7次提及

#### 详细担忧分析

##### 安全和隐私

**挑战:**
- CIO必须能够向其CEO和其他高管报告公司数据如何保持私密和安全
- 财务和战略上重要的数据和流程通常受到复杂安全要求的保护
- 遗留系统通常经过**高度定制**以实现这些目标
- 迁移到云架构可能具有**挑战性**

**当前状态:**
- 对云的内置标准化安全功能的经验仍然有限
- 许多CIO在这方面对遗留系统仍然更有信心

##### 成熟度和性能

**挑战:**
云要求CIO**信任他人**提供可靠和高可用的服务。

**关键区别:**
- 与本地中断不同,云中断通常**高度可见**
- 可能增加担忧

##### 合规和数据主权

**挑战:**
- 企业受到内部和外部(例如IRS、SEC)的审计和监督
- 许多国家的公司有**数据主权要求**,严格限制他们可以托管数据服务的位置

**CIO提出的问题:**
- 哪些云可以遵守这些系统?
- 需要做什么才能使它们合规?

#### 解决担忧

虽然今天的云可以解决许多这些担忧,但担忧仍然存在,并促使IT领导者探索**私有云**,作为在解决这些问题的同时获得云好处的一种方式。

接下来,我们将更详细地探讨这一点,并评估潜在的权衡。

---

### 3.3 私有云

#### 分类:公有云与私有云

**微软根据以下标准区分公有云和私有云:**
IT资源是在**许多不同组织之间共享**(公有云)还是**专用于单个组织**(私有云)。

#### 云方法比较

##### 共同好处(所有云方法)

与传统虚拟化数据中心相比,私有云和公有云都受益于:
- **自动化管理**(以节省重复性人力)
- **同质硬件**(以降低成本和提高灵活性)

##### 关键区别

由于公有云的广泛共享性质,私有云和公有云之间的关键区别是它们可以**池化需求的规模和范围**。

#### 传统虚拟化数据中心

**池化范围:**
- 通常允许在**现有组织边界内**池化资源
- 企业IT组虚拟化其工作负载
- 部门可能会或可能不会这样做

**获得的好处:**
- 可以分散一些:
  - 随机变异性
  - 时段变异性(特别是如果公司在全球有办公室)
  - 工作负载特定的变异性

**局限性:**
- 池的大小限制了好处
- 在一个虚拟机到另一个虚拟机之间移动负载的困难
- 硬件配置缺乏同质性加剧了这一问题
- 限制了获取全部好处的能力

**结果:**
这是即使虚拟化数据中心仍然遭受**低利用率**的原因之一。

**没有应用模型变更:**
构建应用的复杂性没有降低。

#### 私有云

**超越虚拟化:**

**资源池化:**
- 资源现在在**整个公司**而不是按组织单位池化[^15]
- 工作负载在物理服务器之间无缝移动以确保最佳效率和可用性

**好处:**
- 进一步减少了以下的影响:
  - 随机变异性
  - 时段变异性
  - 工作负载变异性

**应用开发:**
- 新的云优化应用模型(平台即服务,如Azure)实现:
  - 更高效的应用开发
  - 更低的持续运营成本

#### 公有云

**与私有云具有所有相同的架构元素**,加上:

**大规模优势:**
- 在**所有变异性来源**上发挥大规模作用

**独特能力:**
- **唯一方式**分散:
  - 行业特定的变异性
  - 时段变异性的完整地理元素
- 发挥**多租户好处**

#### 私有云如何解决采用担忧

私有云可以解决前面提到的一些采用担忧:

##### 安全和隐私

**通过拥有专用硬件:**
- 更容易引入企业防火墙
- 可能缓解对安全和隐私的担忧

##### 监管、合规和主权

**将私有云引入本地:**
- 可以更容易地解决这些担忧
- 特别是那些跨越管辖边界的服务引起的担忧

**决策标准:**
在这些担忧在IT领导者的决策中占很大比重的情况下,对私有云的投资可能是最佳选择。

##### 私有云不解决的担忧

**私有云与公有云在以下方面没有真正区别:**
- 成熟度和性能

**理由:**
- 公有云和私有云技术正在同步发展
- 将一起成熟
- 公有和私有形式都将提供各种性能级别
- 几乎没有理由期望一个会比另一个有优势[^16]

---

### 3.4 成本权衡

#### 公有云的概念优势

虽然从之前的讨论中应该清楚,**从概念上讲,公有云具有最大的捕获多样化好处的能力**,但我们需要更好地了解规模。

#### 多样化好处比较

**公有云**解决所有变异性来源:
- ✓ 随机
- ✓ 时段
- ✓ 行业
- ✓ 多资源

**私有云**只能解决一个子集:
- ✓ 随机
- ~ 时段(有限)
- ✗ 行业
- ~ 多资源(有限)

#### 成本模型结果

我们对所有这些因素进行了建模,输出如图22所示。

**模型显示两条曲线:**

**下曲线(公有云):**
- 与图15中显示的曲线相同
- 随着规模的增加,每台服务器的成本急剧下降

**上曲线(私有云):**
- 在每个规模点上成本都更高
- 由于:
  - 需求聚合的更大影响
  - 多租户效应

**规模考虑:**
- 全球规模的公有云可能会变得非常大:
  - 至少**100,000台服务器**的规模
  - 可能更大
- 组织私有云的规模将取决于:
  - 其对IT的需求
  - 其IT预算

#### 按组织规模的成本分析

##### 非常小的组织(<100台服务器)

**发现:**
与公有云相比,私有云**成本过高**。

**结论:**
这些小型组织或部门分享大规模云计算好处的唯一方式是**迁移到公有云**。

**成本溢价:**
中小企业的成本效益约为**40倍**

##### 大型组织(约1,000台服务器)

**发现:**
私有云是可行的,但伴随着**显著的成本溢价**。

**成本溢价:**
对于相同的服务单元,约为公有云成本的**10倍**。

**由于以下综合效应:**
- 规模
- 需求多样化
- 多租户

##### 私有云的额外考虑

**除了TCO增加之外:**

**需要前期投资:**
- 私有云需要前期投资来部署
- 投资必须适应峰值需求要求
- 涉及单独的预算和承诺
- **增加风险**

**公有云优势:**
- 通常可以完全按**按需付费**方式配置
- 不需要前期投资

---

### 3.5 当前的平衡之道:权衡私有云的收益与成本

#### 分析框架

我们绘制了公有云和私有云如何衡量的视图:

**纵轴:** 衡量公有云成本优势
- 从之前的分析:公有云具有固有的经济优势
- 部分取决于客户规模
- 气泡的垂直位置取决于服务器安装基础的规模

**横轴:** 代表组织对私有云的偏好

**气泡大小:** 反映每种类型公司的总服务器安装基础

**右下象限:** 代表私有云最具吸引力的领域
- 相对较低的成本溢价
- 高偏好

#### 当前状态分析

**绘制的细分市场:**

**高公有云偏好(左侧):**
- 中小企业(少于200台服务器) - 最大气泡
- 学术机构

**中等偏好:**
- 中型企业(200-1,500台服务器)
- 大型企业(1,500+台服务器)

**高私有云偏好(右侧):**
- 政府(分散) - 纵轴高位
- 政府(集中) - 阴影标记为"最可能的私有云候选者(当前状态)"

#### 重要说明

**这是一个简化的视图。**

IT在任何这些行业细分中都不是单一的。每个组织的IT运营都细分为**工作负载类型**,例如:
- 电子邮件
- ERP
- CRM
- 协作
- 其他

**每种工作负载类型都有:**
- 不同的敏感度水平
- 不同的规模

#### 云就绪工作负载(2010年调查数据)

CIO调查显示,对公有云解决方案的偏好目前**在工作负载之间差异很大**。

调查问题:*"在未来12-24个月内,请指出云产品是会增强本地产品还是完全取代它"*

**结果(按云就绪度排序):**

| 工作负载 | 用云增强 | 完全部署在云上 |
|---------|---------|---------------|
| CRM | ~40% | ~60% |
| LOB应用程序 | ~50% | ~50% |
| 企业门户 | ~45% | ~55% |
| 商业智能 | ~45% | ~55% |
| 个人生产力软件 | ~40% | ~60% |
| 消息应用程序 | ~45% | ~55% |
| 内容管理软件 | ~50% | ~50% |
| 数据存储 | ~50% | ~50% |
| 实用程序/管理软件 | ~45% | ~55% |
| 应用平台与开发 | ~50% | ~50% |
| 会议工具 | ~45% | ~55% |
| 安全软件 | ~50% | ~50% |
| 供应链 | ~75% | ~25% |
| ERP | ~85% | ~15% |

#### 应用组合的复杂性

**另一个因素:**

许多应用组合在过去**15-30年**中开发,并且**紧密交织在一起**。

**这特别适用于:**
- ERP和大型公司的相关自定义应用程序
- 具有更大应用组合的公司

**更"孤立"的应用:**
- 可能更容易部署在云中
- 例子:
  - CRM
  - 协作
  - 新的自定义应用

**集成需求:**
其中一些应用可能需要集成回当前的本地应用。

#### 避免"无马马车综合症"

在得出最终结论之前,我们需要确保**避免"无马马车综合症"**,并考虑沿两个轴(经济学和私有偏好)可能发生的转变。

---

### 3.6 长远视角:随时间推移的云转型

#### 长期愿景的重要性

**正如引言中指出的:**
在中断的早期阶段做出决策而没有对最终状态有清晰的认识是危险的。

**IT领导者需要:**
- 设计他们的架构时要考虑到长期愿景
- 考虑长期力量将如何影响框架上的位置

#### 预期的两个重要转变

我们预期将发生两个重要的转变:

##### 转变1:公有云的经济效益将随时间增长(向上转移)

**理由:**
- 随着越来越多的工作在公有云上完成
- 第2节中描述的规模经济将发挥作用
- 私有云的成本溢价将随时间增加
- 客户将越来越能够利用:
  - 供给侧节省
  - 需求侧节省
  - 多租户节省

**可视化表示:**
向上箭头显示沿纵轴的移动

##### 转变2:云采用障碍将开始下降(向左转移)

**理由:**
许多技术案例研究表明,随着时间的推移,对以下问题的担忧将得到解决:
- 兼容性
- 安全性
- 可靠性
- 隐私

**云也可能发生这种情况。**

**可视化表示:**
"随时间转移"箭头指向左侧
沿横轴向"增加舒适度、去中心化IT、新的仅公有服务"移动

#### 导致向左转移的因素

##### 云安全将发展

**当前状态:**
公有云处于相对早期的发展阶段,因此可靠性和安全性等关键领域自然会继续改善。

**改善证据:**
数据已经表明,**公有云电子邮件比大多数本地实施更可靠**。

**PaaS安全优势:**
云系统的自动修补和更新大大提高了所有数据和应用程序的安全性,因为大多数被利用的漏洞都利用了过时的系统。

**专家共识:**
许多安全专家认为,公有云不会不太安全没有根本原因;事实上,由于以下原因,它们可能会变得**比本地更安全**:
- 提供商必须对安全性进行严格审查
- 他们正在发展的深厚专业知识

##### 云将变得更合规

**合规要求类型:**
- 组织内部
- 行业
- 政府(例如,欧洲数据保护指令)

**当前挑战:**
在没有为企业需求设计的强大开发平台的情况下,目前可能难以在云中实现。

**未来展望:**
随着云技术的改进,以及合规要求适应云架构,云将继续变得更合规,因此对更多组织和工作负载可行。

**历史例子:电子签名**
- **互联网早期:**许多合同和文件不接受
- **随着技术改进:**
  - 身份验证和加密技术改进
  - 合规要求改变
- **今天:**大多数合同(包括开设银行账户和贷款的合同)都可以用电子签名签署

##### 大型中小企业/SaaS群体

**变革的强大力量:**

正在迅速增加对公有云依赖的大量客户群:
- 中小型企业(SMB)
- 软件即服务(SaaS)的消费者

**他们的影响:**
这个不断增长的群体将继续要求政府**使立法现代化**以适应向云的转变。

**结果:**
这种监管演变将使公有云成为大型企业更可行的替代方案,从而使细分市场沿横轴向公有云偏好移动。

##### 去中心化IT(也称为"流氓IT")将继续引领潮流

**历史模式:**

许多先前的技术转型**不是由CIO**而是由以下人员领导的:
- 部门
- 业务决策者
- 开发人员
- 最终用户
- 通常**不顾CIO的反对**

**例子:**

**PC和服务器:**
- 最初由最终用户和部门采用
- 在被企业IT政策正式接受之前

**移动电话:**
- 消费者采用正在推动IT支持这些设备

**云计算:**
我们看到**类似的模式**:
- 开发人员和部门已经开始使用云服务
- 通常不在IT组的知情下(因此得名"流氓云")

**为什么会发生这种情况:**

**1. 不耐烦**
- 许多业务用户不会等待他们的IT组为他们提供私有云
- 对于这些用户,**生产力和便利性往往胜过政策**

**2. 预算限制**
- 不断增加的预算限制可以导致用户甚至部门采用更便宜的公有云解决方案
- 无法从传统渠道负担得起

**现实世界例子:纽约时报**

当Derek Gottfrid想要:
- 处理纽约时报的所有**4TB**档案
- 在线托管它们

他在**纽约时报IT部门不知情**的情况下去了云。[^17]

**定价透明度的压力:**

公有云提供的前所未有的**定价透明度**将给CEO和CFO带来进一步压力,要求CIO迁移到公有云。

**对CIO的建议:**

CIO应该承认这些行为在中断早期很常见,并且:
- 快速开发和实施具有相同能力的私有云,或
- 采用在适当情况下将这些行为纳入IT标准的政策

##### 认知正在迅速变化

**证据:大型企业SaaS采用的强度**

作为认知变化的证明,表明即使是大型要求苛刻的企业也在沿横轴向左移动(即降低私有偏好)。

**历史转变:**

**就在几年前:**
- 很少有大型公司愿意将他们的电子邮件(及其包含的所有机密数据)转移到云模型

**今天:**
- 这正是正在发生的事情

**调查数据:**

**2007年SaaS采用:**
- 66% - 不使用SaaS且没有使用计划
- 34% - 目前正在使用或计划使用SaaS

**2010年SaaS采用:**
- 90% - 目前正在使用或计划使用SaaS
- 10% - 不使用SaaS且没有使用计划

**结果:**

随着积极的使用案例继续激发对云技术的更多兴趣,这个**良性循环将加速**,推动对云的更大兴趣和接受度。

#### 长期展望总结

**虽然今天确实存在云采用的真正障碍**,但随着时间的推移,这些障碍可能会减少。

**潜在的新障碍:**
虽然可能会出现新的、不可预见的公有云采用障碍,但随着云提供商释放我们在第2节中讨论的经济学好处,**公有云经济优势将随时间增强**。

**关键洞察:**

**对私有云的渴望**主要由以下驱动:
- 安全担忧
- 合规担忧
- 围绕**现有工作负载**

**但是:**

公有云的**成本效益和敏捷性**将实现**新工作负载**。

#### 汽车类比回顾

**汽车之所以取得巨大成功,不仅仅是因为:**
- 它们更快、更好
- 最终比马车更实惠

**整个运输生态系统必须改变:**
- 高速公路系统
- 驾驶员培训计划
- 准确的地图和标志
- 有针对性的安全法规
- 全球加油基础设施网络

**每个连续的发展都改善了汽车的价值主张。**

**行为变化:**
最后,人们的生活习惯甚至围绕汽车而改变:
- 导致20世纪中叶郊区的爆炸式增长
- 通过产生通勤职业阶层创造了对汽车的**"净新"需求**

**正反馈循环:**
这种行为变化代表了一个**巨大的正反馈循环**,不可避免地使汽车成为现代生活的必不可少、不可替代的组成部分。

#### 云的相似轨迹

**我们相信云将不仅仅由以下驱动和实现:**
- 经济学
- 技术和认知的定性发展

**而是通过以下人员的一系列转变:**
- IT专业人员
- 监管机构
- 电信运营商
- ISV(独立软件供应商)
- 系统集成商
- 云平台提供商

**随着云被更全面地接受,其价值将增加。**

---

### 4. 云之旅

#### 理解困惑

因为我们处于云范式转变的早期阶段,关于这一持续转型的方向存在很多困惑。

**我们在本文中所做的:**
- 超越当前技术
- 专注于**云的基本经济学**来定义目的地
- 所有这些中断和创新将行业引向何处

#### 三种重要的规模经济

基于我们的分析,我们看到由三种重要规模经济驱动的**向云的长期转变**:

1. **较大的数据中心**可以以显著低于较小数据中心的成本部署计算资源

2. **需求池化**提高了这些资源的利用率,特别是在公有云中

3. **多租户**降低了大型公有云的应用维护人力成本

**此外:**
云提供**无与伦比的弹性和敏捷性水平**,将实现令人兴奋的新解决方案和应用程序。

#### 对所有规模企业的机遇

对于所有规模的企业,云代表着**巨大的机遇**。

##### 打破80/20传统

**当前问题:**
IT专业人员将**80%的时间和预算用于"维持灯光"**
- 很少有资源可以专注于创新

**云服务将实现:**
- IT组更多地专注于**创新**
- 将非差异化活动留给可靠且具有成本效益的提供商

##### 实现新解决方案

**云服务将使IT领导者能够提供以前的新解决方案:**
- 被视为成本过高,或
- 太难实施

**这特别适用于云平台(平台即服务),它:**
- 显著减少构建新应用的时间和复杂性
- 利用云的所有好处

#### 转型不会一夜之间发生

这个未来不会一夜之间实现。

**IT领导者需要:**
1. 制定新的**5到10年愿景**
2. 认识到他们和他们的组织将在公司中扮演**根本性的新角色**
3. 绘制一条连接**他们今天所处位置到那个未来**的路径

#### 第一步:细分应用组合

一个重要的第一步是**细分他们的现有应用组合**。

**细分框架:**

**两个轴:**
- **横轴:** 私有云偏好 →
- **纵轴:** 公有云经济学 ↑

**象限和示例应用:**

**高经济性,低私有偏好:**
- HPC/批处理
- 开发/测试
- Web

**高经济性,高私有偏好:**
- 打包业务应用

**低经济性,低私有偏好:**
- 通信与协作

**低经济性,高私有偏好:**
- 文件服务器
- 自定义业务应用

**图表上注明中型企业背景**

#### 每个应用的决策标准

**对于某些应用:**
- 经济和敏捷性好处可能非常强
- 应该快速迁移

**然而,今天确实存在障碍:**
- 虽然我们在第3节中概述了其中许多将随时间被克服
- 云今天可能还没有为某些应用准备好

**对于集成紧密、使用模式相当稳定的应用:**
- 根本不移动它们可能没有意义
- 类似于某些大型机应用从未迁移到客户端/服务器的方式

**对于新的自定义应用:**
- 没有遗留问题
- 但是:以可扩展、健壮的方式设计它们并不总是一项简单的任务
- **云优化平台(平台即服务)**可以大大简化这项任务

#### 微妙的平衡行为

这种转型是一种微妙的平衡行为。

**如果IT组织在云尚未准备好的领域移动得太快**:
- 可能会损害业务连续性
- 可能会损害安全性
- 可能会损害合规性

**如果移动得太慢:**
- 可能使公司相对于确实充分利用云能力的竞争对手处于显著的竞争劣势
- 放弃成本、敏捷性或价值优势

**移动太慢的额外风险:**
- 增加公司内不同组或个人各自以碎片化和不受控制的方式采用自己的云解决方案的风险(**"流氓IT"**)
- 从CIO手中夺走对IT的控制权

**关键洞察:**
**保持领先于云趋势**的IT领导者将能够控制和塑造这一转型;那些落后的人将越来越失去控制。

#### 领导转型

为了领导转型,IT领导者需要考虑其IT的**长期架构**。

##### 新兴角色:云服务架构师

有些人看到一个新角色的出现:**云服务架构师**

**职责:**
- 确定哪些应用程序和服务迁移到云
- 确定何时进行此类迁移
- 基于:
  - 业务案例
  - 对可用云能力的详细理解

##### 起点:盘点

**这应该从盘点开始:**
- 组织的资源
- 组织的政策

**包括:**
**应用程序和数据分类练习**以确定:
- 哪些政策或性能要求适用于哪些应用程序和数据
- 例如:机密或绝密数据保留要求

**基于此,IT领导者可以确定:**
- 他们IT运营的哪些部分适合公有云
- 什么可能证明对私有云的投资是合理的

**这种方法的好处:**
- 利用云的机遇
- 在经济学与安全、性能和风险之间取得平衡

#### 选择合适的合作伙伴

为了实现这一点,IT领导者需要一个合作伙伴:

##### 致力于云愿景

**一个合作伙伴:**
- 坚定致力于**云的长期愿景**及其机遇
- 不依附于遗留IT架构

##### 扎根于当前现实

**同时,这个合作伙伴需要:**
- 牢固扎根于**今天IT的现实**
- 理解当前挑战
- 知道如何最好地导航云之旅

##### 正确的激励

**IT领导者需要一个合作伙伴:**
- 既不会被激励推动比负责任更快的变革
- 也不会保持IT不变

##### 已经完成了艰苦的工作

**客户需要一个合作伙伴:**
- 已经完成了弄清楚如何最好地将遗留IT与云结合的艰苦工作
- 而不是通过忽视这种转型的复杂性将负担放在客户身上

#### 微软的云承诺

**在微软,我们"全力投入"云。**

##### 我们的云产品

**我们提供:**

**1. 商业SaaS:Office 365**
- 具有客户熟悉的应用程序
- 如Exchange电子邮件和SharePoint协作
- 通过微软的云交付

**2. 云计算平台:Windows Azure平台**
- 使客户能够构建自己的应用程序和IT运营
- 以安全、可扩展的方式在云中

##### 为什么选择Windows Azure

**编写可扩展和健壮的云应用程序并非易事。**

**我们构建Windows Azure是为了:**
- 利用微软在构建我们的云优化应用程序方面的专业知识
- 如Office 365、Bing和Windows Live Hotmail

**而不是:**
只是将虚拟机移动到云中

**我们构建:**
一个**平台即服务**,为开发人员和IT管理员降低复杂性。

##### 微软的合作伙伴生态系统

**微软还为云带来:**
- 世界上**最丰富的合作伙伴社区**
- 在**200多个国家**拥有超过**60万合作伙伴**
- 为数百万企业提供服务

**已经在合作:**
我们已经与数千个合作伙伴在云转型上合作。

**我们一起正在构建:**
世界上最安全、最可靠、最可扩展、最可用的云。

#### 微软对IT挑战的理解

**过去三十年:**
微软与以下各方建立了牢固的关系:
- IT组织
- 他们的合作伙伴
- 他们的顾问

**这为我们提供了:**
对当今IT组织面临的挑战的**无与伦比的理解**。

**微软:**
- 既致力于云愿景
- 又有经验帮助IT领导者踏上旅程

#### 微软实现愿景的记录

**微软有着将强大愿景变为现实的悠久历史。**

##### PC愿景

**比尔·盖茨基于以下愿景创立了微软:**
在每个家庭和每张桌子上放置一台PC

**背景:**
在只有最大的公司才能负担得起计算机的时代。

**随后的旅程:**
微软和我们的合作伙伴帮助将PC带到超过**10亿个家庭和桌面**。

**影响:**
- 数百万开发人员和企业依靠PC谋生
- 我们有幸在其中发挥作用

##### 云愿景

**现在,我们有一个愿景:**
将云计算的力量带到每个家庭、每个办公室和每个移动设备。

**驱动力:**
**云的强大经济学**推动我们所有人朝着这个愿景前进。

**加入微软和我们的合作伙伴,踏上实现这一愿景的旅程。**

---

### 脚注

[^1]: 来源:Horseless Carriage Thinking, William Horton Consulting.

[^2]: 本文中的云是指云计算架构,包括公有云和私有云。

[^3]: 来源:"Dataquest Insight: Many Midsize Businesses Looking Toward 100% Server Virtualization". Gartner, 2009年5月8日.

[^4]: 来源:The Economics of Virtualization: Moving Toward an Application-Based Cost Model, IDC, 2009年11月.

[^5]: 不包括应用人力。研究表明,对于低效率的数据中心,三年在电力和冷却(包括基础设施)上的支出已经超过了三年的服务器硬件支出。

[^6]: 能源使用效率等于输送到数据中心的总电力除以"关键电力"——实际运行服务器所需的电力。因此,它衡量数据中心将电力转化为计算的效率。最佳理论值为1.0,数字越高越差。

[^7]: 来源:美国能源信息管理局(2010年7月)和微软。虽然美国平均商业费率为每千瓦时10.15美分,但某些地区的电力低至每千瓦时2.2美分。

[^8]: 来源:James Hamilton, Microsoft Research, 2006.

[^9]: 在本文中,我们一般性地谈论"资源"利用率。我们承认资源之间存在重要差异。例如,由于与CPU和I/O资源相比,存储的使用高峰较少,我们在这里讨论的某些内容的影响对存储的影响程度会较小。

[^10]: 当然,多个应用程序可以在单个服务器上运行,但这不是常见做法。在不移动操作系统的情况下将正在运行的应用程序从一台服务器移动到另一台服务器非常具有挑战性,因此在一个操作系统实例上运行多个应用程序可能会创建难以在保持服务的同时解决的瓶颈,从而限制了敏捷性。虚拟化允许应用程序加操作系统随意移动。

[^11]: 来源:The Economics of Virtualization: Moving Toward an Application-Based Cost Model, IDC, 2009年11月.

[^12]: 为了计算分散随机变异性产生的规模经济,我们创建了一个蒙特卡罗模型来模拟服务许多随机工作负载的各种规模的数据中心。对于每个模拟的DC,工作负载(类似于假设的Web使用模式)被连续添加,直到服务器资源的预期可用性下降到给定的99.9%或99.99%的正常运行时间以下。最大工作负载数量决定了DC的服务器可以在不影响性能的情况下运行的最大利用率。

[^13]: 理想情况下,我们会使用大量客户的服务器利用率历史来获得对此类模式的更多洞察。然而,这些数据很难获得,而且质量通常很差。因此,我们使用Web流量作为行业变异性的代理。

[^14]: 新应用开发成本仅包括设计和编写应用程序的成本,不包括在新基础设施上托管它们的成本。添加这些成本会导致其他地方看到的80%/20%的分配。

[^15]: 跨组织单位的聚合由两项关键技术实现:实时迁移(在保持运行的同时移动虚拟机,从而实现更动态的优化)和自助服务配置和计费。

[^16]: 私有云确实允许比公有云更大程度的定制,这可能会增强特定计算任务的性能。然而,定制需要研发努力和费用,因此很难进行直接的价格/性能比较。

[^17]: http://open.blogs.nytimes.com/2007/11/01/self-service-prorated-super-computing-fun/

---

### 文档元数据

**标题:** 云计算经济学  
**日期:** 2010年11月  
**发布者:** 微软公司  
**作者:** Rolf Harms, Michael Yamartino  
**文档类型:** 技术白皮书  
**页数:** 21  

**来源:** 本文档已从PDF转换为Markdown格式,同时保留了结构、内容和引用。

## 英文原文

## THE ECONOMICS OF THE CLOUD

**NOVEMBER 2010**

**Microsoft Corporation**

---

### Abstract

Computing is undergoing a seismic shift from client/server to the cloud, a shift similar in importance and impact to the transition from mainframe to client/server. Speculation abounds on how this new era will evolve in the coming years, and IT leaders have a critical need for a clear vision of where the industry is heading. We believe the best way to form this vision is to understand the underlying economics driving the long-term trend. In this paper, we will assess the economics of the cloud by using in-depth modeling. We then use this framework to better understand the long-term IT landscape.

**Contact Information:**
- Rolf Harms (rolfh@microsoft.com)
- Michael Yamartino (michael.yamartino@microsoft.com)

---

### Table of Contents

1. [Introduction](#1-introduction)
2. [Economics of the Cloud](#2-economics-of-the-cloud)
   - 2.1 [Supply-Side Economies of Scale](#21-supply-side-economies-of-scale)
   - 2.2 [Demand-Side Economies of Scale](#22-demand-side-economies-of-scale)
   - 2.3 [Multi-tenancy Economies of Scale](#23-multi-tenancy-economies-of-scale)
   - 2.4 [Overall Impact](#24-overall-impact)
   - 2.5 [Harnessing Cloud Economics](#25-harnessing-cloud-economics)
3. [Implications](#3-implications)
   - 3.1 [Possibilities & Obstacles](#31-possibilities--obstacles)
   - 3.3 [Private Clouds](#33-private-clouds)
   - 3.4 [Cost Trade-Off](#34-cost-trade-off)
   - 3.5 [Finding Balance Today](#35-finding-balance-today-weighing-the-benefits-of-private-cloud-against-the-costs)
   - 3.6 [The Long View: Cloud Transition Over Time](#36-the-long-view-cloud-transition-over-time)
4. [The Journey to the Cloud](#4-the-journey-to-the-cloud)

---

### 1. INTRODUCTION

#### The Horseless Carriage Syndrome

When cars emerged in the early 20th century, they were initially called "horseless carriages". Understandably, people were skeptical at first, and they viewed the invention through the lens of the paradigm that had been dominant for centuries: the horse and carriage. The first cars also looked very similar to the horse and carriage (just without the horse), as engineers initially failed to understand the new possibilities of the new paradigm, such as building for higher speeds, or greater safety. Incredibly, engineers kept designing the whip holder into the early models before realizing that it wasn't necessary anymore.

Initially there was a broad failure to fully comprehend the new paradigm. Banks claimed that, "The horse is here to stay but the automobile is only a novelty, a fad". Even the early pioneers of the car didn't fully grasp the potential impact their work could have on the world. When Daimler, arguably the inventor of the automobile, attempted to estimate the long-term auto market opportunity, he concluded there could never be more than 1 million cars, because of their high cost and the shortage of capable chauffeurs[^1].

By the 1920s the number of cars had already reached 8 million, and today there are over 600 million cars – proving Daimler wrong hundreds of times over. **What the early pioneers failed to realize was that profound reductions in both cost and complexity of operating cars and a dramatic increase in its importance in daily life would overwhelm prior constraints and bring cars to the masses.**

#### The Cloud Transition

Today, IT is going through a similar change: **the shift from client/server to the cloud**. Cloud promises not just cheaper IT, but also faster, easier, more flexible, and more effective IT.

Just as in the early days of the car industry, it's currently difficult to see where this new paradigm will take us. **The goal of this whitepaper is to help build a framework that allows IT leaders to plan for the cloud transition**[^2]. We take a long-term view in our analysis, as this is a prerequisite when evaluating decisions and investments that could last for decades. As a result, we focus on the economics of cloud rather than on specific technologies or other driving factors like organizational change, as economics often provide a clearer understanding of transformations of this nature.

#### Paper Structure

- **Section 2**: We outline the underlying economics of cloud, focusing on what makes it truly different from client/server
- **Section 3**: We assess the implications of these economics for the future of IT, discussing both positive impact and existing obstacles
- **Section 4**: We discuss what's important to consider as IT leaders embark on the journey to the cloud

---

### 2. ECONOMICS OF THE CLOUD

#### Overview

Economics are a powerful force in shaping industry transformations. Today's discussions on the cloud focus a great deal on technical complexities and adoption hurdles. While we acknowledge that such concerns exist and are important, historically, **underlying economics have a much stronger impact on the direction and speed of disruptions**, as technological challenges are resolved or overcome through the rapid innovation we've grown accustomed to.

##### Historical Context

**During the mainframe era**, client/server was initially viewed as a "toy" technology, not viable as a mainframe replacement. Yet, over time the client/server technology found its way into the enterprise.

**With virtualization technology**, when first proposed, application compatibility concerns and potential vendor lock-in were cited as barriers to adoption. Yet underlying economics of 20 to 30 percent savings[^3] compelled CIOs to overcome these concerns, and adoption quickly accelerated.

#### Cloud Technology Fundamentals

The emergence of cloud services is again fundamentally shifting the economics of IT. Cloud technology:

- **Standardizes and pools** IT resources
- **Automates** many of the maintenance tasks done manually today
- Facilitates **elastic consumption**
- Enables **self-service**
- Provides **pay-as-you-go pricing**

#### Three Sources of Economies of Scale

Cloud allows core IT infrastructure to be brought into large data centers that take advantage of significant economies of scale in three areas:

1. **Supply-side savings** - Large-scale data centers (DCs) lower costs per server
2. **Demand-side aggregation** - Aggregating demand for computing smooths overall variability, allowing server utilization rates to increase
3. **Multi-tenancy efficiency** - When changing to a multitenant application model, increasing the number of tenants (i.e., customers or users) lowers the application management and server cost per tenant

---

### 2.1 Supply-Side Economies of Scale

#### Combining the Best of Mainframe and Client/Server

Cloud computing combines the best economic properties of mainframe and client/server computing:

**Mainframe Era:**
- Characterized by significant economies of scale
- High up-front costs
- Required sophisticated personnel
- Cost declined rapidly with increased computing power (MIPS)
- Only large central IT organizations could justify the investment
- Resource utilization was prioritized over end-user agility

**Client/Server Era:**
- Greatly reduced minimum unit of purchase
- Resources became easier to operate and maintain
- Significantly lowered entry barriers to providing IT services
- Radically improved end-user agility
- **Trade-off**: Significant utilization penalty
- **Current state**: Datacenters sprawling with servers running at just 5%-10% utilization[^4]

**Cloud Computing:**
- NOT a return to the mainframe era
- Offers economies of scale and efficiency that **exceed** those of a mainframe
- Coupled with modularity and agility **beyond** what client/server technology offered
- **Eliminates the trade-off** between efficiency and agility

#### Sources of Supply-Side Economies of Scale

##### 1. Cost of Power

- Electricity cost is rapidly rising to become the **largest element of total cost of ownership (TCO)**[^5]
- Currently represents **15%-20%** of TCO
- **Power Usage Effectiveness (PUE)**[^6] tends to be significantly lower in large facilities
- Small data centers must pay prevailing local rates
- Large providers can pay **less than one-fourth of the national average rate** by:
  - Locating data centers in locations with inexpensive electricity supply
  - Negotiating bulk purchase agreements[^7]
- Operators of multiple data centers can take advantage of **geographical variability** in electricity rates

##### 2. Infrastructure Labor Costs

- Cloud computing significantly lowers labor costs at any scale by **automating repetitive management tasks**
- Larger facilities can lower costs further than smaller ones
- **Traditional enterprise**: A single system administrator can service approximately **140 servers**[^8]
- **Cloud data center**: The same administrator can service **thousands of servers**
- Allows IT employees to focus on **higher value-add activities**:
  - Building new capabilities
  - Working through the long queue of user requests

##### 3. Security and Reliability

- Often cited as a potential hurdle to public cloud adoption
- Increased need for security and reliability leads to **economies of scale** due to:
  - Largely fixed level of investment required
  - Large commercial cloud providers are often better able to bring **deep expertise** to bear
- Result: Cloud systems can be **more secure and reliable** than typical corporate IT departments

##### 4. Buying Power

- Operators of large data centers can get **discounts of up to 30 percent** on hardware purchases
- Enabled by **standardizing on a limited number of hardware and software architectures**

**Historical context:**
- Mainframe era: More than 10 different architectures coexisted
- Client/server: Nearly a dozen UNIX variants, Windows Server OS, x86 and RISC architectures
- Large-scale buying power was difficult in heterogeneous environments
- Cloud: Infrastructure homogeneity enables scale economies

#### Future Economies of Scale

The industry is at the **early stages of building data centers at a scale we've never seen before**. Examples of recent large data-center projects:

| Company | Location | Cost ($ millions) | Size (sq ft) |
|---------|----------|-------------------|--------------|
| Internet Villages (JUL 2009) | Annandale, Scotland | 1,600 | 3,000,000 |
| National Security Admin. (JUL 2009) | Camp Williams, Utah | 2,000 | 1,000,000 |
| Lockerbie Data Centers (DEC 2009) | Lockerbie, Scotland | 1,500 | N/A |
| Microsoft (SEP 2009) | Chicago, Illinois | 500 | 700,000 |
| I/O Data Centers (JUN 2009) | Phoenix, Arizona | N/A | 538,000 |
| Apple (MAY 2009) | Maiden, North Carolina | 1,000 | 500,000 |
| Microsoft (JUN 2010) | Dublin, Ireland | 500 | N/A |
| U.S. Social Security Admin. (FEB 2009) | Baltimore, Maryland | 400 | N/A |
| Facebook (FEB 2010) | Prineville, Oregon | N/A | 307,000 |
| Next Generation Data (MAR 2010) | Cardiff, Wales | 301 | N/A |

The massive aggregate scale of these mega DCs will bring:
- Considerable and ongoing R&D to running them more efficiently
- Greater efficiency for their customers
- Providers of large-scale DCs (for which running them is a primary business goal) are likely to benefit more than smaller DCs run inside enterprises

---

### 2.2 Demand-Side Economies of Scale

#### Understanding Utilization Economics

The overall cost of IT is determined not just by the **cost of capacity**, but also by the **degree to which the capacity is efficiently utilized**.

We need to assess the impact that demand aggregation will have on costs of actually utilized resources (CPU, network, and storage)[^9].

#### Traditional Non-Virtualized Data Centers

- Each application/workload typically runs on its own physical server[^10]
- Number of servers scales **linearly** with the number of server workloads
- Utilization of servers has traditionally been extremely low: around **5 to 10 percent**[^11]

#### Virtualization

- Enables multiple applications to run on a single physical server
- Each application runs within its optimized operating system instance
- **Primary benefit**: Fewer servers are needed to carry the same number of workloads
- **Question**: How does this affect economies of scale?

#### The Reality of Variable Workloads

Workloads are **highly variable over time**, often:
- Demanding large amounts of resources one minute
- Virtually none the next

This opens up opportunities for **utilization improvement via demand-side aggregation and diversification**.

#### Five Sources of Variability

We distinguish five sources of variability and assess how they might be reduced:

##### 1. Randomness

**Characteristics:**
- End-user access patterns contain a degree of randomness
- Example: People check their email at different times
- Capacity buffers must be built in to account for probability that many people will undertake particular tasks at the same time

**Cloud solution:**
- If servers are pooled, this variability can be reduced
- Example: Exchange Server showing random CPU utilization patterns over time

##### 2. Time-of-Day Patterns

**Characteristics:**
- Daily recurring cycles in people's behavior
- Consumer services tend to peak in the evening
- Workplace services tend to peak during the workday
- Capacity must be built to account for daily peaks
- Capacity goes unused during other parts of the day, causing low utilization

**Cloud solution:**
- Run the same workload for **multiple time zones** on the same servers
- Run workloads with **complementary time-of-day patterns** on the same servers
  - Example: Consumer services and enterprise services

**Example data** (Search volume over 24-hour period):
- UK search volume peaks during UK business hours
- Japan search volume peaks during Japan business hours
- By running both on the same infrastructure, utilization is smoothed

##### 3. Industry-Specific Variability

**Characteristics:**
- Driven by industry dynamics
- Retail firms: Spike during holiday shopping season
- U.S. tax firms: Peak before April 15
- Types of industry variability:
  - **Recurring and predictable**: Tax season, Olympic Games
  - **Unpredictable**: Major news stories
- Common result: Capacity built for expected peak (plus margin of error)
- Most of this capacity sits idle the rest of the time

**Cloud solution:**
- Strong diversification benefits exist for industry variability

**Example data:**

| Company | Peak Traffic / Average Traffic |
|---------|--------------------------------|
| Tax Services | 10x |
| General Retail | 4x |
| Sports (NFL) | 2.5x |
| Travel (airlines, hotels) | 1.5x |
| News | 1.5x – 2.0x |

##### 4. Multi-Resource Variability

**Characteristics:**
- Compute, storage, and input/output (I/O) resources are generally bought in **bundles**
- A server contains certain amounts of:
  - CPU (computing power)
  - Storage
  - I/O (networking or disk access)
- Different workloads have different resource profiles:
  - **Search**: Lots of CPU, relatively little storage or I/O
  - **Email**: Lots of storage, little CPU

**Current approach limitations:**
- Possible to adjust capacity by buying servers optimized for CPU or storage
- Addresses the issue only to a limited degree
- Will reduce flexibility
- May not be economic from a capacity perspective
- Resources go unutilized unless workload diversification is employed

**Cloud solution:**
- Run workloads with **complementary resource profiles** together
- Optimize overall resource utilization across different workload types

##### 5. Uncertain Growth Patterns

**Characteristics:**
- Difficulty of predicting future need for computing resources
- Long lead-time for bringing capacity online
- Results in low utilization
- For startups: Sometimes referred to as the **"TechCrunch effect"**
- Enterprises and small businesses all need to secure approval for IT investments well in advance
- Large private companies face this challenge: firms plan purchases **6 to 12 months in advance**

**Impact:**
- Based on modeling: **30 to 40 percent overprovisioning** of servers for enterprises with up to 1,000 servers (relative to public cloud service)
- For smaller companies (e.g., Internet startups): Impact is **far greater**

**Cloud solution:**
- By diversifying among workloads across multiple customers
- Higher-than-anticipated demand for some workloads is canceled out by lower-than-anticipated demand for others

#### Theoretical Impact of Demand Aggregation

We modeled the theoretical impact of **random variability** of demand on server utilization rates as we increase the number of servers[^12].

**Key findings:**
- A theoretical pool of **1,000 servers** could be run at approximately **90% utilization** without violating its SLA
- This only holds true in the hypothetical situation where:
  - Random variability is the only source of variability
  - Workloads can be migrated between physical servers instantly without interruption
- **Higher levels of uptime** (as defined in SLA) become much easier to deliver as scale increases

**Model assumptions:**
- Monte Carlo simulation of data centers of various sizes
- Serving many random workloads
- Workloads made to resemble hypothetical web usage patterns
- Workloads successively added until expected availability dropped below:
  - 99.9 percent uptime, or
  - 99.99 percent uptime
- Maximum number of workloads determines maximum utilization rate

#### Time-of-Day Variability Reduction

Clouds will be able to reduce time-of-day variability to the extent that they are **diversified amongst geographies and workload types**.

**Within average organizations:**
- Peak IT usage can be **twice as high** as daily average
- Even in large, multi-geography organizations:
  - Majority of employees and users live in similar time zones
  - Brings their daily cycles close to synchrony
- Most organizations do not have workload patterns that offset one another
  - Example: Email, network, and transaction processing during business hours
  - Not replaced by equally active stream of work in the middle of the night

**Cloud advantage:**
- Pooling organizations and workloads of different types allows peaks and troughs to be offset

#### Industry Variability

Results in **highly correlated peaks and troughs** throughout each firm.

**Example:**
- Most systems in a retail firm will be at peak capacity around the holiday season:
  - Web servers
  - Transaction processing
  - Payment processing
  - Databases

**Data shows** industry variability for a number of different industries, with peaks ranging from **1.5x to 10x average usage**[^13].

#### Multi-Resource Diversification

Microsoft services such as Windows Live Hotmail and Bing take advantage of **multi-resource diversification** by:
- Layering different subservices
- Optimizing workloads with different resource profiles (CPU bound or storage bound)

**Note:** It is difficult to quantify these benefits, so we have not included multi-resource diversification in our model.

#### Growth Pattern Variability

Some **uncertain growth pattern variability** can be reduced by:
- Hardware standardization
- Just-in-time procurement
- Although likely not completely

#### Increasing Variability in the Future

We've made the implicit assumption that the degree of variability will stay the same as we move to the cloud. In reality, **variability will significantly increase**, which will further increase economies of scale.

**Two reasons for increased variability:**

##### 1. Higher Expectation of Performance

**Current state:**
- Users have become accustomed to resource constraints
- Users have learned to live with them
- Examples:
  - Schedule complex calculations to run overnight
  - Avoid multiple model iterations
  - Forgo time-consuming and costly supply chain optimizations

**Cloud business model:**
- Pay the same for **1 machine running for 1,000 hours** as for **1,000 machines running for 1 hour**
- Today: User would likely wait 1,000 hours or abandon the project
- In the cloud: Virtually no additional cost to choosing 1,000 machines

**Impact on variability:**
This will have a **dramatic impact on variability**.

**Real-world example: Pixar Animation Studios**
- Runs computer-animation rendering process on Windows Azure
- Every frame takes **8 hours to render** on a single processor
- Would take **272 years** to render an entire movie
- Their response: "We are not that patient"
- With Azure: Get the job done as fast as needed
- Result: **Huge spikes** in Pixar's usage of Azure as they render on-demand

##### 2. Batch Processes Will Become Real Time

**Current state:**
- Many processes are batch driven
- Example: Stock availability for online retailers

**Future state:**
- Will move to **real-time**
- Multi-stage processes that were sequential will occur **simultaneously**
- Example: Manufacturing firm can:
  - Tally inventory
  - Check order backlog
  - Order new supplies **at once**

**Impact:**
This will **amplify utilization variability**.

#### Demand Management Through Pricing

**Key insight:**
Even the largest public clouds will not be able to diversify away **all variability**; market level variability will likely remain.

**Solution: Sophisticated pricing**
- Similar to the electricity market
- Customers can be incented to shift demand from high to low utilization periods

**Electricity market example:**
- Variable pricing throughout the day
- Standard fixed price as baseline
- Higher prices during peak hours (summer afternoon)
- Lower prices during off-peak hours (fall, winter, spring, overnight)

**Additional benefits:**
- Lower price spurs additional usage from customers due to **price elasticity of demand**
- Demand management will further increase the economic benefits of cloud

---

### 2.3 Multi-tenancy Economies of Scale

#### Understanding Multi-tenancy

The previously described supply-side and demand-side economies of scale can be achieved **independent of the application architecture**, whether it be:
- Traditional scale-up or scale-out
- Single tenant or multitenant

However, there is another important source of economies of scale that can be harnessed **only if the application is written as a multitenant application**.

#### Single-Tenant vs. Multi-Tenant

**Single-tenant approach:**
- Running an application instance for each customer
- Used for on-premises applications
- Used for most hosted applications (e.g., dedicated instances of Microsoft Office 365)

**Multi-tenant approach:**
- Multiple customers use a **single instance** of the application simultaneously
- Example: Shared Office 365

#### Two Economic Benefits of Multi-tenancy

##### 1. Fixed Application Labor Amortized Over Large Number of Customers

**Single-tenant instance:**
- Each customer pays for its own application management
- Application management includes:
  - Labor associated with update and upgrade management
  - Incident resolution
- Same activities (e.g., applying software patches) are performed **multiple times** – once for each instance

**Multi-tenant instance (e.g., Office 365-S):**
- Cost is **shared across a large set of customers**
- Drives application labor costs per customer **towards zero**
- Can result in **meaningful reduction in overall cost**, especially for complex applications

**Data examined:**
- Customers
- Office 365-D (dedicated)
- Office 365-S (shared)

##### 2. Fixed Component of Server Utilization Amortized Over Large Number of Customers

**The overhead problem:**
For each application instance, there is a certain amount of **server overhead**.

**Example from Microsoft's IT department:**
- Intraday variability appears muted: Only **16 percent increase** between peak and trough
- Compared to actual variability in user access
- Caused by **application and runtime overhead**, which is constant throughout the day

**Multi-tenant solution:**
- By moving to a multitenant model with a single instance
- This resource overhead can be **amortized across all customers**

**Current status:**
- Examined Office 365-D, Office 365-S, and Microsoft Live@edu data
- Technically challenging to isolate this effect from other variability
- Other variability includes:
  - User counts
  - Server utilization
  - Architectural differences in applications
- **Therefore**: Currently assume no benefit from this effect in our model

#### Achieving Multi-tenancy

**Fully multitenant applications:**
- Completely written to take advantage of these benefits

**Partial multi-tenancy:**
- Achieved by leveraging shared services provided by the cloud platform
- The greater the use of such shared services, the greater the application will benefit from multi-tenancy economies of scale

---

### 2.4 Overall Impact

#### Cost Scaling Model

The combination of three factors leads to **powerful economies of scale**:
1. Supply-side economies of scale in server capacity (amortizing costs across more servers)
2. Demand-side aggregation of workloads (reducing variability)
3. Multi-tenant application model (amortizing costs across multiple customers)

To estimate the magnitude, we built a **cost scaling model** which estimates the long-term behavior of costs.

#### Model Results

**Test scenario:** A workload that utilizes 10 percent of a traditional server

**Key finding:**
A **100,000-server datacenter** has an **80% lower total cost of ownership (TCO)** compared to a 1,000-server datacenter.

**Visual representation:**
- Cost per server decreases dramatically as the number of servers increases
- Most dramatic reduction occurs from 100 to 10,000 servers
- Continues to decrease up to 100,000 servers
- Labeled as "80% TCO Reduction"

#### Impact on IT Budget

**Question:** What impact will Cloud Economics have on the IT budget?

**Current IT spending breakdown:**

| Category | Percentage |
|----------|------------|
| Infrastructure | 53% |
| Existing App Maintenance | 36% |
| New App Development | 11% |

**How cloud impacts each category:**

##### Infrastructure (>50% of spending)
- **Impacted by:** Supply-side and demand-side savings
- Comprises over half of spending

##### Existing App Maintenance (~1/3 of spending)
- Includes:
  - Update and patching labor
  - End-user support
  - License fees paid to vendors
- **Addressed by:** Multi-tenancy efficiency factor

##### New Application Development (~11% of spending)
- Even though seen as the way for IT to innovate
- IT leaders generally want to **increase spending here**
- **Cloud benefit:** Economic benefits will enable this by freeing up room in the budget

**Note:** New application development costs include only the cost of designing and writing the application, excluding the cost of hosting them on new infrastructure. Adding these costs results in the 80% / 20% split seen elsewhere.[^14]

---

### 2.5 Harnessing Cloud Economics

#### The Challenge

Capturing the benefits described above is **not a straightforward task** with today's technology.

**Historical parallel:**
Just as engineers had to fundamentally rethink design in the early days of the car, so too will developers have to rethink design of applications.

**Key challenges:**
- Multi-tenancy is often difficult for developers or even sophisticated IT departments to implement on their own
- Demand-side aggregation is complex
- If not done correctly, could result in:
  - Significantly raising the costs of developing applications (thus at least partially nullifying the increased budget room for new app development)
  - Capturing only a small subset of the savings previously described

**The best approach differs:**
- Packaged apps
- New/custom apps

#### Packaged Applications

##### Virtualizing Packaged Applications

**Current approach:**
- Virtualizing packaged applications and moving them to cloud virtual machines
- Example: Virtualized Exchange

**Limitations:**
This solution is **far from ideal** and fails to capture the full benefits.

**Why? Two reasons:**

**1. Scalability limitations**
- Applications designed to be run on a single server will not easily scale up and down
- Would require significant additional programming to add:
  - Load-balancing
  - Automatic failover
  - Redundancy
  - Active resource management
- **Result:** Limits the extent to which they can aggregate demand and increase server utilization

**2. Not designed for multi-tenancy**
- Traditional packaged applications are not written for multi-tenancy
- Simply hosting them in the cloud does not change this

##### Best Approach for Packaged Apps

**Use SaaS offerings** like Office365, which have been:
- Architected for scale-out
- Architected for multi-tenancy
- Designed to capture the full benefits

#### New/Custom Applications

##### Infrastructure-as-a-Service (IaaS)

**Capabilities:**
- Can help capture some of the economic benefits for existing applications

**Limitations:**
- A bit of a **"horseless carriage"**
- Underlying platform and tools were not designed specifically for the cloud

**Full cloud advantage:**
Can only be properly unlocked through a **significant investment in intelligent resource management**.

**Resource manager requirements:**
Must understand both:
- The status of the resources (networking, storage, and compute)
- The activity of the applications being run

##### Platform as a Service (PaaS)

**For new apps:** PaaS most effectively captures the economic benefits.

**PaaS offers:**
- Shared services
- Advanced management
- Automation features

**Developer benefits:**
Allows developers to focus directly on:
- Application logic
- Rather than engineering their application to scale

##### Real-World Example: Animoto

**Background:**
A startup that used Infrastructure-as-a-Service (IaaS) to enable scaling

**Initial success:**
- Added over **3,500 servers** to their capacity in just **3 days**
- Served over **three-quarters of a million new users**

**The problem discovered:**
- A large percentage of the resources they were paying for were often **sitting idle**
- Often over **50%**, even in a supposedly elastic cloud

**The solution:**
- Re-architected their application
- Eventually lowered operating costs by **20%**

**Key lesson:**
While Animoto is a cloud success story, it was only after an **investment in intelligent resource management** that they were able to harness the full benefits of cloud.

**PaaS advantage:**
PaaS would have delivered many of these benefits **"out-of-the-box"** without any additional tweaking required.

#### Technology Stack Comparison

**Traditional IT:**
- Applications
- Data
- Runtime
- Middleware
- O/S
- Virtualization
- Servers
- Storage
- Networking

**IaaS (Infrastructure as a Service):**
- **Customer manages:** Applications, Data, Runtime, Middleware, O/S, Virtualization
- **Provider manages:** Servers, Storage, Networking

**PaaS (Platform as a Service):**
- **Customer manages:** Applications, Data
- **Provider manages:** Runtime, Middleware, O/S, Virtualization, Servers, Storage, Networking

**SaaS (Software as a Service):**
- **Provider manages:** Everything (Applications, Data, Runtime, Middleware, O/S, Virtualization, Servers, Storage, Networking)

---

### 3. IMPLICATIONS

In this Section, we will discuss:
- The implications of the previously described economics of cloud
- The ability of private clouds to address some of the barriers to cloud adoption
- Assessment of the cost gap between public and private clouds

---

### 3.1 Possibilities & Obstacles

#### The Impact on Innovation

The economics we described in Section 2 will have a **profound impact on IT**.

**Current problem:**
Many IT leaders today are faced with the problem that **80% of the budget is spent on "keeping the lights on"**:
- Maintaining existing services
- Maintaining infrastructure
- Leaves few resources available for:
  - Innovation
  - Addressing the never-ending queue of new business and user requests

**Cloud computing promise:**
- Will free up significant resources
- Can be redirected to innovation

**Historical precedent:**
Demand for general purpose technologies like IT has historically proven to be very **price elastic**.

**Example: Storage**
- 2006: ~$110/GB → ~200 Exabytes total capacity shipped
- 2014: ~$10/GB → ~900 Exabytes total capacity shipped
- As price decreased, total capacity shipped increased dramatically

**Result:**
Many IT projects that previously were cost prohibitive will now become viable thanks to cloud economics.

#### Four Key Drivers of Innovation

Lower TCO is only one of the key drivers that will lead to a renewed level of innovation within IT:

##### 1. Elasticity is a Game-Changer

**The principle:**
Renting **1 machine for 1,000 hours** will be nearly equivalent to renting **1,000 machines for 1 hour** in the cloud.

**This enables:**
- Users and organizations to rapidly accomplish complex tasks that were previously prohibited by cost or time constraints
- Being able to both **scale up and scale down** resource intensity nearly instantly
- Enables a **new class of experimentation and entrepreneurship**

##### 2. Elimination of Capital Expenditure

**Benefits:**
- Significantly lower the **risk premium** of projects
- Allowing for more experimentation
- Lowers the costs of **starting an operation**
- Lowers the cost of **failure or exit**

**Example:**
If an application no longer needs certain resources, they can be **decommissioned with no further expense or write-off**.

##### 3. Self-Service Provisioning

**Old way:**
Provisioning servers through a complex IT procurement and approval chain

**New way:**
Simple web portal

**Benefits:**
- Lower friction in the consumption model
- Enabling rapid provisioning and integration of new services
- Allows projects to be completed in:
  - Less time
  - Less risk
  - Lower administrative overhead than previously

##### 4. Reduction of Complexity

Complexity has been a **long standing inhibitor of IT innovation**.

**From an end-user perspective:**
- SaaS is setting a new bar for **user friendly software**

**From a developer perspective:**
- Platform as a Service (PaaS) greatly simplifies the process of writing new applications
- Similar to how cars greatly reduced the complexity of transportation by eliminating, for example, the need to care for a horse

#### Value-Add Delivered by IT

These factors will **significantly increase the value add** delivered by IT:

**Elasticity enables applications like:**
- Yield management
- Complex event processing
- Logistics optimization
- Monte Carlo simulation
- These workloads exhibit **nearly infinite demand** for IT resources

**The result:**
- Massively improved experience
- Including scenarios like:
  - Real-time business intelligence analytics
  - HPC for the masses

#### Current Concerns About Cloud Computing

**Survey findings show significant concerns:**

**Top concerns** (number of mentions):
1. **Security and Privacy** - 169 mentions
2. **Performance** - 58 mentions
3. **Technological Immaturity** - 56 mentions
4. **Regulatory Compliance** - 53 mentions
5. **Integration** - 43 mentions
6. **Lock-In / Switching Costs** - 32 mentions
7. **Costs / ROI** - 26 mentions
8. **Uptime** - 13 mentions
9. **Skills** - 7 mentions

#### Detailed Concern Analysis

##### Security and Privacy

**Challenge:**
- CIOs must be able to report to their CEO and other executives how the company's data is being kept private and secure
- Financially and strategically important data and processes often are protected by complex security requirements
- Legacy systems have typically been **highly customized** to achieve these goals
- Moving to a cloud architecture can be **challenging**

**Current state:**
- Experience with the built-in, standardized security capabilities of cloud is still limited
- Many CIOs still feel more confident with legacy systems in this regard

##### Maturity and Performance

**Challenge:**
Cloud requires CIOs to **trust others** to provide reliable and highly available services.

**Key difference:**
- Unlike on-premises outages, cloud outages are often **highly visible**
- May increase concerns

##### Compliance and Data Sovereignty

**Challenge:**
- Enterprises are subject to audits and oversight, both internal and external (e.g. IRS, SEC)
- Companies in many countries have **data sovereignty requirements** that severely restrict where they can host data services

**Questions CIOs ask:**
- Which clouds can comply with these systems?
- What needs to be done to make them compliant?

#### Addressing Concerns

While many of these concerns can be addressed by cloud today, concerns remain and are prompting IT leaders to explore **private clouds** as a way of achieving the benefits of cloud while solving these problems.

Next, we will explore this in more detail and also assess the potential tradeoffs.

---

### 3.3 Private Clouds

#### Taxonomy: Public vs. Private Clouds

**Microsoft distinguishes between public and private clouds based on:**
Whether the IT resources are **shared between many distinct organizations** (public cloud) or **dedicated to a single organization** (private cloud).

#### Comparison of Cloud Approaches

##### Common Benefits (All Cloud Approaches)

Compared to traditional virtualized datacenters, both private and public clouds benefit from:
- **Automated management** (to save on repetitive labor)
- **Homogenous hardware** (for lower cost and increased flexibility)

##### Key Difference

Due to the broadly-shared nature of public clouds, a key difference between private and public clouds is the **scale and scope at which they can pool demand**.

#### Traditional Virtualized Datacenters

**Pooling scope:**
- Generally allow pooling of resources **within existing organizational boundaries**
- The corporate IT group virtualizes its workloads
- Departments may or may not do the same

**Benefits captured:**
- Can diversify away some of:
  - Random variability
  - Time-of-day variability (especially if the company has offices globally)
  - Workload-specific variability

**Limitations:**
- Size of the pool limits benefits
- Difficulty in moving loads from one virtual machine to another
- Exacerbated by the lack of homogeneity in hardware configurations
- Limits the ability to capture the full benefits

**Result:**
This is one of the reasons why even virtualized data centers still suffer from **low utilization**.

**No app model change:**
The complexity of building apps is not reduced.

#### Private Clouds

**Move beyond virtualization:**

**Resource pooling:**
- Resources are now pooled **across the company** rather than by organizational unit[^15]
- Workloads are moved seamlessly between physical servers to ensure optimal efficiency and availability

**Benefits:**
- Further reduces the impact of:
  - Random variability
  - Time-of-day variability
  - Workload variability

**Application development:**
- New, cloud-optimized application models (Platform as a Service such as Azure) enable:
  - More efficient app development
  - Lower ongoing operations costs

#### Public Clouds

**All the same architectural elements as private clouds**, PLUS:

**Massive scale advantage:**
- Bring massively higher scale to bear on **all sources of variability**

**Unique capabilities:**
- **Only way** to diversify away:
  - Industry-specific variability
  - Full geographic element of time-of-day variability
- Bring **multi-tenancy benefits** into effect

#### How Private Clouds Address Adoption Concerns

Private clouds can address some of the previously mentioned adoption concerns:

##### Security and Privacy

**By having dedicated hardware:**
- Easier to bring within the corporate firewall
- May ease concerns around security and privacy

##### Regulatory, Compliance and Sovereignty

**Bringing a private cloud on-premise:**
- Can make it easier to address some of these concerns
- Especially those that arise with services that cross jurisdictional boundaries

**Decision criteria:**
In cases where these concerns weigh heavily in an IT leader's decision, an investment in a private cloud may be the best option.

##### Concerns Not Addressed by Private Clouds

**Private clouds do not really differ from public cloud regarding:**
- Maturity and performance

**Reasoning:**
- Public and private cloud technologies are developing in tandem
- Will mature together
- A variety of performance levels will be available in both public and private form
- Little reason to expect that one will have an advantage over another[^16]

---

### 3.4 Cost Trade-Off

#### Conceptual Advantage of Public Cloud

While it should be clear from the prior discussion that **conceptually the public cloud has the greatest ability to capture diversification benefits**, we need to get a better sense of the magnitude.

#### Diversification Benefits Comparison

**Public Cloud** addresses all sources of variability:
- ✓ Random
- ✓ Time of day
- ✓ Industry
- ✓ Multiple Resource

**Private Cloud** can address only a subset:
- ✓ Random
- ~ Time of day (limited)
- ✗ Industry
- ~ Multiple Resource (limited)

#### Cost Model Results

We modeled all of these factors, and the output is shown in Figure 22.

**The model shows two curves:**

**Lower curve (Public Cloud):**
- Same as the curve shown in Fig. 15
- Cost per server decreases dramatically with scale

**Upper curve (Private Cloud):**
- Higher cost at every scale point
- Due to:
  - Greater impact of demand aggregation
  - Multi-tenancy effect

**Scale considerations:**
- Global scale public clouds are likely to become extremely large:
  - At least **100,000 servers** in size
  - Possibly much larger
- Size of an organization's private cloud will depend on:
  - Its demand for IT
  - Its budget for IT

#### Cost Analysis by Organization Size

##### Very Small Organizations (<100 servers)

**Finding:**
Private clouds are **prohibitively expensive** compared to public cloud.

**Conclusion:**
The only way for these small organizations or departments to share in the benefits of at-scale cloud computing is by **moving to a public cloud**.

**Cost premium:**
Approximately **40x** cost benefit for SMBs

##### Large Organizations (~1,000 servers)

**Finding:**
Private clouds are feasible but come with a **significant cost premium**.

**Cost premium:**
About **10 times the cost** of a public cloud for the same unit of service.

**Due to the combined effect of:**
- Scale
- Demand diversification
- Multi-tenancy

##### Additional Considerations for Private Clouds

**Beyond TCO increase:**

**Upfront investment required:**
- Private clouds require upfront investment to deploy
- Investment must accommodate peak demand requirements
- Involves separate budgeting and commitment
- **Increases risk**

**Public clouds advantage:**
- Can generally be provisioned entirely on a **pay-as-you-go basis**
- No upfront investment needed

---

### 3.5 Finding Balance Today: Weighing the Benefits of Private Cloud against the Costs

#### Framework for Analysis

We've mapped a view of how public and private clouds measure up:

**Vertical axis:** Measures the public cloud cost advantage
- From prior analysis: Public cloud has inherent economic advantages
- Partially depend on customer size
- Bubbles' vertical position is dependent on the size of the server installed base

**Horizontal axis:** Represents the organization's preference for private cloud

**Bubble size:** Reflects the total server installed base of companies of each type

**Bottom-right quadrant:** Represents the most attractive areas for private clouds
- Relatively low cost premium
- High preference

#### Current State Analysis

**Segments plotted:**

**High public cloud preference (left side):**
- SMB (fewer than 200 servers) - Largest bubble
- Academic institutions

**Medium preference:**
- Medium-size Enterprise (200–1,500 servers)
- Large Enterprise (1,500+ servers)

**High private cloud preference (right side):**
- Government (fragmented) - High on vertical axis
- Government (consolidated) - Shaded as "Most likely private cloud candidates (current state)"

#### Important Acknowledgment

**This is a simplified view.**

IT is not monolithic within any of these industry segments. Each organization's IT operation is segmented into **workload types**, such as:
- Email
- ERP
- CRM
- Collaboration
- And others

**Each workload type has:**
- Different level of sensitivity
- Different scale

#### Cloud-Ready Workloads (2010 Survey Data)

CIO surveys reveal that preference for public cloud solutions currently **varies greatly across workloads**.

Survey question: *"In the next 12-24 months, please indicate if a cloud offering would augment on-premise offering or completely replace it"*

**Results (ordered by cloud readiness):**

| Workload | Augment with Cloud | Fully Deploy on Cloud |
|----------|-------------------|----------------------|
| CRM | ~40% | ~60% |
| LOB Applications | ~50% | ~50% |
| Enterprise Portals | ~45% | ~55% |
| Business Intelligence | ~45% | ~55% |
| Personal Productivity Software | ~40% | ~60% |
| Messaging Applications | ~45% | ~55% |
| Content Management Software | ~50% | ~50% |
| Data Storage | ~50% | ~50% |
| Utilities/Management Software | ~45% | ~55% |
| Application Platforms & Development | ~50% | ~50% |
| Conferencing Tools | ~45% | ~55% |
| Security Software | ~50% | ~50% |
| Supply Chain | ~75% | ~25% |
| ERP | ~85% | ~15% |

#### Application Portfolio Complexity

**An additional factor:**

Many app portfolios have been developed over the past **15-30 years** and are **tightly woven together**.

**This particularly holds true for:**
- ERP and related custom applications at larger companies
- Companies with more sizable application portfolios

**Apps that are more 'isolated':**
- May be more easily deployed in the cloud
- Examples:
  - CRM
  - Collaboration
  - New custom apps

**Integration needs:**
Some of those apps may need to be integrated back to current on-premises apps.

#### Avoiding the "Horseless Carriage Syndrome"

Before we draw final conclusions, we need to make sure we **avoid the "horseless carriage syndrome"** and consider the likely shift along the two axes (economics and private preference).

---

### 3.6 The Long View: Cloud Transition Over Time

#### The Importance of Long-Term Vision

**As pointed out in the introduction:**
It is dangerous to make decisions during the early stages of a disruption without a clear vision of the end state.

**IT leaders need to:**
- Design their architecture with a long term vision in mind
- Consider how the long term forces will impact the position on the framework

#### Two Important Shifts Expected

We expect two important shifts to take place:

##### Shift 1: Economic Benefit of Public Cloud Will Grow Over Time (Upward Shift)

**Reasoning:**
- As more and more work is done on public clouds
- The economies of scale described in Section 2 will kick in
- The cost premium on private clouds will increase over time
- Customers will increasingly be able to tap into:
  - Supply-side savings
  - Demand-side savings
  - Multi-tenancy savings

**Visual representation:**
Upward arrows showing movement along vertical axis

##### Shift 2: Barriers to Cloud Adoption Will Begin to Fall (Leftward Shift)

**Reasoning:**
Many technology case studies show that, over time, concerns over issues will be addressed:
- Compatibility
- Security
- Reliability
- Privacy

**This will likely also happen for the cloud.**

**Visual representation:**
"SHIFT OVER TIME" arrow pointing left
Movement along horizontal axis toward "Increasing comfort, Decentralized IT, New public-only services"

#### Factors Causing the Leftward Shift

##### Cloud Security Will Evolve

**Current state:**
Public clouds are in a relatively early stage of development, so naturally critical areas like reliability and security will continue to improve.

**Evidence of improvement:**
Data already suggests that **public cloud email is more reliable** than most on-premises implementations.

**PaaS security advantage:**
The automatic patching and updating of cloud systems greatly improves the security of all data and applications, as the majority of exploited vulnerabilities take advantage of systems that are out-of-date.

**Expert consensus:**
Many security experts argue there are no fundamental reasons why public clouds would be less secure; in fact, they are likely to become **more secure than on premises** due to:
- The intense scrutiny providers must place on security
- The deep level of expertise they are developing

##### Clouds Will Become More Compliant

**Types of compliance requirements:**
- Within an organization
- Industry
- Government (e.g., European Data Protection Directive)

**Current challenges:**
May currently be challenging to achieve with cloud without a robust development platform designed for enterprise needs.

**Future outlook:**
As cloud technologies improve, and as compliance requirements adapt to accommodate cloud architectures, cloud will continue to become more compliant, and therefore feasible for more organizations and workloads.

**Historical example: E-signatures**
- **Early days of Internet:** Not accepted for many contracts and documents
- **As technology improved:**
  - Authentication and encryption technology improved
  - Compliance requirements changed
- **Today:** Most contracts (including those for opening bank accounts and taking out loans) can be signed with an e-signature

##### The Large SMB/SaaS Constituency

**A formidable force of change:**

The large group of customers who are rapidly increasing reliance on public clouds:
- Small and medium businesses (SMBs)
- Consumers of Software as a Service (SaaS)

**Their impact:**
This growing constituency will continue to ask governments to **modernize legislation** to accommodate the shift to cloud.

**Result:**
This regulatory evolution will make public cloud a more viable alternative for large enterprises and thus move segments along the horizontal axis toward public cloud preference.

##### Decentralized IT (Also Known as 'Rogue IT') Will Continue to Lead the Charge

**Historical pattern:**

Many prior technology transitions were led **not by CIOs** but by:
- Departments
- Business decision makers
- Developers
- End users
- Often **in spite of the objections of CIOs**

**Examples:**

**PCs and servers:**
- Initially adopted by end users and departments
- Before they were officially embraced by corporate IT policies

**Mobile phones:**
- Consumer adoption is driving IT to support these devices

**Cloud computing:**
We're seeing a **similar pattern**:
- Developers and departments have started using cloud services
- Often without the knowledge of the IT group (hence the name "rogue clouds")

**Why this happens:**

**1. Impatience**
- Many business users will not wait for their IT group to provide them with a private cloud
- For these users, **productivity and convenience often trump policy**

**2. Budget constraints**
- Ever-increasing budgetary constraints can lead users and even departments to adopt cheaper public cloud solutions
- Would not be affordable from traditional channels

**Real-world example: New York Times**

When Derek Gottfrid wanted to:
- Process all **4TB** of the New York Times archives
- Host them online

He went to the cloud **without the knowledge** of the Times' IT department.[^17]

**The pressure of pricing transparency:**

The unprecedented **pricing transparency** that the public cloud offers will put further pressure from the CEO and CFO on CIOs to move to the public cloud.

**Recommendation for CIOs:**

CIOs should acknowledge that these behaviors are commonplace early in a disruption and either:
- Rapidly develop and implement a private cloud with the same capabilities, OR
- Adopt policies which incorporate some of this behavior, where appropriate, in IT standards

##### Perceptions Are Rapidly Changing

**Evidence: Strength in SaaS adoption in large enterprises**

Serves as proof of changing perceptions and indicates that even large, demanding enterprises are moving to the left on the horizontal axis (i.e., reduced private preference).

**Historical shift:**

**Just a few years ago:**
- Very few large companies were willing to shift their email (with all the confidential data that it contains) to a cloud model

**Today:**
- This is exactly what is happening

**Survey data:**

**2007 SaaS adoption:**
- 66% - Do not use SaaS and have no plans to use it
- 34% - Currently using or planning to use SaaS

**2010 SaaS adoption:**
- 90% - Currently using or planning to use SaaS
- 10% - Do not use SaaS and have no plans to use it

**Result:**

As positive use cases continue to spur more interest in cloud technology, this **virtuous cycle will accelerate**, driving greater interest in and acceptance of cloud.

#### Summary of Long-Term Outlook

**While there are real hurdles to cloud adoption today**, these will likely diminish over time.

**Potential new hurdles:**
While new, unforeseen hurdles to public cloud adoption may appear, the **public cloud economic advantage will grow stronger** with time as cloud providers unlock the benefits of economics we discussed in Section 2.

**Key insight:**

**Desire for private cloud** is mostly driven by:
- Security concerns
- Compliance concerns
- Around **existing workloads**

**BUT:**

The **cost effectiveness and agility of the public cloud** will enable **new workloads**.

#### The Automobile Analogy Revisited

**Cars became a huge success not simply because:**
- They were faster and better
- Eventually more affordable than horse-drawn carriages

**The entire transportation ecosystem had to change:**
- Highway systems
- Driver training programs
- Accurate maps and signage
- Targeted safety regulation
- Worldwide network of fueling infrastructure

**Each successive development improved the value proposition of the car.**

**Behavioral change:**
In the end, even people's living habits changed around the automobile:
- Resulted in the explosion of the suburbs in the middle part of the 20th century
- Created **"net new" demand** for cars by giving rise to the commuting professional class

**The positive feedback loop:**
This behavioral change represented a **massive positive feedback loop** that inexorably made the automobile an essential, irreplaceable component of modern life.

#### Cloud's Similar Trajectory

**We believe cloud will be enabled and driven not just by:**
- Economics
- Qualitative developments in technology and perception

**But by a series of shifts from:**
- IT professionals
- Regulators
- Telecom operators
- ISVs (Independent Software Vendors)
- Systems integrators
- Cloud platform providers

**As cloud is embraced more thoroughly, its value will increase.**

---

### 4. THE JOURNEY TO THE CLOUD

#### Understanding the Confusion

Because we are in the early days of the cloud paradigm shift, there is much confusion about the direction of this ongoing transformation.

**What we did in this paper:**
- Looked beyond the current technology
- Focused on the **underlying economics of cloud** to define the destination
- Where all of this disruption and innovation is leading our industry

#### Three Important Economies of Scale

Based on our analysis, we see a **long-term shift to cloud** driven by three important economies of scale:

1. **Larger datacenters** can deploy computational resources at significantly lower cost than smaller ones

2. **Demand pooling** improves the utilization of these resources, especially in public clouds

3. **Multi-tenancy** lowers application maintenance labor costs for large public clouds

**Additionally:**
The cloud offers **unparalleled levels of elasticity and agility** that will enable exciting new solutions and applications.

#### Opportunity for Businesses of All Sizes

For businesses of all sizes, the cloud represents **tremendous opportunity**.

##### Breaking the 80/20 Tradition

**Current problem:**
IT professionals spending **80 percent of their time and budget "keeping the lights on"**
- Few resources left to focus on innovation

**Cloud services will enable:**
- IT groups to focus more on **innovation**
- Leaving non-differentiating activities to reliable and cost-effective providers

##### Enabling New Solutions

**Cloud services will enable IT leaders to offer new solutions that were previously:**
- Seen as either cost prohibitive, OR
- Too difficult to implement

**This is especially true of cloud platforms (Platform as a Service), which:**
- Significantly reduce the time and complexity of building new apps
- Take advantage of all the benefits of the cloud

#### The Transition Won't Be Overnight

This future won't materialize overnight.

**IT leaders need to:**
1. Develop a new **5- to 10-year vision** of the future
2. Recognize that they and their organizations will play a **fundamentally new role** in their company
3. Plot a path that connects **where they are today to that future**

#### First Step: Segment Application Portfolio

An important first step is to **segment their portfolio of existing applications**.

**Framework for segmentation:**

**Two axes:**
- **Horizontal:** Private Cloud Preference →
- **Vertical:** Public Cloud Economics ↑

**Quadrants and example applications:**

**High Economics, Low Private Preference:**
- HPC/Batch
- Dev/Test
- Web

**High Economics, High Private Preference:**
- Packaged Biz Apps

**Low Economics, Low Private Preference:**
- Communications & Collaboration

**Low Economics, High Private Preference:**
- File Servers
- Custom Biz Apps

**Midsize Enterprise context noted on chart**

#### Decision Criteria for Each Application

**For some apps:**
- The economic and agility benefits may be very strong
- Should be migrated quickly

**However, barriers do exist today:**
- While we outlined in section 3 that many of them will be overcome over time
- Cloud may not be ready for some apps today

**For tightly integrated apps with fairly stable usage patterns:**
- It may not make sense to move them at all
- Similar to how some mainframe apps were never migrated to client/server

**For new custom apps:**
- Don't have the legacy problem
- BUT: Designing them in a scalable, robust fashion is not always an easy task
- **Cloud optimized platforms (Platform as a Service)** can dramatically simplify this task

#### The Delicate Balancing Act

This transition is a delicate balancing act.

**If the IT organization moves too quickly** in areas where the cloud is not ready:
- Can compromise business continuity
- Can compromise security
- Can compromise compliance

**If it moves too slowly:**
- Can put the company at a significant competitive disadvantage versus competitors who do take full advantage of cloud capabilities
- Giving up a cost, agility, or value advantage

**Additional risk of moving too slowly:**
- Increases the risk that different groups or individuals within the company will each adopt their own cloud solution in a fragmented and uncontrolled fashion (**"rogue IT"**)
- Wresting control over IT from the CIO

**Key insight:**
IT leaders who **stay ahead of the cloud trend** will be able to control and shape this transition; those who lag behind will increasingly lose control.

#### Leading the Transition

To lead the transition, IT leaders need to think about the **long term architecture** of their IT.

##### Emerging Role: Cloud Services Architect

Some see a new role emerging: **Cloud Services Architect**

**Responsibilities:**
- Determines which applications and services move to the cloud
- Determines exactly when such a move takes place
- Based on:
  - Business case
  - Detailed understanding of the cloud capabilities available

##### Starting Point: Taking Inventory

**This should start by taking inventory of:**
- The organization's resources
- The organization's policies

**Includes:**
An **application and data classification exercise** to determine:
- Which policy or performance requirements apply to which applications and data
- Examples: Confidential or top secret data retention requirements

**Based on this, IT leaders can determine:**
- What parts of their IT operation are suitable for public cloud
- What might justify an investment in private cloud

**Benefits of this approach:**
- Takes advantage of the opportunity of cloud
- Strikes balance between economics and security, performance, and risk

#### Choosing the Right Partner

To accomplish this, IT leaders need a partner who:

##### Committed to the Cloud Vision

**A partner who is:**
- Firmly committed to the **long-term vision of the cloud** and its opportunities
- Not hanging on to legacy IT architectures

##### Rooted in Current Reality

**At the same time, this partner needs to be:**
- Firmly rooted in the **realities of today's IT**
- Understands current challenges
- Knows how to best navigate the journey to the cloud

##### The Right Incentives

**IT leaders need a partner who is:**
- Neither incentivized to push for change faster than is responsible
- Nor to keep IT the same

##### Has Done the Hard Work

**Customers need a partner who has:**
- Done the hard work of figuring out how best to marry legacy IT with the cloud
- Rather than placing that burden on the customer by ignoring the complexities of this transformation

#### Microsoft's Cloud Commitment

**At Microsoft, we are "all in" on the cloud.**

##### Our Cloud Offerings

**We provide:**

**1. Commercial SaaS: Office 365**
- Features the applications customers are familiar with
- Like Exchange email and SharePoint collaboration
- Delivered through Microsoft's cloud

**2. Cloud Computing Platform: Windows Azure Platform**
- Enables customers to build their own applications and IT operations
- In a secure, scalable way in the cloud

##### Why Windows Azure

**Writing scalable and robust cloud applications is no easy feat.**

**We built Windows Azure to:**
- Harness Microsoft's expertise in building our cloud-optimized applications
- Like Office 365, Bing, and Windows Live Hotmail

**Rather than:**
Just moving virtual machines to the cloud

**We build:**
A **Platform as a Service** that reduces complexity for developers and IT administrators.

##### Microsoft's Partner Ecosystem

**Microsoft also brings to the cloud:**
- The **richest partner community in the world**
- Over **600,000 partners** in more than **200 countries**
- Servicing millions of businesses

**Already collaborating:**
We are already collaborating with thousands of our partners on the cloud transition.

**Together we are building:**
The most secure, reliable, scalable, available cloud in the world.

#### Microsoft's Understanding of IT Challenges

**Over the last three decades:**
Microsoft has developed strong relationships with:
- IT organizations
- Their partners
- Their advisors

**This offers us:**
An **unparalleled understanding** of the challenges faced by today's IT organizations.

**Microsoft is:**
- Both committed to the cloud vision
- Has the experience to help IT leaders on the journey

#### Microsoft's Track Record of Vision

**Microsoft has a long history of bringing to life powerful visions of the future.**

##### The PC Vision

**Bill Gates founded Microsoft on the vision of:**
Putting a PC in every home and on every desktop

**Context:**
In an era when only the largest corporations could afford computers.

**The journey that followed:**
Microsoft and our partners helped bring PCs to over **one billion homes and desktops**.

**Impact:**
- Millions of developers and businesses make their living on PCs
- We are fortunate to play a role in that

##### The Cloud Vision

**Now, we have a vision of:**
Bringing the power of cloud computing to every home, every office, and every mobile device.

**The driving force:**
The **powerful economics of cloud** drive all of us towards this vision.

**Join Microsoft and our partners on the journey to bring this vision to life.**

---

### Footnotes

[^1]: Source: Horseless Carriage Thinking, William Horton Consulting.

[^2]: Cloud in this context refers to cloud computing architecture, encompassing both public and private clouds.

[^3]: Source: "Dataquest Insight: Many Midsize Businesses Looking Toward 100% Server Virtualization". Gartner, May 8, 2009.

[^4]: Source: The Economics of Virtualization: Moving Toward an Application-Based Cost Model, IDC, November 2009.

[^5]: Not including app labor. Studies suggest that for low-efficiency datacenters, three-year spending on power and cooling, including infrastructure, already outstrips three-year server hardware spending.

[^6]: Power Utilization Effectiveness equals total power delivered into a datacenter divided by "critical power" – the power needed to actually run the servers. Thus, it measures the efficiency of the datacenter in turning electricity into computation. The best theoretical value is 1.0, with higher numbers being worse.

[^7]: Source: U.S. Energy Information Administration (July 2010) and Microsoft. While the average U.S. commercial rate is 10.15 cents per kilowatt hour, some locations offer power for as little as 2.2 cents per kilowatt hour.

[^8]: Source: James Hamilton, Microsoft Research, 2006.

[^9]: In this paper, we talk generally about "resource" utilization. We acknowledge there are important differences among resources. For example, because storage has fewer usage spikes compared with CPU and I/O resources, the impact of some of what we discuss here will affect storage to a smaller degree.

[^10]: Multiple applications can run on a single server, of course, but this is not common practice. It is very challenging to move a running application from one server to another without also moving the operating system, so running multiple applications on one operating system instance can create bottlenecks that are difficult to remedy while maintaining service, thereby limiting agility. Virtualization allows the application plus operating system to be moved at will.

[^11]: Source: The Economics of Virtualization: Moving Toward an Application-Based Cost Model, IDC, November 2009.

[^12]: To calculate economies of scale arising from diversifying random variability, we created a Monte Carlo model to simulate data centers of various sizes serving many random workloads. For each simulated DC, workloads (which are made to resemble hypothetical web usage patterns) were successively added until the expected availability of server resources dropped below a given uptime of 99.9 percent or 99.99 percent. The maximum number of workloads determines the maximum utilization rate at which the DC's servers can operate without compromising performance.

[^13]: Ideally, we would use the server utilization history of a large number of customers to gain more insight into such patterns. However, this data is difficult to get and often of poor quality. We therefore used web traffic as a proxy for the industry variability.

[^14]: New application development costs include only the cost of designing and writing the application and excluding the cost of hosting them on new infrastructure. Adding these costs results in the 80% / 20% split seen elsewhere.

[^15]: Aggregation across organizational units is enabled by two key technologies: live migration, which moves virtual machines while remaining operational, thereby enabling more dynamic optimization; and self-service provisioning and billing.

[^16]: Private clouds do allow for a greater degree of customization than public clouds, which could enhance performance for a certain computational task. Customization requires R&D effort and expense, however, so it is difficult to make a direct price/performance comparison.

[^17]: http://open.blogs.nytimes.com/2007/11/01/self-service-prorated-super-computing-fun/

---

### Document Metadata

**Title:** The Economics of the Cloud  
**Date:** November 2010  
**Publisher:** Microsoft Corporation  
**Authors:** Rolf Harms, Michael Yamartino  
**Document Type:** Technical White Paper  
**Pages:** 21  

**Source:** This document has been converted from PDF to Markdown format while preserving structure, content, and citations.
