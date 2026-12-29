# 2026-12-29 研究检查：MimicNow 源码与评测边界

检查时间 2026-12-29 北京时间。12 月 25 日的 [MimicNow 简报](../2026-12-25/README.md) 当时未核实代码资产；本次首次确认其[作者仓库](https://github.com/wangyenjen/MimicNow)可公开读取，并对固定提交 [`2bbaa6b4e36cc10c2568f1e21d23afaec352feec`](https://github.com/wangyenjen/MimicNow/tree/2bbaa6b4e36cc10c2568f1e21d23afaec352feec)做静态检查。该提交的 GitHub 页面标注 2026-12-28 04:06:19 UTC−08:00；这是提交日期，不能据此断言仓库首次公开时间。本次仅核说明、配置与训练/评测入口，未安装、执行或复现。

## 对 Q1 训练最有用的细节

1. **15 分钟不是所有准备和评测时间的总和。** 固定提交的 [README](https://github.com/wangyenjen/MimicNow/blob/2bbaa6b4e36cc10c2568f1e21d23afaec352feec/README.md) 说明作者报告的运行预先热身编译缓存，热身约 8 分钟；训练预算 900 秒从训练进程启动算至保存检查点，评测另运行，作者估计单张 RTX 5090 全库评测约 5 分钟。数据准备、环境建立及不同硬件成本需另计，不能据此预估 Q1 用时。
2. **规模与采样。** [配置](https://github.com/wangyenjen/MimicNow/blob/2bbaa6b4e36cc10c2568f1e21d23afaec352feec/configs/mimicnow.yaml)列出 4,320 个并行环境（含 256 个保留验证环境）、32 步想象长度、世界模型 8 步训练窗口，并对筛出的失败片段分配重置比例。它解释了作者的采样组织，而非 Q1 应达到的硬指标；实际 Q1 可用参考和资源按项目记录处理。
3. **零失败的定义有限。** [评测入口](https://github.com/wangyenjen/MimicNow/blob/2bbaa6b4e36cc10c2568f1e21d23afaec352feec/scripts/evaluate.py)说明每段从首帧开始；骨盆高度误差超过 0.25 米或朝向矩阵的 Rzz 元素误差超过 0.8 即判失败。评测使用固定摩擦、无随机化及观测/重置噪声，并从作者说明的可行初态开始；零失败不等同任意外力、所有随机初始状态或全部动作真机可靠。

## 资产、证据和建议

作者 README 标注代码 Apache 2.0、数据不随仓库提供且 BONES-SEED 有访问条件，并列出十个检查点；本次仅对 `checkpoints/mimicnow_seed0.pt` 做 HTTP HEAD，收到 200 和约 36.5 MB 内容长度，未下载、解析或校验权重，其他检查点未核。代码核验层级仅为 README、YAML、训练和评测入口局部静态阅读；未核完整实现，也未验证结果。资产条件仅是作者复现说明，不构成项目数据硬门槛，本任务不处理凭据或获取数据。

现在仍先完成既有 SuperMimic for Q1 训练与跟随基线，比较时分别记录参考、采样、训练时钟、缓存准备、评测范围与成功定义；后续再考虑课程和接触附近模型误差。不同 GPU 的 GPU 小时不能直接比较等价算力。

## 工程与覆盖

12 月 29 日 cs.RO 最新可见仍是 12 月 25 日公告；本次未系统覆盖其他分类。huanyu SSH 超时，当前 `/opt/data/private/ZHY` 的工程、训练、Git 和 BONES 接收状态未独立核实。原 `/tmp/yuanqi-watch-20261224` 出现大量删除及 remote 配置变化，本次未修改，另建独立检出并根据远端当前分支维护研究记录。未运行训练、安装依赖、下载模型或操作真机。
