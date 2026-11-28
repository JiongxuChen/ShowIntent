# 成员 D 接入交付

本扩展提供采样时钟检查、原始 ASR 事件接收、缓冲时间映射和团队语言适配；默认关闭。只新增本目录，不替换团队源码、配置、依赖文件或根 README。

## 安装与验证

在团队仓库根目录的选定 Python 环境执行：

```powershell
python -m pip install --no-deps ./extensions/member_d
python -m showintent_member_d check --team-root .
python -m unittest discover -s extensions/member_d/tests -v
python extensions/member_d/examples/team_bridge.py --team-root .
```

核心和合成示例使用标准库，无需下载模型或视频；安装源码包需要 setuptools 构建工具。文件 ASR 另外使用团队已有 Faster-Whisper、PyAV 与外部模型，参见本目录 README。接口及调用示例也保存在 README，接入不会自动更改正式入口。

## 当前团队版本

本次检查远程提交 `008d50afd96fb807f041beebdfd1ba87664e721f`。其十个语音源码/词表文件与冻结的 `ec60d47` 相同，因此保留原 pin，不改其他成员的语音文件。已重新通过 12 项 D 测试和 301 帧团队 B 合成接口检查。

当前 B 新增离线视觉后验确认和流式截止时间确认。本扩展只向既有语音桥接器交付事件；示例使用 B 的候选生成器检查接口，不替代正式确认策略，不绕过视觉确认，也不修改正式管线。

## 验证与数据范围

[可移植验证快照](reports/evidence/portable_validation.json) 记录干净环境安装、无可选依赖运行、F04 文件识别及已有文件未变化的检查。原 D 实验数值保存在 `reports/evidence/`，其 B 实验基线为 `ec60d47`，不是新版 B 的重新评分。

`README.md`、`SOURCE_MAP.json` 和原有报告保留打包时版本；其中本地发布状态描述对应打包时点。实际 GitHub 交付以本次提交为准。

不分发原视频、人工参考对白、完整转写或模型权重。F/G 视觉标签、物理实例、真实视觉并发与镜头效果仍由团队按分工验收。语音类别匹配不代表物理实例正确率。
