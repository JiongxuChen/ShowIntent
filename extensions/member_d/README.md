# ShowIntent 成员 D：独立扩展

本目录是本地已完成 D 工作的交接扩展，命名空间为 `showintent_member_d`。整体放入团队仓库的 `extensions/member_d/`，沿用团队现有 ASR、语言解释和 B；现有 `src/`、配置、数据、README 和依赖文件均保留。

已核验的团队基线为 `ec60d4720932b7356ddac917b82d689b11fc528c`。检查以实际语音文件/词表的 Git blob 为准；源内容变化会明确报错，文档或其他模块的变化不会被当成语音兼容性证明。

## 安装和检查

从团队仓库根目录，在选定 Python 环境中运行：

```powershell
# 核心包不新增第三方依赖；不触碰已有环境的依赖版本。
python -m pip install --no-deps -e extensions/member_d
python -m showintent_member_d check --team-root .
python -m unittest discover -s extensions/member_d/tests -v
python extensions/member_d/examples/team_bridge.py --team-root .
```

交接目录另有 wheel，可用 `python -m pip install --no-deps <wheel路径>` 安装。核心与合成接入示例不需要视频、模型或本地 D 工作区。

要执行文件识别，环境需已有 Faster-Whisper 1.2.1、PyAV 16.1.0 及其依赖；项目测试环境记录见 [报告](reports/RESULTS.md)。按团队已有环境约束准备 ASR；本扩展没有自动安装、升级依赖或下载模型的步骤。

```powershell
python -m showintent_member_d check --team-root . --model-dir models/faster-whisper-base
python -m showintent_member_d transcribe --team-root . --audio Example_Data3/F04.mp4 --model-dir models/faster-whisper-base --output outputs/member_d/F04_new.jsonl
```

模型来源和每个文件校验值保存在包资源 `resources/asr_model.json`。输出必须使用新文件名，事件/元数据/窗口任一文件已存在时均拒绝覆盖。源视频和权重不在交接包中。

`transcribe` 是文件分窗回放：输入按模拟到达时间限制，ASR 计算实测；并非麦克风实时采集。输出为 **未扣缓冲的 raw_completion**，旁边 `.meta.json` 标明口径。完整进程实测证据另见报告，不将文件命令冒充直播服务。

## 接到 B 的最小代码

```python
from pathlib import Path
from showintent_member_d import SpeechAddon
from src.speech.events import SpeechEvent as TeamEvent
from src.speech.bridge import SpeechEvidenceBridge

addon = SpeechAddon(team_root=Path('.'), enabled=True, buffer_ms=6000)
bridge = SpeechEvidenceBridge([], enabled=True)

# raw_wire 来自原始 ASR 完成事件；received_ms 是实际 IPC 收到的同一墙钟时间。
addon.receive(raw_wire, received_ms=received_ms, availability='raw_completion')

# 在媒体 source_ms 对应的缓冲处理时刻调用；wall_now_ms >= source_ms + 6000。
_, ready = addon.deliver(source_ms, wall_now_ms=wall_now_ms)
bridge.events.extend(TeamEvent.from_dict(wire) for wire in ready)
evidence = bridge.evidence_for(perception_packet)
intent = existing_b_engine.update(perception_packet, speech_evidence=evidence)
```

默认 `SpeechAddon()` 关闭，不要求团队路径、模型或额外依赖；无可用语音时向 B 交付空列表。每段录制创建新实例。切换开关时重建 D 实例和 B 桥接器，避免保留上一会话的证据。

时钟和职责约定：

- 内容时间为整数毫秒；原始完成时间、实际收到时间和媒体源时间分别记录。
- 缓冲只映射一次：`max(end_ms, received_ms-buffer_ms)`。已映射的源时间事件不能再调用 `receive(..., availability='buffered_source_once')`。
- 未到源时间的文字不提前解释上下文；过期、部分、重复和迟到旧结果有拒绝原因。
- 返回的是团队可解析的可选 `semantics` 字典。D 不输出实例 `target_id`、展示 `state` 或镜头指令。
- 实例绑定、视觉事实和最终状态由 B 决定；纯语音不提供裁剪框。

## 内容与边界

| 目录/文件 | 用途 |
|---|---|
| `src/showintent_member_d/` | 可安装的 D 时钟、交付与语言适配器 |
| `tests/`、`examples/` | 可移植协议测试及团队 B 合成接入例 |
| `SOURCE_MAP.json` | 原有 D 模块来源、逐文件哈希和少量移植改动 |
| `reports/` | 已完成工作的数值证据及范围说明 |
| `THIRD_PARTY_NOTICES.md` | 复用来源与许可证边界 |

D1–D8 已有代码和分析；本目录交付现有团队语音支路之外的新增适配能力。实验包含开发素材；F/G 视觉标签仍待 B/评价侧复核；E04 未计为本地 D 通过。全视觉并发与镜头效果未在 D 环境验收，D9/D10 未启动。

本包只在本地构建和检查，尚未上传 GitHub，也没有替团队项目指定新的开源许可证。
