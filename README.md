# ShowIntent

ShowIntent根据手物交互、物体轨迹和语音证据，为商品介绍自动选择展示时机与目标，并生成稳定特写。系统提供离线处理与6秒缓冲的延时流式处理。语音帮助提前展示，同一目标必须获得视觉确认；流式还要求确认在画面播放截止前完成。

数据共23段视频、30次展示：水果11段，书籍、水杯、饮料各4段。水果作为开发场景，书籍、水杯和饮料作为评价场景。原视频与模型不随仓库发布，标注、默认感知缓存、预测及评价结果均已提供。

## 安装

使用Python 3.10或3.11，先安装适合本机的PyTorch，再执行：

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-open-vocabulary.txt
```

无需模型的B缓存重放只使用标准库。完整推理需要兼容的GPU运行库，或支持相应模型的CPU配置。镜头导出依赖与视频准备见 [C.md](docs/C.md)。

## 离线：三模态重放

```bash
python -m scripts.run_refined_b --out outputs/new_replay
```

读取 `outputs/cache/<场景>` 的YOLO11m感知、large-v3原始语音及媒体时间轴，生成23段纯视觉、纯语音和视听轨迹并评价。只验证单段可加 `--clips E04`。输出目录必须不存在。

离线视听只回溯保留随后获得视觉确认的语音候选，提前量最多600毫秒，不单独添加未确认展示。正式轨迹在 `outputs/results`，五模型评价在 `outputs/benchmarks`。

## 五模型推理与评价

备齐 `Example_Data1`～`Example_Data4` 的当前编号视频后：

```bash
python -m scripts.download_closed_set_models
python -m scripts.download_grounding_dino
python -m scripts.download_joint_models --models speech
python -m scripts.run_closed_set_benchmark --out outputs/new_benchmark
```

五种配置为YOLO11n、YOLO11m、YOLO11l、RT-DETR-L及场景先验Grounding DINO Tiny。均使用完整画面与手附近区域检测，并共享当前B和发布ASR；DINO额外获得场景候选类别，不能将其视为等信息模型排名。可用 `--models`、`--clips`、`--collections` 选择子集。仓库只发布默认模型的完整感知缓存，其余模型发布完整评分与预测时间区间。

需要重新识别语音时：

```bash
python -m scripts.run_speech --audio Example_Data2/E04.mp4 \
  --model models/faster-whisper-large-v3 --out outputs/speech_E04.jsonl \
  --mode offline --window-ms 6000 --context-ms 1500 --beam-size 5 \
  --device cuda --compute-type float32
```

重新ASR属于新的输入条件；检测模型对比默认使用相同语音，控制比较变量。

## 延时流式

备齐视频、`models/yolo11m.pt` 与 `models/faster-whisper-base`：

```bash
python -m scripts.run_stream_collection --suite all --out outputs/new_stream
```

默认为 `postconfirmed`：增强视觉长边1280、检测10Hz、base CPU int8/beam1、4秒音频块、6秒缓冲。每个提前帧必须有当前同目标语音候选及截止前完成的视觉确认。可加 `--clips D01 G01 E03 E04` 做小集合验证。

单视频：

```bash
python -m src.streaming.prepare_stream_proxy \
  --video Example_Data4/G04.mp4 --out outputs/input_G04.mp4
python -m scripts.run_delayed_stream \
  --video outputs/input_G04.mp4 --out outputs/new_G04 --device cuda
```

模型预热不计入输入时钟。固定缓冲能否持续维持，需检查实际吞吐、队列、帧完整性和播放迟滞，不能仅凭视频文件存在判断。

已提供23段当前B受控回放结果，及其感知、ASR实际完成时间与播放时序。它们用于检验意图策略，不代表重新完成了当前策略的端到端推理与延迟测量。

只复核发布评分，或从保存输入重新计算B：

```bash
python -m src.evaluation.stream --out outputs/stream_scores
python -m src.evaluation.stream --replay --out outputs/stream_replay
```

## 视频导出

```bash
python -m scripts.run_camera_collection --out outputs/camera --render
python -m scripts.run_camera_collection --out outputs/compare --compare
python -m scripts.export_delayed_split --out outputs/delayed_split
```

离线导出从原片读取像素；延时分屏读取当前发布B轨迹及实测播放时间，缺少代理时根据校验后的原片自动准备。C的亮度锐化、高清输出和稳定取景用于导出。独立安装、原片路径、截图与短片操作见 [C.md](docs/C.md)。视频及本地代理不提交GitHub。

## 指标与说明

YOLO11m离线视听事件F1为0.949、覆盖率87.00%；场景先验DINO为0.903、94.55%。延时流式YOLO11m受控回放为0.933、83.05%。事件判断与覆盖时间是不同维度，仍须结合误触发时长、边界误差和目标正确性理解结果。纯语音不提供物体定位。

- [A视觉](docs/A.md)、[B意图](docs/B.md)、[C取景](docs/C.md)、[D语音](docs/D.md)
- [离线五模型、三模态与逐视频指标](docs/offline.md)
- [流式方法、因果约束与逐视频指标](docs/stream.md)
- [项目结构](docs/project_structure.md)、[GitHub发布](docs/publishing.md)

```bash
python -m pytest -q
```
