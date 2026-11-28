# 预测、缓存与评价

- `cache`：默认YOLO11m感知、离线原始ASR与时间轴，供无需模型的离线重放。
- `results`：默认23段纯视觉、纯语音、视听逐帧轨迹与评价。
- `benchmarks`：五模型完整评分与预测事件区间，按场景/模型组织；不发布非默认模型的大体积逐帧感知。
- `stream`：当前流式B回放轨迹、感知、实际ASR完成时间及模型运行/播放时序。意图评分与端到端运行速度分别理解。

流式 `playback-intent.jsonl` 是当前B视听结果，`playback-visual.jsonl` 是同一输入的纯视觉，`audio-only.jsonl` 是纯语音。发布轨迹来源注明为受控回放；保留的实测时序不包含一次新的当前B或C处理耗时。

`stream/render_inputs.json`登记导出视频所需的源文件哈希及代理参数。`stream_media`是受Git忽略的本地代理缓存。原视频、模型和导出成片不提交；新运行使用新输出目录。
