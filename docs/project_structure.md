# 项目结构

```text
src/           perception、intent、speech、camera、evaluation、streaming
scripts/       推理、下载、评价和视频导出入口
configs/       视觉、展示意图及语音配置
evaluation/    fruit、books、cups、drinks与元数据
outputs/       cache、results、benchmarks、stream
tests/         自动化测试与小型fixtures
docs/          A、B、C、D、offline、stream、project_structure、publishing
```

`src/intent`包含共用的候选生成、视觉时序、语音目标绑定、离线后验确认与流式截止确认。`src/streaming`集中进程、代理、调度、确认审计和缓存回放工具。`src/camera`负责稳定取景与高清渲染。

数据集每个场景使用一致的标注、清单、划分、协议、标注记录和轨迹映射文件。视频与模型自行准备。发布结果、缓存和评价的范围见 [outputs说明](../outputs/README.md)，具体运行见根目录README。

离线成片、同步分屏和延时分屏分别通过 `run_camera_collection`、`export_delayed_split` 生成。本地媒体缓存和导出文件受Git忽略，不属于发布数据。
