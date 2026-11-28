# 来源与复用

本扩展从成员 D 本地开发模块生成少量可移植代码，来源、原始/打包字节哈希及默认路径改动见 `SOURCE_MAP.json`。语音、类别与实例决策的职责边界保持不变。

识别直接调用 [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)，已测版本 1.2.1、源码基线 `65882eee9f5cdbeeb2d877f1131d48cf241b327d`，上游 MIT。音频解码复用其 `decode_audio` 与 PyAV；未在扩展中复制或重写 ASR、VAD、编解码器。

base 权重来自 [Systran/faster-whisper-base](https://huggingface.co/Systran/faster-whisper-base)，revision `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66`；模型卡标记 MIT。包资源保存校验清单，权重不随包分发。

语言解释器、词表、事件校验器和 B 运行代码来自团队 [ShowIntent](https://github.com/JiongxuChen/ShowIntent) 固定基线 `ec60d4720932b7356ddac917b82d689b11fc528c`，运行时从调用者指定的团队目录只读加载。扩展未携带团队源码副本；实际文件/词表须满足冻结 Git blob。

wheel 不携带第三方二进制依赖。Faster-Whisper、PyAV、CTranslate2 及其他依赖的许可证由对应安装包保留。本交接没有为成员原创模块或整个课程仓库额外授予开源许可。
