# zstt vs transcribe.cpp 全方位 benchmark


## 结论摘要

1. **严格 CPU（4 线程、关闭 Accelerate/GPU）整体几何均值 t/z=0.57×**：transcribe.cpp 总体更快；zstt 只在 7/44 个 cell 领先。
2. **zstt 的主要 CPU 优势在 reference/BF16 大型模型**：Fun-ASR ref 快约 5.5×、Qwen3 ref 快约 2.5×、Moonshine ref 快约 1.7×。这不代表 transcribe.cpp 模型错误，而是其 BF16 strict-CPU 内核路径非常慢；`cpu_accel` 也没有明显改善这些 BF16 reference cells。
3. **Q8 上 transcribe.cpp 几乎全面领先**（zstt 仅 1/22 cell 领先，整体 t/z=0.38×）。直接原因是 zstt Q8 目前先反量化为 f32 再做 NEON FMA，而 ggml 使用专门的 Q8 整数点积/矩阵内核；因此 zstt 只得到较低内存带宽收益，没有得到 int8 compute 收益。
4. **GPU 上 transcribe.cpp/Metal 除 Moonshine 长音频外全面大幅领先**。但这不是同后端纯算法对比：zstt 是 Vulkan→MoltenVK，transcribe.cpp 是原生 Metal，且 Metal graph offload 覆盖更完整。SenseVoice/Cohere/Nemotron/Qwen 上常见 10–30× 差距；Moonshine dots 上 zstt 反而快 1.7–2.9×。
5. **准确率总体接近，说明两边数值实现都基本正确**。Cohere 两种精度在 39/39 条上规范化输出 100% 一致；Whisper ref 一致率 97.4%。差异主要来自分词后处理、标点/数字格式、chunk 边界和解码细节。
6. **Fun-ASR 是准确率上最明显的 zstt 优势**：多语言 micro ER 7.88–8.22% vs transcribe.cpp 14.73%，中文差距尤其大（zstt 6.8–7.8% CER vs 26.2%）。LibriSpeech 也略优（1.07% vs 2.14% WER）。
7. **内存没有单一赢家**。zstt 在 Fun-ASR/Qwen/Nemotron-ref 短样本 peak 更低；但长音频 chunk parallelism 会让 zstt scratch/peak 随 chunk 数增长，例如 SenseVoice dots 1.6 GiB vs transcribe.cpp 约 130 MiB。transcribe.cpp 的 Cohere reference 则异常保留约 2 GiB footprint。权重文件体积还需单独看，zstt Q8 在 Cohere/Qwen 上比 transcribe.cpp Q8 大 19–24%。

## 方法与口径

- 机器：Apple M5 Pro，18 CPU cores，64 GiB RAM，macOS；正式计时在无其他重型 CPU 任务时重跑。版本：zstt `d8b3687` / Zig 0.17.1；transcribe.cpp `fcdf11c`（本地仅修改 bench 工具参数，不修改推理库）。
- 两边使用同一上游模型与同一 WAV；zstt 读 HF checkpoint/其兼容 Q8 GGUF，transcribe.cpp 读其发布 GGUF（两边 GGUF layout 不兼容，无法逐字节同文件测试）。
- 热态推理：模型各加载一次后，用逐次交替的 paired persistent-process 协议测 median；小/中型 1 warmup + 5 iterations，大型 1 warmup + 2 iterations。CPU 主表固定 4 threads，`transcribe --backend cpu` 是 strict CPU（不用 Accelerate/AMX/GPU）。
- 音频：jfk 11.0 s、dots 35.3 s、zh-short、zh-long；Moonshine 仅英文。大型自回归模型严格 CPU 只测短样本，避免单个 cell 主导数小时。
- 准确率：25 条 LibriSpeech test-clean（25 个不同 speaker）+ 14 条 de/en/es/fr/ja/ko/zh 样本；whisper-normalizer 规范化，英文/欧洲语言 WER，zh/ja/ko CER。
- 内存为 macOS `phys_footprint` peak；文件 mmap/共享页统计方式与 RSS 不同，因此同时列出权重文件体积。

## CPU 热态速度：聚合

| 范围 | t/z 几何均值 | zstt更快单元 |
|---|---:|---:|
| 全部 | 0.57× | 7/44 |
| reference | 0.86× | 6/22 |
| Q8_0 | 0.38× | 1/22 |

### 按模型聚合

| 模型 | ref t/z | Q8 t/z |
|---|---:|---:|
| cohere-transcribe-2.0-nano | 0.31× | 0.22× |
| fun-asr-nano-2512 | 5.52× | 0.28× |
| moonshine-tiny | 1.74× | 1.05× |
| nemotron-3.5-asr-streaming-0.6b | 0.53× | 0.38× |
| qwen3-asr-0.6b | 2.54× | 0.19× |
| sensevoice-small | 0.65× | 0.47× |
| whisper-tiny | 0.83× | 0.54× |

### CPU 全矩阵

| 模型 | 精度 | 样本 | zstt ms (×RT) | transcribe.cpp ms (×RT) | t/z (>1=zstt快) | 文本一致 |
|---|---:|---|---:|---:|---:|---:|
| cohere-transcribe-2.0-nano | q8 | dots | 4021.3 (8.8×) | 942.6 (37.5×) | 0.23× | 否 |
| cohere-transcribe-2.0-nano | q8 | jfk | 1174.9 (9.4×) | 261.9 (42.0×) | 0.22× | 是 |
| cohere-transcribe-2.0-nano | q8 | zh-long | 3623.1 (8.6×) | 795.8 (39.1×) | 0.22× | 是 |
| cohere-transcribe-2.0-nano | q8 | zh-short | 1210.1 (9.1×) | 269.4 (40.8×) | 0.22× | 是 |
| cohere-transcribe-2.0-nano | ref | dots | 4226.5 (8.4×) | 1447.1 (24.4×) | 0.34× | 否 |
| cohere-transcribe-2.0-nano | ref | jfk | 1364.2 (8.1×) | 397.1 (27.7×) | 0.29× | 是 |
| cohere-transcribe-2.0-nano | ref | zh-long | 3771.2 (8.3×) | 1229.6 (25.3×) | 0.33× | 是 |
| cohere-transcribe-2.0-nano | ref | zh-short | 1420.5 (7.7×) | 428.0 (25.7×) | 0.30× | 是 |
| fun-asr-nano-2512 | q8 | jfk | 1649.5 (6.7×) | 457.6 (24.0×) | 0.28× | 否 |
| fun-asr-nano-2512 | q8 | zh-short | 1471.1 (7.5×) | 415.0 (26.5×) | 0.28× | 否 |
| fun-asr-nano-2512 | ref | jfk | 1657.5 (6.6×) | 9121.5 (1.2×) | 5.50× | 否 |
| fun-asr-nano-2512 | ref | zh-short | 1506.0 (7.3×) | 8339.0 (1.3×) | 5.54× | 否 |
| moonshine-tiny | q8 | dots | 312.9 (112.9×) | 413.8 (85.4×) | 1.32× | 否 |
| moonshine-tiny | q8 | jfk | 95.2 (115.6×) | 79.6 (138.2×) | 0.84× | 是 |
| moonshine-tiny | ref | dots | 228.0 (155.0×) | 517.6 (68.3×) | 2.27× | 否 |
| moonshine-tiny | ref | jfk | 60.9 (180.5×) | 81.2 (135.5×) | 1.33× | 是 |
| nemotron-3.5-asr-streaming-0.6b | q8 | dots | 4112.0 (8.6×) | 1644.3 (21.5×) | 0.40× | 否 |
| nemotron-3.5-asr-streaming-0.6b | q8 | jfk | 1278.7 (8.6×) | 480.4 (22.9×) | 0.38× | 否 |
| nemotron-3.5-asr-streaming-0.6b | q8 | zh-long | 3432.1 (9.1×) | 1298.5 (24.0×) | 0.38× | 否 |
| nemotron-3.5-asr-streaming-0.6b | q8 | zh-short | 1197.5 (9.2×) | 443.6 (24.8×) | 0.37× | 否 |
| nemotron-3.5-asr-streaming-0.6b | ref | dots | 3793.6 (9.3×) | 2047.7 (17.3×) | 0.54× | 否 |
| nemotron-3.5-asr-streaming-0.6b | ref | jfk | 1144.0 (9.6×) | 600.7 (18.3×) | 0.53× | 否 |
| nemotron-3.5-asr-streaming-0.6b | ref | zh-long | 3425.7 (9.1×) | 1812.3 (17.2×) | 0.53× | 否 |
| nemotron-3.5-asr-streaming-0.6b | ref | zh-short | 1144.5 (9.6×) | 597.5 (18.4×) | 0.52× | 否 |
| qwen3-asr-0.6b | q8 | jfk | 4895.5 (2.2×) | 916.4 (12.0×) | 0.19× | 是 |
| qwen3-asr-0.6b | q8 | zh-short | 4688.5 (2.3×) | 865.1 (12.7×) | 0.18× | 是 |
| qwen3-asr-0.6b | ref | jfk | 5455.6 (2.0×) | 13851.9 (0.8×) | 2.54× | 是 |
| qwen3-asr-0.6b | ref | zh-short | 4986.4 (2.2×) | 12694.9 (0.9×) | 2.55× | 是 |
| sensevoice-small | q8 | dots | 1473.3 (24.0×) | 945.0 (37.4×) | 0.64× | 否 |
| sensevoice-small | q8 | jfk | 481.2 (22.9×) | 245.5 (44.8×) | 0.51× | 否 |
| sensevoice-small | q8 | zh-long | 3000.6 (10.4×) | 911.1 (34.2×) | 0.30× | 否 |
| sensevoice-small | q8 | zh-short | 480.1 (22.9×) | 245.2 (44.9×) | 0.51× | 否 |
| sensevoice-small | ref | dots | 1442.8 (24.5×) | 1202.3 (29.4×) | 0.83× | 否 |
| sensevoice-small | ref | jfk | 464.8 (23.7×) | 321.5 (34.2×) | 0.69× | 否 |
| sensevoice-small | ref | zh-long | 2380.2 (13.1×) | 1028.0 (30.3×) | 0.43× | 否 |
| sensevoice-small | ref | zh-short | 467.6 (23.5×) | 326.6 (33.7×) | 0.70× | 否 |
| whisper-tiny | q8 | dots | 542.7 (65.1×) | 305.0 (115.8×) | 0.56× | 否 |
| whisper-tiny | q8 | jfk | 251.2 (43.8×) | 141.5 (77.8×) | 0.56× | 是 |
| whisper-tiny | q8 | zh-long | 561.9 (55.4×) | 276.1 (112.7×) | 0.49× | 否 |
| whisper-tiny | q8 | zh-short | 235.1 (46.8×) | 130.2 (84.5×) | 0.55× | 是 |
| whisper-tiny | ref | dots | 435.1 (81.2×) | 396.5 (89.1×) | 0.91× | 否 |
| whisper-tiny | ref | jfk | 185.9 (59.2×) | 146.2 (75.2×) | 0.79× | 是 |
| whisper-tiny | ref | zh-long | 472.6 (65.8×) | 383.5 (81.2×) | 0.81× | 否 |
| whisper-tiny | ref | zh-short | 203.5 (54.0×) | 164.9 (66.7×) | 0.81× | 是 |

## CPU+Accelerate/AMX（transcribe `cpu_accel`；zstt 无等价开关仍用自身 CPU）

| 模型 | 精度 | 样本 | zstt ms (×RT) | transcribe.cpp ms (×RT) | t/z (>1=zstt快) | 文本一致 |
|---|---:|---|---:|---:|---:|---:|
| cohere-transcribe-2.0-nano | q8 | jfk | 1159.8 (9.5×) | 233.9 (47.0×) | 0.20× | 是 |
| cohere-transcribe-2.0-nano | ref | jfk | 1096.6 (10.0×) | 359.3 (30.6×) | 0.33× | 是 |
| fun-asr-nano-2512 | q8 | jfk | 1878.1 (5.9×) | 523.3 (21.0×) | 0.28× | 否 |
| fun-asr-nano-2512 | ref | jfk | 1894.0 (5.8×) | 10003.6 (1.1×) | 5.28× | 否 |
| qwen3-asr-0.6b | q8 | jfk | 5162.8 (2.1×) | 996.0 (11.0×) | 0.19× | 是 |
| qwen3-asr-0.6b | ref | jfk | 4454.8 (2.5×) | 13589.8 (0.8×) | 3.05× | 是 |
| whisper-tiny | q8 | jfk | 229.6 (47.9×) | 119.3 (92.2×) | 0.52× | 是 |
| whisper-tiny | ref | jfk | 236.0 (46.6×) | 151.1 (72.8×) | 0.64× | 是 |

## GPU 热态速度（zstt=Vulkan/MoltenVK；transcribe.cpp=Metal）

| 模型 | 精度 | 样本 | zstt ms (×RT) | transcribe.cpp ms (×RT) | t/z (>1=zstt快) | 文本一致 |
|---|---:|---|---:|---:|---:|---:|
| cohere-transcribe-2.0-nano | q8 | dots | 3940.4 (9.0×) | 185.6 (190.3×) | 0.05× | 否 |
| cohere-transcribe-2.0-nano | q8 | jfk | 1177.8 (9.3×) | 56.1 (195.9×) | 0.05× | 是 |
| cohere-transcribe-2.0-nano | ref | dots | 2631.9 (13.4×) | 214.0 (165.1×) | 0.08× | 否 |
| cohere-transcribe-2.0-nano | ref | jfk | 1094.1 (10.1×) | 64.2 (171.2×) | 0.06× | 是 |
| fun-asr-nano-2512 | q8 | dots | 7393.0 (4.8×) | 521.1 (67.8×) | 0.07× | 否 |
| fun-asr-nano-2512 | q8 | jfk | 1769.1 (6.2×) | 146.9 (74.9×) | 0.08× | 否 |
| fun-asr-nano-2512 | ref | dots | 4569.3 (7.7×) | 718.1 (49.2×) | 0.16× | 否 |
| fun-asr-nano-2512 | ref | jfk | 2025.5 (5.4×) | 194.3 (56.6×) | 0.10× | 否 |
| moonshine-tiny | q8 | dots | 258.4 (136.7×) | 426.0 (82.9×) | 1.65× | 否 |
| moonshine-tiny | q8 | jfk | 73.5 (149.7×) | 64.1 (171.6×) | 0.87× | 是 |
| moonshine-tiny | ref | dots | 155.2 (227.7×) | 454.5 (77.7×) | 2.93× | 否 |
| moonshine-tiny | ref | jfk | 56.5 (194.8×) | 60.1 (183.1×) | 1.06× | 是 |
| nemotron-3.5-asr-streaming-0.6b | q8 | dots | 3939.4 (9.0×) | 280.9 (125.8×) | 0.07× | 否 |
| nemotron-3.5-asr-streaming-0.6b | q8 | jfk | 1181.8 (9.3×) | 95.9 (114.7×) | 0.08× | 否 |
| nemotron-3.5-asr-streaming-0.6b | ref | dots | 5609.5 (6.3×) | 283.6 (124.6×) | 0.05× | 否 |
| nemotron-3.5-asr-streaming-0.6b | ref | jfk | 3754.3 (2.9×) | 96.3 (114.3×) | 0.03× | 否 |
| qwen3-asr-0.6b | q8 | dots | 19980.4 (1.8×) | 697.1 (50.7×) | 0.03× | 否 |
| qwen3-asr-0.6b | q8 | jfk | 5040.9 (2.2×) | 160.3 (68.6×) | 0.03× | 是 |
| qwen3-asr-0.6b | ref | dots | 15563.7 (2.3×) | 825.2 (42.8×) | 0.05× | 否 |
| qwen3-asr-0.6b | ref | jfk | 4373.3 (2.5×) | 203.9 (54.0×) | 0.05× | 是 |
| sensevoice-small | q8 | dots | 1430.7 (24.7×) | 127.1 (277.9×) | 0.09× | 否 |
| sensevoice-small | q8 | jfk | 453.1 (24.3×) | 53.0 (207.5×) | 0.12× | 否 |
| sensevoice-small | ref | dots | 2395.7 (14.7×) | 125.7 (281.0×) | 0.05× | 否 |
| sensevoice-small | ref | jfk | 1217.5 (9.0×) | 52.1 (211.1×) | 0.04× | 否 |
| whisper-tiny | q8 | dots | 469.4 (75.3×) | 122.0 (289.7×) | 0.26× | 否 |
| whisper-tiny | q8 | jfk | 196.6 (56.0×) | 42.5 (258.9×) | 0.22× | 是 |
| whisper-tiny | ref | dots | 332.0 (106.4×) | 177.1 (199.5×) | 0.53× | 否 |
| whisper-tiny | ref | jfk | 170.5 (64.5×) | 50.1 (219.4×) | 0.29× | 是 |

## 热态 peak memory footprint

| 模型 | 精度 | 样本 | zstt peak MiB | transcribe peak MiB |
|---|---:|---|---:|---:|
| cohere-transcribe-2.0-nano | q8 | dots | 954 | 290 |
| cohere-transcribe-2.0-nano | q8 | jfk | 301 | 130 |
| cohere-transcribe-2.0-nano | ref | dots | 959 | 2306 |
| cohere-transcribe-2.0-nano | ref | jfk | 307 | 2000 |
| fun-asr-nano-2512 | q8 | jfk | 132 | 299 |
| fun-asr-nano-2512 | ref | jfk | 168 | 300 |
| moonshine-tiny | q8 | dots | 185 | 104 |
| moonshine-tiny | q8 | jfk | 87 | 60 |
| moonshine-tiny | ref | dots | 189 | 103 |
| moonshine-tiny | ref | jfk | 101 | 57 |
| nemotron-3.5-asr-streaming-0.6b | q8 | dots | 987 | 619 |
| nemotron-3.5-asr-streaming-0.6b | q8 | jfk | 313 | 511 |
| nemotron-3.5-asr-streaming-0.6b | ref | dots | 990 | 328 |
| nemotron-3.5-asr-streaming-0.6b | ref | jfk | 316 | 223 |
| qwen3-asr-0.6b | q8 | jfk | 206 | 496 |
| qwen3-asr-0.6b | ref | jfk | 223 | 497 |
| sensevoice-small | q8 | dots | 1628 | 131 |
| sensevoice-small | q8 | jfk | 515 | 49 |
| sensevoice-small | ref | dots | 1635 | 130 |
| sensevoice-small | ref | jfk | 522 | 49 |
| whisper-tiny | q8 | dots | 192 | 68 |
| whisper-tiny | q8 | jfk | 125 | 70 |
| whisper-tiny | ref | dots | 199 | 78 |
| whisper-tiny | ref | jfk | 108 | 74 |

## 权重文件体积

| 模型 | zstt ref输入 | zstt Q8 | transcribe ref | transcribe Q8 |
|---|---:|---:|---:|---:|
| whisper-tiny | 144 MiB | 41 MiB | 146 MiB | 44 MiB |
| moonshine-tiny | 103 MiB | 34 MiB | 105 MiB | 34 MiB |
| sensevoice-small | 893 MiB | 242 MiB | 893 MiB | 241 MiB |
| cohere-transcribe-2.0-nano | 870 MiB | 621 MiB | 898 MiB | 503 MiB |
| qwen3-asr-0.6b | 1789 MiB | 968 MiB | 1499 MiB | 811 MiB |
| nemotron-3.5-asr-streaming-0.6b | 2434 MiB | 708 MiB | 2434 MiB | 716 MiB |
| fun-asr-nano-2512 | 1880 MiB | 851 MiB | 1590 MiB | 850 MiB |


## Whisper trim-padding 诊断

| 精度 | 样本 | zstt trim ms | transcribe ms |
|---|---:|---:|---:|
| ref | jfk | 366.8 | 176.9 |
| ref | dots | 492.1 | 661.2 |
| ref | zh-short | 98.1 | 193.9 |
| ref | zh-long | 510.8 | 414.7 |
| q8 | jfk | 645.9 | 151.2 |
| q8 | dots | 762.6 | 383.8 |
| q8 | zh-short | 139.0 | 154.5 |
| q8 | zh-long | 650.6 | 333.4 |

`--trim-padding` 不是等价可用配置：在 25 条 LibriSpeech 上它会触发长重复解码，micro WER 超过 600%（大量插入重复文本）。因此主测试保留 zstt 默认 exact-HF 30s padding；这也让短音频上的 zstt Whisper 多付固定编码成本。

## 准确率汇总

| 模型 | 精度 | zstt Libri WER | transcribe Libri WER | zstt 多语言ER | transcribe 多语言ER | 一致率 |
|---|---:|---:|---:|---:|---:|---:|
| cohere-transcribe-2.0-nano | q8 | 1.93% | 1.93% | 12.06% | 12.06% | 100.0% |
| cohere-transcribe-2.0-nano | ref | 1.93% | 1.93% | 12.06% | 12.06% | 100.0% |
| fun-asr-nano-2512 | q8 | 1.07% | 2.14% | 8.22% | 14.73% | 83.9% |
| fun-asr-nano-2512 | ref | 1.07% | 2.14% | 7.88% | 14.73% | 83.9% |
| moonshine-tiny | q8 | 3.00% | 3.00% | 15.87% | 14.29% | 92.6% |
| moonshine-tiny | ref | 3.00% | 3.00% | 15.87% | 15.87% | 100.0% |
| nemotron-3.5-asr-streaming-0.6b | q8 | 2.14% | 1.93% | 20.46% | 20.31% | 66.7% |
| nemotron-3.5-asr-streaming-0.6b | ref | 1.93% | 1.93% | 20.61% | 20.00% | 69.2% |
| qwen3-asr-0.6b | q8 | 1.71% | 1.93% | 18.63% | 17.86% | 79.5% |
| qwen3-asr-0.6b | ref | 1.93% | 1.93% | 18.63% | 17.71% | 82.1% |
| sensevoice-small | q8 | 3.00% | 3.00% | 19.25% | 19.03% | 63.6% |
| sensevoice-small | ref | 3.00% | 3.00% | 19.47% | 19.03% | 66.7% |
| whisper-tiny | q8 | 5.14% | 5.57% | 41.98% | 42.75% | 84.6% |
| whisper-tiny | ref | 5.57% | 5.57% | 41.98% | 41.53% | 97.4% |

## 多语言分语言错误率

| 模型 | 精度 | 引擎 | en | zh | ja | ko | de | es | fr |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cohere-transcribe-2.0-nano | q8 | zstt | 7.9% | 13.6% | 6.3% | 25.0% | 4.3% | 2.8% | 9.4% |
| cohere-transcribe-2.0-nano | q8 | tc | 7.9% | 13.6% | 6.3% | 25.0% | 4.3% | 2.8% | 9.4% |
| cohere-transcribe-2.0-nano | ref | zstt | 7.9% | 13.6% | 6.3% | 25.0% | 4.3% | 2.8% | 9.4% |
| cohere-transcribe-2.0-nano | ref | tc | 7.9% | 13.6% | 6.3% | 25.0% | 4.3% | 2.8% | 9.4% |
| fun-asr-nano-2512 | q8 | zstt | 9.5% | 7.8% | 7.9% | — | — | — | — |
| fun-asr-nano-2512 | q8 | tc | 9.5% | 26.2% | 7.9% | — | — | — | — |
| fun-asr-nano-2512 | ref | zstt | 9.5% | 6.8% | 7.9% | — | — | — | — |
| fun-asr-nano-2512 | ref | tc | 9.5% | 26.2% | 7.9% | — | — | — | — |
| moonshine-tiny | q8 | zstt | 15.9% | — | — | — | — | — | — |
| moonshine-tiny | q8 | tc | 14.3% | — | — | — | — | — | — |
| moonshine-tiny | ref | zstt | 15.9% | — | — | — | — | — | — |
| moonshine-tiny | ref | tc | 15.9% | — | — | — | — | — | — |
| nemotron-3.5-asr-streaming-0.6b | q8 | zstt | 7.9% | 39.8% | 12.7% | 27.5% | 12.8% | 7.0% | 20.0% |
| nemotron-3.5-asr-streaming-0.6b | q8 | tc | 7.9% | 39.8% | 15.1% | 26.2% | 8.5% | 8.5% | 18.8% |
| nemotron-3.5-asr-streaming-0.6b | ref | zstt | 7.9% | 39.8% | 13.5% | 28.1% | 8.5% | 7.0% | 21.2% |
| nemotron-3.5-asr-streaming-0.6b | ref | tc | 7.9% | 36.9% | 14.3% | 26.9% | 8.5% | 8.5% | 20.0% |
| qwen3-asr-0.6b | q8 | zstt | 7.9% | 28.2% | 15.9% | 26.2% | 6.4% | 4.2% | 23.5% |
| qwen3-asr-0.6b | q8 | tc | 7.9% | 30.1% | 14.3% | 26.9% | 4.3% | 4.2% | 17.6% |
| qwen3-asr-0.6b | ref | zstt | 7.9% | 28.2% | 15.9% | 26.2% | 6.4% | 4.2% | 23.5% |
| qwen3-asr-0.6b | ref | tc | 7.9% | 31.1% | 14.3% | 25.6% | 4.3% | 4.2% | 17.6% |
| sensevoice-small | q8 | zstt | 7.9% | 29.1% | 9.5% | 25.0% | — | — | — |
| sensevoice-small | q8 | tc | 9.5% | 26.2% | 8.7% | 26.2% | — | — | — |
| sensevoice-small | ref | zstt | 7.9% | 29.1% | 9.5% | 25.6% | — | — | — |
| sensevoice-small | ref | tc | 9.5% | 25.2% | 8.7% | 26.9% | — | — | — |
| whisper-tiny | q8 | zstt | 17.5% | 62.1% | 42.9% | 41.2% | 53.2% | 16.9% | 50.6% |
| whisper-tiny | q8 | tc | 17.5% | 59.2% | 42.9% | 41.9% | 53.2% | 16.9% | 58.8% |
| whisper-tiny | ref | zstt | 17.5% | 63.1% | 42.9% | 40.6% | 48.9% | 18.3% | 51.8% |
| whisper-tiny | ref | tc | 17.5% | 60.2% | 42.9% | 40.6% | 48.9% | 18.3% | 51.8% |


## 限制与解释注意事项

- 本测试是单机单硬件（Apple M5 Pro）结果；不能外推到 x86、CUDA 或 Linux Vulkan。
- “reference”不是统一 bitness：Whisper/Moonshine 上游是 FP32，Cohere/Qwen 上游主要是 BF16；表内列的是同一上游 checkpoint 的引擎可用输入。
- 两边 GGUF tensor layout 不兼容，因此 Q8 比较是“同上游模型、各自最佳可用 artifact”，不是逐字节同文件。artifact tensor coverage/embedding inclusion 也有差异。
- GPU 表是现实 macOS 配置对比（Vulkan/MoltenVK vs Metal），不是同 GPU API 的纯 kernel 对比。
- 准确率样本较小且 Fleurs 多语言只有每语言 2 条；适合发现实现性大差异，不适合宣称百分之零点几的统计显著领先。
- 长音频文本一致率低并不代表某一边错误：两边 chunking/streaming 边界和标点插入不同。准确率表看的是规范化后的 WER/CER。
- transcribe.cpp 仓库只在本地给 `transcribe-bench` 增加了 language/timestamps 参数（不修改推理库）；正式 paired 计时通过自定义 `transcribe-serve` 保持模型常驻。

