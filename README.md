# FunASR + SenseVoice 语音识别服务

基于 [FunASR](https://github.com/modelscope/FunASR) 和 **SenseVoiceSmall** 构建的多语言语音识别解决方案，支持自动语言检测、情感识别、声学事件检测等高级功能。同时支持直接从**视频文件**中提取音频进行识别。

## 功能特性

- **多语言支持**: 中文、英文、日文、韩文、粤语等 50+ 种语言
- **SenseVoice 集成**: 自动语言检测 (LID)、情感识别 (SER)、声学事件检测 (AED)
- **视频识别**: 直接从 MP4/AVI/MOV/MKV 等视频文件中提取音频并识别
- **实时会议记录**: 支持实时录音 + 自动分段 + 视频文件上传
- **说话人分离**: 分离音频中的不同说话人
- **说话人分离**: 区分不同说话人
- **时间戳**: 字级别时间戳
- **模型微调**: 使用自定义数据微调模型
- **API 服务**: RESTful API + WebSocket

## 快速开始

### 1. 环境要求

- Python >= 3.8
- Windows / Linux / macOS
- CPU 运行 (可选 GPU 加速)
- **FunASR >= 1.3.9**

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

或者使用项目启动脚本安装依赖：

```bash
python run.py --install
```

你也可以先安装依赖再预下载模型：

```bash
python run.py --install --download-models
```

### 3. 预下载模型 (可选)

```bash
python run.py --download-models
```

该命令会预下载当前项目主要使用的模型：
- `iic/SenseVoiceSmall`（主识别模型，支持自动语言检测、时间戳和标点）
- `iic/speech_campplus_sv_zh-cn_16k-common`（可选说话人分离模型）

如果你只需要基本转写，可先只下载 `SenseVoiceSmall`。

### 4. 启动服务

```bash
python run.py --start
```

如果需要指定监听地址和端口：

```bash
python run.py --start --host 0.0.0.0 --port 8000
```

### 5. 一键完成所有步骤

```bash
python run.py --all
```

### 6. 运行帮助

如果不加参数，脚本会显示帮助信息：

```bash
python run.py
```

### 7. 访问服务

- API 文档: http://localhost:8000/docs
- 演示页面: http://localhost:8000/demo
- 健康检查: http://localhost:8000/api/health

## 视频文件支持

本项目支持直接从视频文件中提取音频进行语音识别，无需手动转换。

### 支持的视频格式

| 格式 | 扩展名 |
|------|--------|
| MP4 | .mp4 |
| AVI | .avi |
| MOV | .mov |
| MKV | .mkv |
| WMV | .wmv |
| WebM | .webm |
| M4V | .m4v |

### 使用方式

上传视频文件时，系统会自动：
1. 保存上传的视频文件
2. 使用 ffmpeg 提取音频（16kHz 单声道 WAV）
3. 对提取的音频进行 ASR 识别
4. 返回识别结果

**注意：** 需要确保系统已安装 ffmpeg，并且添加到 PATH 环境变量。

### 安装 ffmpeg (Windows)

1. 下载 ffmpeg: https://www.gyan.dev/ffmpeg/builds/
2. 解压到 `C:\ffmpeg`
3. 将 `C:\ffmpeg\bin` 添加到系统 PATH
4. 验证: `ffmpeg -version`

## API 接口

### 1. 上传文件识别

**支持音频文件：**

```bash
curl -X POST "http://localhost:8000/api/recognize/file" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@example.wav" \
  -F "language=zh" \
  -F "enable_timestamp=true" \
  -F "enable_speaker=false"
```

**支持视频文件（自动提取音频）：**

```bash
curl -X POST "http://localhost:8000/api/recognize/file" \
  -F "file=@meeting.mp4" \
  -F "language=auto" \
  -F "auto_detect_language=true"
```

**响应:**

```json
{
  "success": true,
  "text": "识别结果文本",
  "language": "zh",
  "confidence": 0.95,
  "speaker_id": "speaker_1",
  "timestamps": [...],
  "processing_time": 1.23
}
```

### 2. WebSocket 实时识别

连接: `ws://localhost:8000/api/ws/recognize`

```javascript
const ws = new WebSocket('ws://localhost:8000/api/ws/recognize');

ws.onopen = () => {
  // 发送配置
  ws.send(JSON.stringify({
    type: 'config',
    params: { language: 'zh', chunk_duration: 0.6 }
  }));

  // 发送音频数据
  ws.send(JSON.stringify({
    type: 'audio',
    data: base64AudioData
  }));
};

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log('识别结果:', data.text);
};
```

### 3. 健康检查

```bash
curl http://localhost:8000/api/health
```

### 4. 获取模型信息

```bash
curl http://localhost:8000/api/models
```

## 模型微调

### 1. 准备数据

创建示例数据格式：

```bash
python fine_tune.py --create-sample --data ./data/train
```

数据格式 (`data/train/train.json`):

```json
{"audio": "path/to/audio1.wav", "text": "对应的文本内容"}
{"audio": "path/to/audio2.wav", "text": "另一句文本"}
```

### 2. 开始训练

```bash
python fine_tune.py \
  --data ./data/train \
  --output ./models/finetuned \
  --epochs 10 \
  --batch-size 8 \
  --lr 0.0001 \
  --device cpu
```

### 3. 评估模型

```bash
python fine_tune.py \
  --evaluate \
  --model-path ./models/finetuned \
  --test-data ./data/train/eval.json
```

## 项目结构

```
funasr_project/
├── api_server.py          # API 服务 (FastAPI)
├── asr_core.py            # ASR 核心服务
├── fine_tune.py           # 模型微调脚本
├── run.py                 # 一键启动脚本
├── config.yaml            # 配置文件
├── requirements.txt       # 项目依赖
├── data/                  # 数据目录
├── models/                # 模型目录
├── logs/                  # 日志目录
└── frontend/              # 前端文件
```

## 配置文件

`config.yaml` 包含所有可配置项：

- **models**: 模型配置（支持新版 FunASR 模型名称）
- **audio**: 音频参数
- **realtime**: 实时识别配置
- **server**: API 服务配置
- **training**: 微调参数

### 模型配置说明 (FunASR >= 1.3.9)

```yaml
models:
  sensevoice:
    model_id: "iic/SenseVoiceSmall"
    model_revision: "master"
    description: "SenseVoiceSmall 多语言语音识别模型，支持自动语言检测、时间戳和标点"

  sv:
    model_id: "iic/speech_campplus_sv_zh-cn_16k-common"
    model_revision: "v2.0.4"
    description: "说话人分离模型"

```

本项目当前默认使用 `SenseVoiceSmall` 作为主识别模型。它会处理音频转写、时间戳和标点。如果需要说话人分离，系统会加载 `cam++` 模型。

**注意：** 如果你希望使用传统独立 ASR 模型作为回退，可以在 `config.yaml` 中保留或配置 `zh_asr` / `en_asr` / `ja_asr` / `multilingual`、`vad` 和 `punc`。

## 支持的语言

本项目当前默认使用 `SenseVoiceSmall` 作为主识别模型，支持自动语言检测和多语言识别。

| 语言 | 代码 | 默认模型 |
|------|------|------|
| 中文 | zh | SenseVoiceSmall |
| 英文 | en | SenseVoiceSmall |
| 日文 | ja | SenseVoiceSmall |
| 韩文 | ko | SenseVoiceSmall |
| 粤语 | yue | SenseVoiceSmall |
| 自动检测 | auto | SenseVoiceSmall (推荐) |

## SenseVoice 使用说明

本项目已集成 **SenseVoiceSmall** 模型，支持以下增强功能：

### 功能特性

| 功能 | 说明 | 参数 |
|------|------|------|
| **ASR** | 自动语音识别 | - |
| **LID** | 语言识别 (Language Identification) | `auto_detect_language=true` |
| **SER** | 情感识别 (Speech Emotion Recognition) | `enable_emotion=true` |
| **AED** | 声学事件检测 (Acoustic Event Detection) | `enable_acoustic_events=true` |

### 使用示例

**自动语言检测 + 情感识别:**

```bash
curl -X POST "http://localhost:8000/api/recognize/file" \
  -F "file=@example.wav" \
  -F "language=auto" \
  -F "auto_detect_language=true" \
  -F "enable_emotion=true" \
  -F "enable_acoustic_events=true"
```

**响应:**

```json
{
  "success": true,
  "text": "识别结果文本",
  "language": "zh",
  "detected_language": "zh",
  "confidence": 0.95,
  "emotion": "happy",
  "acoustic_events": ["laughter", "applause"],
  "processing_time": 1.23
}
```

## 常见问题

### 1. Windows 安装问题

如果遇到编译错误，建议先安装 Visual C++ Build Tools：

```bash
pip install --upgrade setuptools wheel
pip install -r requirements.txt
```

### 2. 模型下载慢

可以手动下载当前项目主模型：

```python
from modelscope import snapshot_download
snapshot_download("iic/SenseVoiceSmall")
```

如果你需要说话人分离，也可以额外下载：

```python
snapshot_download("iic/speech_campplus_sv_zh-cn_16k-common")
```

### 3. 模型加载失败 (model is not registered)

如果看到类似错误：
```
model 'iic/speech_fsmn_vad_zh-cn-16k-common' is not registered.
```

这通常是因为当前 FunASR 版本使用了新的模型注册机制，旧版 ModelScope 名称不再直接支持。

**解决方案：**

本项目当前默认使用 `iic/SenseVoiceSmall` 作为主识别模型，并支持 `iic/speech_campplus_sv_zh-cn_16k-common` 用于说话人分离。

如果你仍然希望保留旧版配置，应当在 `config.yaml` 中使用最新可用模型名称：

- `sensevoice`: `iic/SenseVoiceSmall`
- `sv`: `iic/speech_campplus_sv_zh-cn_16k-common`
旧版名称仅作为回退参考，当前主流程建议直接使用 `SenseVoiceSmall`。

### 4. CPU 内存不足

可以尝试：
- 减小 batch_size
- 使用更小的模型
- 增加虚拟内存

## 相关链接

- [FunASR GitHub](https://github.com/modelscope/FunASR)
- [FunASR 文档](https://github.com/modelscope/FunASR/blob/main/README_zh.md)
- [ModelScope](https://www.modelscope.cn/)

## 更新日志

### 2026-06-03

**修复内容：**
- **模型兼容性**: 统一当前项目使用的模型配置，默认主识别模型切换为 `iic/SenseVoiceSmall`，并保留 `iic/speech_campplus_sv_zh-cn_16k-common` 作为说话人分离模型。
- **代码修复**: 修复 `asr_core.py` 中 `save_temp_wav` 方法的 `tmp.file` 拼写错误（应为 `tmp_file.name`）
- **增强功能**: 添加模型加载回退机制，当配置的模型名称加载失败时自动尝试通用名称
- **文档更新**: 更新 README.md 中的模型名称对照表和配置说明

## License

本项目基于 FunASR 开源协议。