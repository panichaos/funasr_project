"""
FunASR API 服务
提供 RESTful API 和 WebSocket 实时识别接口
"""
import os
import sys
import json
import asyncio
import logging
from pathlib import Path
from typing import List, Optional
from datetime import datetime

import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException, Form, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from asr_core import FunASRService, TranscriptionResult, AudioPreprocessor, _is_nonempty, _as_list_if_tensor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 创建 FastAPI 应用
app = FastAPI(
    title="FunASR API Service",
    description="基于 FunASR 的语音识别 API 服务，支持实时/离线识别、说话人分离、时间戳",
    version="1.0.0"
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== 全局异常处理 ====================
from fastapi.exceptions import RequestValidationError
from fastapi import HTTPException as FastAPIHTTPException

@app.exception_handler(FastAPIHTTPException)
async def http_exception_handler(request, exc):
    """统一 HTTP 异常处理"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "message": exc.detail,
            "status_code": exc.status_code
        }
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    """统一验证异常处理"""
    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "message": f"请求参数错误: {str(exc)}"
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """统一异常处理"""
    logger.error(f"未处理的异常: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "message": f"服务器内部错误: {str(exc)}"
        }
    )


def format_seconds(seconds: float) -> str:
    """将秒数格式化为 HH:MM:SS.mmm"""
    try:
        total_ms = int(round((seconds or 0.0) * 1000))
    except Exception:
        total_ms = 0
    hours = total_ms // 3600000
    minutes = (total_ms % 3600000) // 60000
    secs = (total_ms % 60000) / 1000.0
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def speaker_label(speaker_id: Optional[str]) -> str:
    """将内部说话人 ID 映射为可读标签"""
    if not speaker_id:
        return "讲话人"
    if speaker_id.startswith("speaker_"):
        try:
            index = int(speaker_id.split("_", 1)[1])
            return f"讲话人{chr(ord('A') + max(0, index - 1))}"
        except Exception:
            return speaker_id
    return speaker_id


def format_speaker_text(result: TranscriptionResult, include_timestamp: bool = True, include_speaker: bool = True, use_raw_text: bool = False) -> str:
    """将识别结果格式化为时间-讲话人：文本"""
    if not result or (not result.text and not (use_raw_text and result.raw_text)):
        return ""

    start_time = getattr(result, "start_time", 0.0) or 0.0
    end_time = getattr(result, "end_time", 0.0) or 0.0

    if _is_nonempty(result.tokens):
        token_obj = _as_list_if_tensor(result.tokens)
        if isinstance(token_obj, list):
            begins = [t.get("begin_time", t.get("start_time", None)) for t in token_obj if isinstance(t, dict)]
            ends = [t.get("end_time", t.get("stop_time", None)) for t in token_obj if isinstance(t, dict)]
        else:
            begins = []
            ends = []
        begins = [t for t in begins if isinstance(t, (int, float))]
        ends = [t for t in ends if isinstance(t, (int, float))]
        if begins:
            start_time = min(begins)
        if ends:
            end_time = max(ends)

    parts = []
    if include_timestamp:
        time_text = format_seconds(start_time)
        if end_time and end_time > start_time:
            time_text = f"{format_seconds(start_time)}-{format_seconds(end_time)}"
        parts.append(time_text)

    if include_speaker and result.speaker_id:
        parts.append(speaker_label(result.speaker_id))

    formatted_prefix = "-".join(parts) if parts else ""
    if formatted_prefix:
        formatted_prefix += "："

    content_text = result.raw_text if use_raw_text and result.raw_text else result.text
    return f"{formatted_prefix}{content_text}"

# 全局 ASR 服务实例
asr_service: Optional[FunASRService] = None


# ============== Pydantic 模型 ==============

class RecognitionRequest(BaseModel):
    """识别请求"""
    language: str = Field(default="auto", description="语言 (zh/en/ja/multilingual/auto)")
    enable_timestamp: bool = Field(default=True, description="启用时间戳")
    enable_speaker: bool = Field(default=True, description="启用说话人分离")
    # SenseVoice 特有参数
    auto_detect_language: bool = Field(default=True, description="自动检测语言 (SenseVoice)")
    enable_emotion: bool = Field(default=False, description="启用情感识别 (SenseVoice SER)")
    enable_acoustic_events: bool = Field(default=False, description="启用声学事件检测 (SenseVoice AED)")


class RecognitionResponse(BaseModel):
    """识别响应"""
    success: bool
    text: str
    language: str
    duration: float
    confidence: float
    speaker_id: Optional[str]
    timestamps: Optional[List[dict]]
    processing_time: float


class StreamingConfig(BaseModel):
    """流式识别配置"""
    language: str = Field(default="zh", description="语言")
    chunk_duration: float = Field(default=0.6, description="音频块时长(秒)")
    enable_timestamp: bool = Field(default=True, description="启用时间戳")


# ============== 事件处理 ==============

@app.on_event("startup")
async def startup_event():
    """服务启动时初始化 ASR"""
    global asr_service
    try:
        config_path = "config.yaml"
        if not os.path.exists(config_path):
            config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
        asr_service = FunASRService(config_path)
        logger.info("ASR 服务初始化成功")
    except Exception as e:
        logger.error(f"ASR 服务初始化失败: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """服务关闭时清理资源"""
    global asr_service
    if asr_service:
        asr_service.unload_models()
        logger.info("ASR 服务已关闭")


# ============== RESTful API 路由 ==============

@app.get("/", response_class=HTMLResponse)
async def root():
    """API 首页"""
    return """
    <html>
        <head><title>FunASR API Service</title></head>
        <body style="font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px;">
            <h1>FunASR API Service</h1>
            <p>基于 FunASR 的语音识别服务</p>
            <h2>可用接口:</h2>
            <ul>
                <li><code>POST /api/recognize</code> - 离线语音识别</li>
                <li><code>POST /api/recognize/file</code> - 上传文件识别</li>
                <li><code>POST /api/recognize/stream</code> - 流式识别 (WebSocket)</li>
                <li><code>GET /api/health</code> - 健康检查</li>
                <li><code>GET /api/models</code> - 模型信息</li>
                <li><code>GET /docs</code> - API 文档</li>
            </ul>
            <p>访问 <a href="/docs">/docs</a> 查看详细 API 文档</p>
        </body>
    </html>
    """


@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "service": "FunASR API",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": asr_service.get_model_info() if asr_service else {}
    }


@app.get("/api/models")
async def get_models():
    """获取模型信息"""
    if not asr_service:
        raise HTTPException(status_code=503, detail="ASR 服务未初始化")
    return asr_service.get_model_info()


@app.post("/api/recognize")
async def recognize_audio(request: RecognitionRequest):
    """
    离线语音识别 (通过 URL 或文件路径)
    """
    return JSONResponse(content={
        "success": False,
        "message": "请使用 /api/recognize/file 上传音频文件进行识别"
    })


@app.post("/api/recognize/file")
async def recognize_file(
    file: UploadFile = File(..., description="音频文件 (wav/mp3/flac/m4a)"),
    language: str = Form(default="auto", description="语言 (zh/en/ja/multilingual/auto)"),
    enable_timestamp: bool = Form(default=True, description="启用时间戳"),
    enable_speaker: bool = Form(default=True, description="启用说话人分离"),
    # SenseVoice 特有参数
    auto_detect_language: bool = Form(default=True, description="自动检测语言 (SenseVoice)"),
    enable_emotion: bool = Form(default=False, description="启用情感识别 (SenseVoice SER)"),
    enable_acoustic_events: bool = Form(default=False, description="启用声学事件检测 (SenseVoice AED)")
):
    """
    上传音频文件进行语音识别 (支持 SenseVoice)

    - **file**: 音频文件
    - **language**: 语言代码 (zh/en/ja/multilingual/auto)，auto 表示自动检测
    - **enable_timestamp**: 是否启用时间戳
    - **enable_speaker**: 是否启用说话人分离
    - **auto_detect_language**: SenseVoice 自动检测语言
    - **enable_emotion**: SenseVoice 情感识别
    - **enable_acoustic_events**: SenseVoice 声学事件检测
    """
    if not asr_service:
        raise HTTPException(status_code=503, detail="ASR 服务未初始化")

    # 检查文件类型（支持音频和视频）
    allowed_extensions = ('.wav', '.mp3', '.flac', '.m4a', '.ogg', '.aac', '.mp4', '.avi', '.mov', '.mkv', '.wmv', '.webm')
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {file_ext}. 支持的类型: {allowed_extensions}"
        )

    import tempfile
    from video_utils import is_video_file, extract_audio_from_video, process_media_file

    start_time = datetime.now()
    audio_path = None
    extracted_audio_path = None

    tmp_path = None
    extracted_audio_path = None

    try:
        # 保存上传的文件
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        logger.info(f"收到识别请求: {file.filename}, 语言: {language}")

        # 如果是视频文件，先提取音频
        if is_video_file(tmp_path):
            logger.info(f"检测到视频文件，正在提取音频: {file.filename}")
            extracted_audio_path = extract_audio_from_video(tmp_path, sample_rate=16000)
            audio_path = extracted_audio_path
        else:
            audio_path = tmp_path

        # 执行识别
        results = asr_service.recognize_file(
            audio_path,
            language=language if not auto_detect_language else "auto",
            enable_timestamp=enable_timestamp,
            enable_speaker=enable_speaker,
            enable_emotion=enable_emotion,
            enable_acoustic_events=enable_acoustic_events
        )

        # 处理结果
        if results:
            processing_time = (datetime.now() - start_time).total_seconds()
            segments = []
            for index, result in enumerate(results, start=1):
                use_raw = enable_emotion and bool(result.raw_text)
                segments.append({
                    "index": index,
                    "text": result.text,
                    "raw_text": result.raw_text,
                    "formatted_text": format_speaker_text(
                        result,
                        include_timestamp=enable_timestamp,
                        include_speaker=enable_speaker,
                        use_raw_text=use_raw
                    ) or (result.raw_text if use_raw else result.text),
                    "speaker_id": result.speaker_id,
                    "start_time": result.start_time,
                    "end_time": result.end_time,
                    "confidence": result.confidence,
                    "timestamps": result.tokens if enable_timestamp else None,
                    "diarization_debug": getattr(result, 'diarization_debug', None)
                })

            response = {
                "success": True,
                "text": "",
                "formatted_text": "",
                "language": language,
                "confidence": 0.0,
                "speaker_id": results[0].speaker_id if results else None,
                "timestamps": results[0].tokens if enable_timestamp and results else None,
                "segments": segments,
                "processing_time": processing_time
            }

            if auto_detect_language and results[0].detected_language:
                response["detected_language"] = results[0].detected_language
            if enable_emotion:
                emotion_value = next((r.emotion for r in results if r.emotion), None)
                if emotion_value:
                    response["emotion"] = emotion_value
            if enable_acoustic_events:
                acoustic_events = []
                for r in results:
                    if _is_nonempty(r.acoustic_events):
                        ae_obj = _as_list_if_tensor(r.acoustic_events)
                        if isinstance(ae_obj, list):
                            acoustic_events.extend(ae_obj)
                        else:
                            acoustic_events.append(str(ae_obj))
                if _is_nonempty(acoustic_events):
                    response["acoustic_events"] = acoustic_events

            return response
        else:
            return {"success": False, "text": "", "message": "识别结果为空"}

    except Exception as e:
        logger.error(f"识别失败: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": f"识别失败: {str(e)}"}
        )

    finally:
        # 清理临时文件
        try:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
            if extracted_audio_path and os.path.exists(extracted_audio_path):
                os.unlink(extracted_audio_path)
        except Exception as e:
            logger.warning(f"清理临时文件失败: {e}")


# ============== WebSocket 实时识别 ==============

@app.websocket("/api/ws/recognize")
async def websocket_recognize(websocket: WebSocket):
    """
    WebSocket 实时语音识别

    客户端连接后，发送音频数据进行实时识别
    """
    await websocket.accept()
    logger.info("WebSocket 连接已建立")

    if not asr_service:
        await websocket.send_json({"error": "ASR 服务未初始化"})
        await websocket.close()
        return

    # 默认配置
    config = {
        "language": "auto",
        "enable_timestamp": True,
        "enable_speaker": True,
        "chunk_duration": 0.6
    }

    audio_buffer = bytearray()
    import tempfile

    try:
        while True:
            # 接收消息
            message = await websocket.receive_text()
            data = json.loads(message)

            # 处理配置消息
            if data.get("type") == "config":
                config.update(data.get("params", {}))
                await websocket.send_json({
                    "type": "config_ack",
                    "config": config
                })
                continue

            # 处理音频数据
            if data.get("type") == "audio":
                import base64
                audio_data = base64.b64decode(data["data"])
                audio_buffer.extend(audio_data)

                # 当缓冲区足够时进行识别
                chunk_samples = int(16000 * 2 * config["chunk_duration"])  # 16bit mono
                while len(audio_buffer) >= chunk_samples:
                    chunk = bytes(audio_buffer[:chunk_samples])
                    del audio_buffer[:chunk_samples]

                    # 转换为 numpy array
                    audio_np = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0

                    # 执行识别
                    try:
                        result = asr_service._asr_recognize(audio_np, config["language"])
                        await websocket.send_json({
                            "type": "result",
                            "text": result.text,
                            "is_final": False
                        })
                    except Exception as e:
                        logger.error(f"实时识别错误: {e}")

            # 处理结束信号
            elif data.get("type") == "end":
                # 处理剩余音频
                if len(audio_buffer) > 0:
                    audio_np = np.frombuffer(bytes(audio_buffer), dtype=np.int16).astype(np.float32) / 32768.0
                    try:
                        result = asr_service._asr_recognize(audio_np, config["language"])
                        await websocket.send_json({
                            "type": "result",
                            "text": result.text,
                            "is_final": True
                        })
                    except Exception as e:
                        logger.error(f"最终识别错误: {e}")

                await websocket.send_json({"type": "complete"})
                break

    except WebSocketDisconnect:
        logger.info("WebSocket 连接已断开")
    except Exception as e:
        logger.error(f"WebSocket 错误: {e}")
        await websocket.send_json({"type": "error", "message": str(e)})
    finally:
        logger.info("WebSocket 连接关闭")


# ============== 前端页面 ==============

@app.get("/meeting", response_class=HTMLResponse)
async def meeting_page():
    """实时会议记录页面"""
    meeting_html_path = Path(__file__).parent / "frontend" / "meeting.html"
    if meeting_html_path.exists():
        with open(meeting_html_path, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        return HTMLResponse(content="<html><body>meeting.html not found</body></html>")


@app.get("/demo", response_class=HTMLResponse)
async def demo_page():
    """演示页面"""
    demo_html_path = Path(__file__).parent / "frontend" / "demo.html"
    if demo_html_path.exists():
        with open(demo_html_path, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        return HTMLResponse(content="<html><body>demo.html not found</body></html>")


# ============== 主程序入口 ==============

def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    config_path: str = "config.yaml"
):
    """启动 API 服务"""
    logger.info(f"启动 FunASR API 服务: http://{host}:{port}")
    logger.info(f"API 文档: http://{host}:{port}/docs")
    logger.info(f"演示页面: http://{host}:{port}/demo")

    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        reload=False,
        workers=1
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="FunASR API 服务")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    args = parser.parse_args()

    run_server(args.host, args.port, args.config)