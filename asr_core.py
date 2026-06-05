"""
FunASR 核心服务模块
支持：实时/离线语音识别、说话人分离、时间戳
"""
import os
import re
import json
import logging
import tempfile
import socket
import time
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import yaml

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 模型本地缓存目录
MODEL_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "modelscope", "hub")


def _check_network(host: str = "www.modelscope.cn", port: int = 443, timeout: int = 5) -> bool:
    """检查网络连接是否可用"""
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.close()
        return True
    except (socket.timeout, OSError):
        return False


def _get_local_model_path(model_id: str) -> Optional[str]:
    """检查本地缓存中是否已有模型"""
    if not model_id:
        return None

    def is_model_directory(path: str) -> bool:
        if not os.path.isdir(path):
            return False
        for file_name in os.listdir(path):
            if file_name.endswith(('.bin', '.pt', '.pth', '.safetensors', '.json', '.yaml', 'config')):
                return True
        return False

    # 如果 model_id 已经是本地路径，则优先使用它
    if os.path.exists(model_id):
        if is_model_directory(model_id) or os.path.isfile(model_id):
            return model_id

    possible_paths = []
    parts = model_id.split("/")
    if len(parts) == 2:
        namespace, name = parts
        possible_paths.extend([
            os.path.join(MODEL_CACHE_DIR, namespace, name),
            os.path.join(MODEL_CACHE_DIR, f"{namespace}_{name}"),
            os.path.join(MODEL_CACHE_DIR, namespace),
            os.path.join(MODEL_CACHE_DIR, name),
        ])
    possible_paths.append(os.path.join(MODEL_CACHE_DIR, model_id.replace('/', '_')))

    for path in possible_paths:
        if path and os.path.isdir(path) and is_model_directory(path):
            return path

    # 进一步在缓存目录中搜索匹配模型目录
    if os.path.isdir(MODEL_CACHE_DIR):
        for root, dirs, files in os.walk(MODEL_CACHE_DIR):
            if is_model_directory(root):
                base = os.path.basename(root).lower()
                if parts and base in {parts[-1].lower(), model_id.replace('/', '_').lower()}:
                    return root
    return None


def _is_nonempty(obj: Any) -> bool:
    """安全判断对象是否非空，避免对 torch.Tensor 直接做布尔判断导致异常。"""
    if obj is None:
        return False
    try:
        # PyTorch tensor
        import torch
        if isinstance(obj, torch.Tensor):
            try:
                return int(obj.numel()) > 0
            except Exception:
                return False
    except Exception:
        # torch 不可用或导入失败，继续其他检查
        pass

    # 常见容器类型
    if isinstance(obj, (list, tuple, dict, set)):
        return len(obj) > 0
    if isinstance(obj, str):
        return len(obj.strip()) > 0

    # numpy array
    try:
        import numpy as _np
        if isinstance(obj, _np.ndarray):
            return obj.size > 0
    except Exception:
        pass

    # 最后尝试用 len()
    try:
        return len(obj) > 0
    except Exception:
        # 无法判断，则返回 False 以避免布尔评估抛错
        return False


def _safe_get_first_not_none(mapping: Any, *keys: str) -> Any:
    """从映射中按顺序获取第一个非 None 的值，避免 Tensor 的布尔值判断。"""
    if mapping is None:
        return None
    for key in keys:
        if isinstance(mapping, dict) and key in mapping:
            value = mapping[key]
            if value is not None:
                return value
    return None


def _as_list_if_tensor(obj: Any) -> Any:
    """如果是 tensor，则尝试转换为 Python 列表/标量，失败则原样返回。"""
    try:
        import torch
        if isinstance(obj, torch.Tensor):
            try:
                v = obj.detach().cpu().numpy()
                import numpy as _np
                if isinstance(v, _np.ndarray):
                    if v.size == 1:
                        return float(v.ravel()[0])
                    return v.tolist()
                return v
            except Exception:
                return obj
    except Exception:
        pass
    return obj

@dataclass
class TranscriptionResult:
    """转写结果数据结构"""
    text: str = ""                    # 识别文本
    raw_text: str = ""                # 原始模型输出文本（包含标签）
    confidence: float = 0.0           # 置信度
    start_time: float = 0.0           # 开始时间 (秒)
    end_time: float = 0.0             # 结束时间 (秒)
    speaker_id: Optional[str] = None  # 说话人ID
    language: str = "zh"              # 语言
    tokens: List[Dict] = field(default_factory=list)  # 字级别时间戳
    # SenseVoice 特有字段
    detected_language: Optional[str] = None  # 自动检测的语言 (LID)
    emotion: Optional[str] = None            # 情感识别结果 (SER)
    acoustic_events: List[str] = field(default_factory=list)  # 声学事件 (AED)
    diarization_debug: Optional[str] = None  # 说话人分离诊断信息（可选）


@dataclass
class AudioSegment:
    """音频片段"""
    audio_data: np.ndarray
    sample_rate: int = 16000
    start_time: float = 0.0
    end_time: float = 0.0


class FunASRService:
    """
    FunASR 核心服务类
    支持多语言 ASR、VAD、标点恢复、说话人分离
    """

    def __init__(self, config_path: str = "config.yaml"):
        """初始化 ASR 服务"""
        self.config = self._load_config(config_path)
        self.models = {}
        self.pipeline = None
        self._init_models()
        logger.info("FunASR 服务初始化完成")

    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"配置文件 {config_path} 不存在，使用默认配置")
            return self._default_config()

    def _default_config(self) -> Dict:
        """默认配置 - 使用 ModelScope 完整路径"""
        return {
            "models": {
                "sensevoice": {
                    "model_id": "iic/SenseVoiceSmall",
                    "model_revision": "master"
                },
                "sv": {
                    "model_id": "iic/speech_campplus_sv_zh-cn_16k-common",
                    "model_revision": "v2.0.4"
                    , "clustering_threshold": 0.75
                    , "min_segment_len": 0.2
                }
            },
            "audio": {"sample_rate": 16000, "chunk_size": 9600},
            "realtime": {
                "enable_vad": True,
                "enable_punc": True,
                "enable_timestamp": True,
                "enable_speaker": True
            }
        }

    def _init_models(self):
        """初始化模型 (懒加载)"""
        # 使用懒加载，在需要时加载具体模型
        self._model_cache = {}
        logger.info("模型配置已加载，将采用懒加载策略")

    def _load_model(
        self,
        model_type: str,
        extra_kwargs: Optional[Dict[str, Any]] = None,
        max_retries: int = 2,
        timeout: int = 30
    ):
        """
        加载指定模型，带错误处理、重试和本地路径回退机制

        Args:
            model_type: 模型类型标识
            extra_kwargs: 传递给 AutoModel 的额外参数
            max_retries: 网络请求最大重试次数
            timeout: 单次网络请求超时时间(秒)
        """
        cache_key = (model_type, tuple(sorted((extra_kwargs or {}).items())))
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]

        model_config = self.config.get("models", {}).get(model_type)
        if not model_config:
            raise ValueError(f"未知的模型类型: {model_type}")

        model_id = model_config.get("model_id", "")
        revision = model_config.get("model_revision", "master")

        logger.info(f"正在加载模型: {model_type} ({model_id})")

        # 1. 检查本地缓存
        local_path = _get_local_model_path(model_id)
        if local_path:
            logger.info(f"发现本地缓存模型: {local_path}")
            try:
                model = self._create_model(local_path, extra_kwargs=extra_kwargs)
                self._model_cache[cache_key] = model
                logger.info(f"模型 {model_type} 从本地加载成功")
                return model
            except Exception as e:
                logger.warning(f"本地模型加载失败，尝试从网络下载: {e}")

        # 2. 检查网络连接
        if not _check_network(timeout=timeout):
            logger.error(
                f"网络连接不可用，无法下载模型 {model_type}。\n"
                f"请检查网络连接，或手动下载模型到: {MODEL_CACHE_DIR}\n"
                f"模型ID: {model_id}"
            )
            raise ConnectionError(
                f"网络不可用且本地无缓存模型 {model_type}。"
                f"请连接网络或手动下载模型到 {MODEL_CACHE_DIR}"
            )

        # 3. 网络下载（带重试）
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                logger.info(f"尝试从网络下载模型 (第 {attempt + 1}/{max_retries + 1} 次): {model_id}")
                model = self._create_model(model_id, revision=revision, extra_kwargs=extra_kwargs)
                self._model_cache[cache_key] = model
                logger.info(f"模型 {model_type} 下载并加载成功")
                return model
            except Exception as e:
                last_error = e
                error_msg = str(e)
                if "timeout" in error_msg.lower() or "connection" in error_msg.lower():
                    logger.warning(f"模型下载超时 (尝试 {attempt + 1}/{max_retries + 1}): {e}")
                    if attempt < max_retries:
                        wait_time = min(2 ** attempt, 10)  # 指数退避，最多等待10秒
                        logger.info(f"等待 {wait_time} 秒后重试...")
                        time.sleep(wait_time)
                    else:
                        logger.error(f"模型下载失败，已重试 {max_retries} 次")
                else:
                    logger.error(f"模型加载失败: {e}")
                    break

        # 4. 所有尝试失败
        raise RuntimeError(
            f"无法加载模型 {model_type}。"
            f"网络错误: {last_error}\n"
            f"请检查网络连接或手动下载模型到: {MODEL_CACHE_DIR}"
        )

    def _load_audio_file(self, file_path: str) -> Tuple[np.ndarray, int]:
        """加载音频文件并返回归一化 numpy 数据"""
        import soundfile as sf
        audio_data, sample_rate = sf.read(file_path, always_2d=False)
        if isinstance(audio_data, np.ndarray) and audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        if audio_data.dtype.kind in {"i", "u"}:
            max_value = float(np.iinfo(audio_data.dtype).max)
            audio_data = audio_data.astype(np.float32) / max_value
        else:
            audio_data = audio_data.astype(np.float32)
        return audio_data, sample_rate

    def _segment_audio(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        max_duration_sec: float = 30.0,
        overlap_sec: float = 1.0
    ) -> List[AudioSegment]:
        """将长音频分成固定时长片段，避免单次识别消耗过久"""
        if sample_rate <= 0:
            sample_rate = self.config["audio"]["sample_rate"]

        if isinstance(audio_data, AudioSegment):
            audio_segment = audio_data
            audio_data = audio_data.audio_data
            base_start = audio_segment.start_time
        else:
            base_start = 0.0

        max_samples = int(sample_rate * max_duration_sec)
        overlap_samples = int(sample_rate * overlap_sec)
        if max_samples <= 0:
            raise ValueError("max_duration_sec 必须大于 0")

        if len(audio_data) <= max_samples:
            return [
                AudioSegment(
                    audio_data=audio_data,
                    sample_rate=sample_rate,
                    start_time=base_start,
                    end_time=base_start + len(audio_data) / sample_rate
                )
            ]

        segments = []
        step = max_samples - overlap_samples
        if step <= 0:
            step = max_samples

        for start in range(0, len(audio_data), step):
            end = min(start + max_samples, len(audio_data))
            segments.append(AudioSegment(
                audio_data=audio_data[start:end],
                sample_rate=sample_rate,
                start_time=base_start + start / sample_rate,
                end_time=base_start + end / sample_rate
            ))
            if end == len(audio_data):
                break

        return segments

    def _create_model(self, model_path: str, revision: str = None, extra_kwargs: Optional[Dict[str, Any]] = None):
        """创建 AutoModel 实例"""
        from funasr import AutoModel
        # 禁用 AutoModel 的自动更新检查以避免每次启动重复下载模型
        # 如果需要允许更新，可以通过参数传入 disable_update=False
        kwargs = {"device": "cpu", "disable_update": True}
        if revision:
            kwargs["revision"] = revision
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        return AutoModel(model=model_path, **kwargs)

    def _get_asr_model(self, language: str = "zh", enable_speaker: bool = False):
        """获取对应语言的 ASR 模型"""
        # 优先使用 SenseVoice (支持自动语言检测)
        sensevoice_config = self.config.get("models", {}).get("sensevoice")
        if sensevoice_config:
            extra_kwargs = None
            if enable_speaker:
                sv_config = self.config.get("models", {}).get("sv")
                if sv_config and sv_config.get("model_id"):
                    sv_local_path = _get_local_model_path(sv_config.get("model_id"))
                    if sv_local_path:
                        extra_kwargs = {"spk_model": sv_local_path}
                        if sv_config.get("model_revision"):
                            extra_kwargs["spk_model_revision"] = sv_config.get("model_revision")
                    else:
                        logger.warning(
                            "启用说话人分离，但 sv 模型未在本地缓存中找到；"
                            "将跳过 speaker 参数，避免远程加载失败。"
                        )
                else:
                    logger.warning("启用说话人分离，但未配置 sv 模型，使用默认 ASR 模型")
            return self._load_model("sensevoice", extra_kwargs=extra_kwargs)

        # 回退到传统模型
        lang_map = {
            "zh": "zh_asr",
            "en": "en_asr",
            "ja": "ja_asr",
            "multilingual": "multilingual"
        }
        model_type = lang_map.get(language, "zh_asr")
        return self._load_model(model_type)

    def recognize(
        self,
        audio_input: Union[str, bytes, np.ndarray],
        language: str = "zh",
        enable_timestamp: bool = True,
        enable_speaker: bool = False,
        enable_emotion: bool = False,
        enable_acoustic_events: bool = False
    ) -> List[TranscriptionResult]:
        """
        语音识别主函数

        Args:
            audio_input: 音频文件路径或音频数据
            language: 语言 ('zh', 'en', 'ja', 'multilingual')
            enable_timestamp: 是否启用时间戳
            enable_speaker: 是否启用说话人分离

        Returns:
            List[TranscriptionResult]: 识别结果列表
        """
        try:
            if isinstance(audio_input, str):
                audio_data, sr = self._load_audio_file(audio_input)
                if sr != self.config["audio"]["sample_rate"]:
                    audio_data = AudioPreprocessor.resample(
                        audio_data,
                        sr,
                        self.config["audio"]["sample_rate"]
                    )
                    sr = self.config["audio"]["sample_rate"]
                audio_segments = self._segment_audio(
                    audio_data,
                    sr,
                    max_duration_sec=30.0,
                    overlap_sec=1.0
                )
            elif isinstance(audio_input, np.ndarray):
                audio_segments = self._segment_audio(
                    audio_input,
                    self.config["audio"]["sample_rate"],
                    max_duration_sec=30.0,
                    overlap_sec=1.0
                )
            else:
                audio_segments = [audio_input]

            results = []
            for segment in audio_segments:
                # 2. VAD 检测 (可选)
                if self.config["realtime"].get("enable_vad", True):
                    speech_segments = self._vad_detect(segment)
                else:
                    speech_segments = [segment]

                for speech in speech_segments:
                    source_audio = speech.audio_data if isinstance(speech, AudioSegment) else speech
                    # 3. 语音识别
                    asr_results = self._asr_recognize(
                        source_audio,
                        language,
                        enable_speaker=enable_speaker,
                        enable_emotion=enable_emotion,
                        enable_acoustic_events=enable_acoustic_events
                    )
                    if not isinstance(asr_results, list):
                        asr_results = [asr_results]

                    for asr_result in asr_results:
                        if isinstance(speech, AudioSegment):
                            asr_result.start_time = speech.start_time
                            asr_result.end_time = speech.end_time
                        elif isinstance(segment, AudioSegment):
                            asr_result.start_time = segment.start_time
                            asr_result.end_time = segment.end_time

                        if enable_speaker and not asr_result.speaker_id:
                            diarization_results = self._speaker_diarization(source_audio, asr_result)
                            if isinstance(diarization_results, list):
                                results.extend(diarization_results)
                                continue
                            asr_result = diarization_results

                        results.append(asr_result)

            return results

        except Exception as e:
            logger.error(f"语音识别失败: {e}")
            raise

    def _is_sensevoice(self, model) -> bool:
        """判断是否为 SenseVoice 模型"""
        # 检查配置中是否配置了 SenseVoice
        sensevoice_config = self.config.get("models", {}).get("sensevoice")
        return sensevoice_config is not None

    def _asr_recognize(
        self,
        audio_data: Any,
        language: str,
        enable_speaker: bool = False,
        enable_emotion: bool = False,
        enable_acoustic_events: bool = False
    ) -> List[TranscriptionResult]:
        """执行 ASR 识别"""
        model = self._get_asr_model(language, enable_speaker=enable_speaker)

        # 处理输入数据
        input_path = None
        temp_file_created = False
        if isinstance(audio_data, AudioSegment):
            audio_data = audio_data.audio_data

        if isinstance(audio_data, str):
            # 文件路径
            input_path = audio_data
        elif isinstance(audio_data, np.ndarray):
            # numpy 数组
            import soundfile as sf
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                sf.write(tmp.name, audio_data, self.config["audio"]["sample_rate"])
                input_path = tmp.name
                temp_file_created = True
        else:
            raise ValueError(f"不支持的音频输入类型: {type(audio_data)}")
        try:
            # SenseVoice 支持多语言和额外功能
            if self._is_sensevoice(model):
                # SenseVoice: generate 支持 language 参数
                # 如果 language 为 auto 或不指定，SenseVoice 会自动检测语言
                base_kwargs = {
                    "input": input_path,
                    "language": language if language != "auto" else "auto"
                }

                candidate_arg_sets = [base_kwargs]
                if enable_emotion:
                    candidate_arg_sets.extend([
                        {**base_kwargs, "enable_emotion": True},
                        {**base_kwargs, "enable_ser": True},
                        {**base_kwargs, "emotion": True}
                    ])
                if enable_acoustic_events:
                    candidate_arg_sets.extend([
                        {**base_kwargs, "enable_acoustic_events": True},
                        {**base_kwargs, "enable_aed": True},
                        {**base_kwargs, "acoustic_events": True}
                    ])
                if enable_emotion and enable_acoustic_events:
                    candidate_arg_sets.extend([
                        {**base_kwargs, "enable_emotion": True, "enable_acoustic_events": True},
                        {**base_kwargs, "enable_ser": True, "enable_aed": True},
                        {**base_kwargs, "emotion": True, "acoustic_events": True},
                    ])

                unique_candidates = []
                seen = set()
                for kwargs in candidate_arg_sets:
                    key = tuple(sorted(kwargs.items()))
                    if key not in seen:
                        seen.add(key)
                        unique_candidates.append(kwargs)

                result = None
                last_type_error = None
                for kwargs in unique_candidates:
                    try:
                        result = model.generate(**kwargs)
                        if kwargs != base_kwargs:
                            logger.info(f"SenseVoice generate 成功使用参数: {kwargs}")
                        break
                    except TypeError as e:
                        last_type_error = e
                        logger.debug(f"SenseVoice generate 参数不支持: {kwargs} -> {e}")
                    except Exception:
                        raise

                if result is None:
                    if enable_emotion or enable_acoustic_events:
                        logger.warning(
                            f"SenseVoice generate 无法启用情感或声学事件参数，使用基础识别返回文本。最后错误: {last_type_error}"
                        )
                    result = model.generate(**base_kwargs)
            else:
                # 传统模型
                result = model.generate(input=input_path)

        finally:
            # 清理临时文件
            if temp_file_created and input_path and os.path.exists(input_path):
                os.unlink(input_path)

        # 解析结果
        return self._parse_result(result, language)

    def _parse_result(self, result: Any, language: str) -> List[TranscriptionResult]:
        """解析 FunASR/SenseVoice 返回的结果"""
        if result is None:
            return [TranscriptionResult(text="", language=language)]

        if isinstance(result, list):
            outputs: List[TranscriptionResult] = []
            for item in result:
                if isinstance(item, dict):
                    outputs.extend(self._parse_result_item(item, language))
            return outputs if outputs else [TranscriptionResult(text="", language=language)]

        if isinstance(result, dict):
            return self._parse_result_item(result, language)

        return [TranscriptionResult(text=str(result), raw_text=str(result), language=language)]

    def _parse_result_item(self, res: Dict, language: str) -> List[TranscriptionResult]:
        """解析单个 FunASR 结果项"""
        raw_text = res.get("text", "")
        confidence = res.get("confidence", 0.95)

        # 解析文本中的控制标签
        tags = re.findall(r"<\|([^|]+)\|>", raw_text)
        detected_language = res.get("language")
        emotion = _safe_get_first_not_none(res, "emotion", "ser", "sentiment", "emotion_label")
        if tags:
            for tag in tags:
                if not detected_language and tag in {"zh", "en", "ja", "ko", "yue", "auto", "multilingual"}:
                    detected_language = tag
                if not emotion and tag.startswith("EMO_"):
                    emotion = tag

        speaker_results = self._extract_speaker_segments(raw_text)
        if speaker_results:
            outputs = []
            for speaker_id, text, start_time, end_time in speaker_results:
                transcription = TranscriptionResult(
                    text=text,
                    raw_text=text,
                    confidence=confidence,
                    start_time=start_time,
                    end_time=end_time,
                    speaker_id=speaker_id,
                    language=language
                )
                if detected_language:
                    transcription.detected_language = detected_language
                if emotion:
                    transcription.emotion = emotion
                outputs.append(transcription)
            return outputs

        # 清理模型输出中的控制标记
        clean_text = re.sub(r"<\|[^|]+\|>", "", raw_text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()

        transcription = TranscriptionResult(
            text=clean_text,
            raw_text=raw_text,
            confidence=confidence,
            language=language
        )

        if detected_language:
            transcription.detected_language = detected_language
        if emotion:
            transcription.emotion = emotion

        if "acoustic_events" in res:
            transcription.acoustic_events = res["acoustic_events"]
        elif "events" in res:
            transcription.acoustic_events = res["events"]
        elif "aed" in res:
            transcription.acoustic_events = res["aed"]
        elif "acoustic_event" in res:
            transcription.acoustic_events = res["acoustic_event"]

        if "timestamp" in res:
            transcription.tokens = res["timestamp"]
        if "tokens" in res:
            transcription.tokens = res["tokens"]

        if _is_nonempty(transcription.tokens):
            # 如果 tokens 是 tensor，先尝试转换为 list
            tokens_obj = _as_list_if_tensor(transcription.tokens)
            timestamps = [t for t in tokens_obj if isinstance(t, dict)]
            begins = [t.get("begin_time", t.get("start_time", None)) for t in timestamps]
            ends = [t.get("end_time", t.get("stop_time", None)) for t in timestamps]
            begins = [t for t in begins if isinstance(t, (int, float))]
            ends = [t for t in ends if isinstance(t, (int, float))]
            if begins:
                transcription.start_time = min(begins)
            if ends:
                transcription.end_time = max(ends)

        return [transcription]

    def _extract_speaker_segments(self, raw_text: str) -> List[Tuple[str, str, float, float]]:
        """从带有 Speaker 标签的文本中提取说话人段。"""
        outputs: List[Tuple[str, str, float, float]] = []
        if not raw_text:
            return outputs

        def parse_time(time_str: str) -> float:
            parts = time_str.split(":")
            if len(parts) != 2:
                return 0.0
            minutes = int(parts[0])
            seconds = float(parts[1])
            return minutes * 60 + seconds

        line_pattern = re.compile(
            r"^\[\s*(?P<start>\d{2}:\d{2}(?:\.\d+)?)\s*(?:→|-)\s*(?P<end>\d{2}:\d{2}(?:\.\d+)?)\s*\]\s*Speaker\s*(?P<speaker>\d+)\s*:\s*(?P<text>.*)$",
            re.IGNORECASE
        )
        speaker_pattern = re.compile(
            r"^\s*Speaker\s*(?P<speaker>\d+)\s*:\s*(?P<text>.*)$",
            re.IGNORECASE
        )

        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            match = line_pattern.match(line)
            if match:
                start_time = parse_time(match.group("start"))
                end_time = parse_time(match.group("end"))
                speaker_id = f"speaker_{int(match.group('speaker')) + 1}"
                text = match.group("text").strip()
                outputs.append((speaker_id, text, start_time, end_time))
                continue
            match = speaker_pattern.match(line)
            if match:
                speaker_id = f"speaker_{int(match.group('speaker')) + 1}"
                text = match.group("text").strip()
                outputs.append((speaker_id, text, 0.0, 0.0))

        return outputs

    def _parse_speaker_diarization_output(self, result: Any) -> List[Tuple[str, str, float, float]]:
        """解析 sv 模型输出，提取说话人分段信息。"""
        outputs: List[Tuple[str, str, float, float]] = []
        if result is None:
            return outputs

        def find_first_key(item: Any, keys: List[str]) -> Any:
            if isinstance(item, dict):
                for key, value in item.items():
                    if key in keys:
                        return value
                for value in item.values():
                    nested = find_first_key(value, keys)
                    if nested is not None:
                        return nested
            elif isinstance(item, list):
                for element in item:
                    nested = find_first_key(element, keys)
                    if nested is not None:
                        return nested
            return None

        def normalize_segment(segment: Dict[str, Any]) -> Optional[Tuple[str, str, float, float]]:
            if not isinstance(segment, dict):
                return None

            speaker = find_first_key(segment, ["speaker", "spk", "speaker_id", "spk_id", "label"])
            if speaker is None:
                return None

            speaker_id = f"speaker_{int(speaker) + 1}" if str(speaker).isdigit() else str(speaker)
            start_time = find_first_key(segment, ["begin_time", "start_time", "start", "begin"])
            end_time = find_first_key(segment, ["end_time", "stop_time", "end"])
            text = find_first_key(segment, ["text", "raw_text", "content", "output", "sentence"])
            if text is None:
                text = ""
            try:
                start_time = float(start_time) if start_time is not None else 0.0
            except (TypeError, ValueError):
                start_time = 0.0
            try:
                end_time = float(end_time) if end_time is not None else 0.0
            except (TypeError, ValueError):
                end_time = 0.0
            return speaker_id, str(text), start_time, end_time

        def parse_list(value: Any) -> List[Tuple[str, str, float, float]]:
            results: List[Tuple[str, str, float, float]] = []
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        parsed = normalize_segment(item)
                        if parsed:
                            results.append(parsed)
                            continue
                        results.extend(parse_list(list(item.values())))
                    elif isinstance(item, str):
                        results.extend(self._extract_speaker_segments(item))
                    elif isinstance(item, list):
                        results.extend(parse_list(item))
            return results

        def parse_nested(item: Any) -> List[Tuple[str, str, float, float]]:
            if isinstance(item, dict):
                for key, value in item.items():
                    if isinstance(value, list):
                        parsed = parse_list(value)
                        if parsed:
                            return parsed
                    elif isinstance(value, dict):
                        parsed = parse_nested(value)
                        if parsed:
                            return parsed
                    elif isinstance(value, str):
                        parsed = self._extract_speaker_segments(value)
                        if parsed:
                            return parsed
                return []
            if isinstance(item, list):
                return parse_list(item)
            if isinstance(item, str):
                return self._extract_speaker_segments(item)
            return []

        if isinstance(result, dict):
            # 常见输出字段
            for key in ["speaker_segments", "spk_segments", "segments", "speaker_turns", "results", "chunks"]:
                if key in result and isinstance(result[key], list):
                    outputs.extend(parse_list(result[key]))
                    if outputs:
                        return outputs

            if isinstance(result.get("output"), list):
                outputs.extend(parse_list(result["output"]))
                if outputs:
                    return outputs

            if isinstance(result.get("output"), str):
                outputs = self._extract_speaker_segments(result["output"])
                if outputs:
                    return outputs

            for key in ["text", "raw_text"]:
                if key in result and isinstance(result[key], str):
                    outputs = self._extract_speaker_segments(result[key])
                    if outputs:
                        return outputs

            for key, value in result.items():
                if isinstance(value, str):
                    outputs = self._extract_speaker_segments(value)
                    if outputs:
                        return outputs

            outputs.extend(parse_nested(result))
            if outputs:
                return outputs

        if isinstance(result, list):
            outputs.extend(parse_list(result))
            if outputs:
                return outputs

        if isinstance(result, str):
            outputs.extend(self._extract_speaker_segments(result))
            return outputs

        return outputs

    def _vad_detect(self, audio_data: Any) -> List[Any]:
        """VAD 语音活动检测"""
        try:
            vad_model = self._load_model("vad")
            # 返回检测到的语音段
            if isinstance(audio_data, AudioSegment):
                return [audio_data]
            if isinstance(audio_data, str):
                result = vad_model.generate(input=audio_data)
                # 解析 VAD 结果
                return [audio_data]  # 简化处理
            return [audio_data]
        except Exception as e:
            logger.debug(f"VAD 检测失败，使用原始音频: {e}")
            return [audio_data]

    def _diarize_from_embeddings(self, emb_mat: np.ndarray, asr_result: TranscriptionResult, sv_config: Dict[str, Any], input_path: Optional[str] = None) -> List[TranscriptionResult]:
        """从帧级说话人 embedding 生成说话人分段并返回 TranscriptionResult 列表"""
        try:
            # 聚类参数
            threshold = float(sv_config.get("clustering_threshold", 0.75))
            min_len = float(sv_config.get("min_segment_len", 0.2))

            centroids: List[np.ndarray] = []
            clusters: List[List[np.ndarray]] = []
            assignments: List[int] = []
            for v in emb_mat:
                if not centroids:
                    centroids.append(v.copy())
                    clusters.append([v.copy()])
                    assignments.append(0)
                    continue
                sims = []
                for c in centroids:
                    denom = (np.linalg.norm(v) * np.linalg.norm(c)) + 1e-8
                    sims.append(float(np.dot(v, c) / denom))
                best = int(np.argmax(sims))
                if sims[best] >= threshold:
                    clusters[best].append(v.copy())
                    centroids[best] = np.mean(np.stack(clusters[best], axis=0), axis=0)
                    assignments.append(best)
                else:
                    centroids.append(v.copy())
                    clusters.append([v.copy()])
                    assignments.append(len(centroids) - 1)

            n_frames = len(assignments)
            # 计算音频时长
            duration = None
            base_start = asr_result.start_time or 0.0
            if asr_result.end_time and asr_result.end_time > asr_result.start_time:
                duration = asr_result.end_time - asr_result.start_time
            else:
                if input_path:
                    try:
                        import soundfile as sf
                        info = sf.info(input_path)
                        duration = float(info.duration)
                        base_start = 0.0
                    except Exception:
                        duration = None

            if duration is None or duration <= 0:
                logger.warning("无法确定音频时长，无法将 embedding 映射到时间段，跳过 embedding-based diarization")
                return []

            frame_dur = duration / float(n_frames)
            raw_segments = []
            i = 0
            while i < n_frames:
                cur = assignments[i]
                j = i + 1
                while j < n_frames and assignments[j] == cur:
                    j += 1
                start_time = base_start + i * frame_dur
                end_time = base_start + j * frame_dur
                raw_segments.append((cur, i, j, float(start_time), float(end_time)))
                i = j

            # tokens 对齐（兼容 tensor）
            tokens = []
            if _is_nonempty(asr_result.tokens):
                token_obj = _as_list_if_tensor(asr_result.tokens)
                if isinstance(token_obj, list):
                    for t in token_obj:
                        if not isinstance(t, dict):
                            continue
                        b = _safe_get_first_not_none(t, "begin_time", "start_time", "begin")
                        e = _safe_get_first_not_none(t, "end_time", "end", "stop_time")
                        try:
                            b = float(b)
                            e = float(e)
                        except Exception:
                            continue
                        tokens.append((b, e))

            mapped_segments: List[Tuple[int, float, float]] = []
            for cluster_idx, sf_idx, ef_idx, st, et in raw_segments:
                new_st, new_et = st, et
                if tokens:
                    first_i = None
                    last_i = None
                    for ti, (tb, te) in enumerate(tokens):
                        if te > st and first_i is None:
                            first_i = ti
                        if tb < et:
                            last_i = ti
                    if first_i is not None and last_i is not None and first_i <= last_i:
                        new_st = tokens[first_i][0]
                        new_et = tokens[last_i][1]
                mapped_segments.append((cluster_idx, float(new_st), float(new_et)))

            # 合并短片段
            merged: List[Tuple[int, float, float]] = []
            for cid, s, e in mapped_segments:
                dur = e - s
                if dur < min_len and merged:
                    prev_cid, prev_s, prev_e = merged[-1]
                    merged[-1] = (prev_cid, prev_s, max(prev_e, e))
                else:
                    merged.append((cid, s, e))

            outputs: List[TranscriptionResult] = []
            # prepare safe tokens/acoustic_events copy
            token_obj = _as_list_if_tensor(asr_result.tokens)
            tokens_field = token_obj.copy() if isinstance(token_obj, list) else []
            ae_obj = _as_list_if_tensor(asr_result.acoustic_events)
            ae_field = ae_obj.copy() if isinstance(ae_obj, list) else []

            for cluster_idx, s, e in merged:
                speaker_id = f"speaker_{cluster_idx + 1}"
                outputs.append(TranscriptionResult(
                    text=asr_result.text,
                    raw_text=asr_result.raw_text,
                    confidence=asr_result.confidence,
                    start_time=s or asr_result.start_time,
                    end_time=e or asr_result.end_time,
                    speaker_id=speaker_id,
                    language=asr_result.language,
                    tokens=tokens_field,
                    detected_language=asr_result.detected_language,
                    emotion=asr_result.emotion,
                    acoustic_events=ae_field
                ))

            return outputs
        except Exception as e:
            logger.warning(f"embedding-based diarization 失败: {e}")
            return []

    def _speaker_diarization(self, audio_data: Any, asr_result: TranscriptionResult) -> Union[TranscriptionResult, List[TranscriptionResult]]:
        """说话人分离"""
        sv_config = self.config.get("models", {}).get("sv")
        if not sv_config or not sv_config.get("model_id"):
            logger.warning("说话人分离模型未配置，略过 speaker 识别")
            return asr_result

        sv_model_path = _get_local_model_path(sv_config.get("model_id"))
        if not sv_model_path:
            logger.warning(
                "说话人分离模型本地未找到，略过 speaker 归属。"
                "请先从 ModelScope 下载或缓存 sv 模型。"
            )
            return asr_result

        input_path = None
        temp_file_created = False
        if isinstance(audio_data, np.ndarray):
            import soundfile as sf
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                sf.write(tmp.name, audio_data, self.config["audio"]["sample_rate"])
                input_path = tmp.name
                temp_file_created = True
        elif isinstance(audio_data, AudioSegment):
            audio_data = audio_data.audio_data
            import soundfile as sf
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                sf.write(tmp.name, audio_data, self.config["audio"]["sample_rate"])
                input_path = tmp.name
                temp_file_created = True
        elif isinstance(audio_data, str):
            input_path = audio_data
        else:
            logger.warning(f"不支持的说话人分离音频类型: {type(audio_data)}")
            return asr_result

        try:
            sv_model = self._create_model(sv_model_path, revision=sv_config.get("model_revision"))
            sv_output = sv_model.generate(input=input_path)

            # 优先尝试解析显式的分段结果
            speaker_segments = self._parse_speaker_diarization_output(sv_output)
            # 如果解析不到分段，但返回是 embedding 列表（常见于 SV 只输出帧级向量）
            if not speaker_segments and isinstance(sv_output, list) and _is_nonempty(sv_output):
                first = sv_output[0]
                if isinstance(first, dict) and any(k in first for k in ("spk_embedding", "embedding", "spk_emb")):
                    # 提取 embedding 列表
                    embs = []
                    for item in sv_output:
                        if not isinstance(item, dict):
                            continue
                        emb = _safe_get_first_not_none(item, "spk_embedding", "embedding", "spk_emb")
                        if emb is None:
                            continue
                        emb_arr = np.asarray(emb, dtype=float)
                        if emb_arr.ndim == 1:
                            embs.append(emb_arr)
                        elif emb_arr.ndim == 2 and emb_arr.shape[0] == 1:
                            embs.append(emb_arr.ravel())
                    if _is_nonempty(embs):
                        emb_mat = np.vstack(embs)
                        # 简易基于余弦相似度的贪婪聚类
                        threshold = float(sv_config.get("clustering_threshold", 0.75))
                        centroids: List[np.ndarray] = []
                        clusters: List[List[np.ndarray]] = []
                        assignments: List[int] = []
                        for v in emb_mat:
                            if not centroids:
                                centroids.append(v.copy())
                                clusters.append([v.copy()])
                                assignments.append(0)
                                continue
                            sims = []
                            for c in centroids:
                                denom = (np.linalg.norm(v) * np.linalg.norm(c)) + 1e-8
                                sims.append(float(np.dot(v, c) / denom))
                            best = int(np.argmax(sims))
                            if sims[best] >= threshold:
                                clusters[best].append(v.copy())
                                centroids[best] = np.mean(np.stack(clusters[best], axis=0), axis=0)
                                assignments.append(best)
                            else:
                                centroids.append(v.copy())
                                clusters.append([v.copy()])
                                assignments.append(len(centroids) - 1)

                        # 将帧级 assignments 转为连续片段（保留帧索引以便后续对齐）
                        n_frames = len(assignments)
                        # 计算音频时长
                        duration = None
                        base_start = asr_result.start_time or 0.0
                        if asr_result.end_time and asr_result.end_time > asr_result.start_time:
                            duration = asr_result.end_time - asr_result.start_time
                        else:
                            try:
                                import soundfile as sf
                                info = sf.info(input_path)
                                duration = float(info.duration)
                                base_start = 0.0
                            except Exception:
                                duration = None

                        if duration is None or duration <= 0:
                            logger.warning("无法确定音频时长，无法将 embedding 映射到时间段，跳过 embedding-based diarization")
                            speaker_segments = []
                        else:
                            frame_dur = duration / float(n_frames)
                            raw_segments = []  # (cluster_idx, start_frame, end_frame, start_time, end_time)
                            i = 0
                            while i < n_frames:
                                cur = assignments[i]
                                j = i + 1
                                while j < n_frames and assignments[j] == cur:
                                    j += 1
                                start_time = base_start + i * frame_dur
                                end_time = base_start + j * frame_dur
                                raw_segments.append((cur, i, j, float(start_time), float(end_time)))
                                i = j

                            # 如果有 token 时间戳，可用 token 对齐来更精确地映射时间
                            tokens = []
                            if _is_nonempty(asr_result.tokens):
                                token_obj = _as_list_if_tensor(asr_result.tokens)
                                if isinstance(token_obj, list):
                                    for t in token_obj:
                                        if not isinstance(t, dict):
                                            continue
                                        b = _safe_get_first_not_none(t, "begin_time", "start_time", "begin")
                                        e = _safe_get_first_not_none(t, "end_time", "end", "stop_time")
                                        try:
                                            b = float(b)
                                            e = float(e)
                                        except Exception:
                                            continue
                                        tokens.append((b, e))

                            # 映射并合并过短片段
                            min_len = float(sv_config.get("min_segment_len", 0.2))
                            mapped_segments: List[Tuple[int, float, float]] = []
                            for cluster_idx, sf_idx, ef_idx, st, et in raw_segments:
                                new_st, new_et = st, et
                                if _is_nonempty(tokens):
                                    # 找到第一个与片段有交集的 token
                                    # 取第一个 token.end > st 的索引作为起点，最后一个 token.begin < et 作为终点
                                    first_i = None
                                    last_i = None
                                    for ti, (tb, te) in enumerate(tokens):
                                        if te > st and first_i is None:
                                            first_i = ti
                                        if tb < et:
                                            last_i = ti
                                    if first_i is not None and last_i is not None and first_i <= last_i:
                                        new_st = tokens[first_i][0]
                                        new_et = tokens[last_i][1]
                                mapped_segments.append((cluster_idx, float(new_st), float(new_et)))

                            # 合并过短片段到相邻段
                            if _is_nonempty(mapped_segments):
                                merged: List[Tuple[int, float, float]] = []
                                for seg in mapped_segments:
                                    cid, s, e = seg
                                    dur = e - s
                                    if dur < min_len and merged:
                                        # 合并到前一段
                                        prev_cid, prev_s, prev_e = merged[-1]
                                        merged[-1] = (prev_cid, prev_s, max(prev_e, e))
                                    else:
                                        merged.append((cid, s, e))

                                # 如果第一段过短且只有一段，保留它
                                speaker_segments = []
                                for cluster_idx, start_t, end_t in merged:
                                    speaker_id = f"speaker_{cluster_idx + 1}"
                                    speaker_segments.append((speaker_id, asr_result.text or "", float(start_t), float(end_t)))
                            else:
                                speaker_segments = []

            if not speaker_segments:
                details = None
                if isinstance(sv_output, dict):
                    details = {k: type(v).__name__ for k, v in sv_output.items()}
                elif isinstance(sv_output, list):
                    details = []
                    for item in sv_output[:5]:
                        if isinstance(item, dict):
                            details.append({"dict_keys": list(item.keys())})
                        else:
                            details.append(type(item).__name__)
                else:
                    details = type(sv_output).__name__
                logger.warning(
                    "sv 模型未返回可解析的说话人分段信息，保留原始结果，sv_output type=%s, sample=%s",
                    type(sv_output).__name__,
                    details
                )
                asr_result.speaker_id = "speaker_1"
                return asr_result

            token_obj = _as_list_if_tensor(asr_result.tokens)
            tokens_field = token_obj.copy() if isinstance(token_obj, list) else []
            ae_obj = _as_list_if_tensor(asr_result.acoustic_events)
            ae_field = ae_obj.copy() if isinstance(ae_obj, list) else []

            outputs: List[TranscriptionResult] = []
            for idx, (speaker_id, text, start_time, end_time) in enumerate(speaker_segments):
                if text:
                    segment_text = text
                    segment_raw = text
                else:
                    segment_text = asr_result.text
                    segment_raw = asr_result.raw_text

                outputs.append(TranscriptionResult(
                    text=segment_text,
                    raw_text=segment_raw,
                    confidence=asr_result.confidence,
                    start_time=start_time or asr_result.start_time,
                    end_time=end_time or asr_result.end_time,
                    speaker_id=speaker_id,
                    language=asr_result.language,
                    tokens=tokens_field,
                    detected_language=asr_result.detected_language,
                    emotion=asr_result.emotion,
                    acoustic_events=ae_field
                ))

            if len(outputs) == 1:
                return outputs[0]
            return outputs
        except Exception as e:
            # 记录详细诊断信息，包含 sv_output 的类型/keys/shape（如可用）以及完整异常堆栈
            import traceback
            tb = traceback.format_exc()
            diag = {
                "error": str(e),
                "traceback": tb
            }
            try:
                # 尝试收集 sv_output 概览
                if 'sv_output' in locals():
                    so = sv_output
                    if isinstance(so, dict):
                        diag["sv_output_type"] = "dict"
                        diag["sv_output_keys"] = list(so.keys())
                    elif isinstance(so, list):
                        diag["sv_output_type"] = "list"
                        diag["sv_output_len"] = len(so)
                        sample = so[0] if len(so) else None
                        if isinstance(sample, dict):
                            diag["sv_output_sample_keys"] = list(sample.keys())
                            # if embeddings are tensors/ndarray, note their shapes
                            for k, v in sample.items():
                                try:
                                    import torch
                                    if isinstance(v, torch.Tensor):
                                        diag[f"sample_{k}_shape"] = tuple(v.size())
                                        continue
                                except Exception:
                                    pass
                                try:
                                    import numpy as _np
                                    if isinstance(v, _np.ndarray):
                                        diag[f"sample_{k}_shape"] = v.shape
                                except Exception:
                                    pass
                    else:
                        diag["sv_output_type"] = type(so).__name__
            except Exception:
                pass

            logger.warning(f"说话人分离失败: {e}; diag={diag}")
            # 将诊断信息附加到结果，便于上层返回给前端或记录
            try:
                asr_result.diarization_debug = json.dumps(diag)
            except Exception:
                asr_result.diarization_debug = str(diag)
            return asr_result
        finally:
            if temp_file_created and input_path and os.path.exists(input_path):
                os.unlink(input_path)

    def recognize_stream(
        self,
        audio_stream,
        language: str = "zh",
        chunk_duration: float = 0.6
    ):
        """
        实时流式识别 (生成器)

        Args:
            audio_stream: 音频数据流
            language: 语言
            chunk_duration: 每块音频时长 (秒)

        Yields:
            TranscriptionResult: 实时识别结果
        """
        chunk_samples = int(self.config["audio"]["sample_rate"] * chunk_duration)
        buffer = np.array([], dtype=np.float32)

        for chunk in audio_stream:
            buffer = np.concatenate([buffer, chunk])

            # 当缓冲区足够大时进行处理
            while len(buffer) >= chunk_samples:
                process_chunk = buffer[:chunk_samples]
                buffer = buffer[chunk_samples:]

                # 执行识别
                result = self._asr_recognize(process_chunk, language)
                yield result

        # 处理剩余音频
        if len(buffer) > 0:
            result = self._asr_recognize(buffer, language)
            yield result

    def recognize_file(
        self,
        file_path: str,
        language: str = "zh",
        **kwargs
    ) -> List[TranscriptionResult]:
        """
        识别音频文件

        Args:
            file_path: 音频文件路径
            language: 语言
            **kwargs: 其他参数

        Returns:
            List[TranscriptionResult]: 识别结果
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"音频文件不存在: {file_path}")

        logger.info(f"开始识别文件: {file_path}, 语言: {language}")
        return self.recognize(file_path, language=language, **kwargs)

    def detect_language(self, audio_data: Union[str, bytes, np.ndarray]) -> str:
        """
        自动检测音频语言
        """
        # 简化实现，实际可集成语言检测模型
        return "zh"

    def get_model_info(self) -> Dict:
        """获取当前加载的模型信息"""
        return {
            "loaded_models": list(self._model_cache.keys()),
            "config": self.config.get("models", {})
        }

    def unload_models(self):
        """卸载所有模型，释放内存"""
        self._model_cache.clear()
        import gc
        gc.collect()
        logger.info("所有模型已卸载")


class AudioPreprocessor:
    """音频预处理工具"""

    @staticmethod
    def resample(audio_data: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
        """重采样音频"""
        if orig_sr == target_sr:
            return audio_data
        import librosa
        return librosa.resample(audio_data, orig_sr=orig_sr, target_sr=target_sr)

    @staticmethod
    def normalize(audio_data: np.ndarray) -> np.ndarray:
        """音频归一化"""
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            return audio_data / max_val
        return audio_data

    @staticmethod
    def remove_silence(
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        threshold: float = 0.01
    ) -> np.ndarray:
        """移除静音段"""
        # 简单的基于能量的静音检测
        frame_length = int(sample_rate * 0.025)  # 25ms
        hop_length = int(sample_rate * 0.01)     # 10ms

        energy = []
        for i in range(0, len(audio_data) - frame_length, hop_length):
            frame = audio_data[i:i + frame_length]
            energy.append(np.sum(frame ** 2))

        energy = np.array(energy)
        energy_threshold = np.mean(energy) * threshold

        # 找到非静音段
        non_silent = energy > energy_threshold
        if not np.any(non_silent):
            return audio_data

        # 提取非静音音频
        start_idx = np.argmax(non_silent) * hop_length
        end_idx = (len(non_silent) - np.argmax(non_silent[::-1]) - 1) * hop_length + frame_length
        return audio_data[start_idx:min(end_idx, len(audio_data))]

    @staticmethod
    def save_temp_wav(audio_data: np.ndarray, sample_rate: int = 16000) -> str:
        """保存为临时 WAV 文件"""
        import soundfile as sf
        tmp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        sf.write(tmp_file.name, audio_data, sample_rate)
        tmp_file.close()
        return tmp_file.name


# 便捷函数
def create_service(config_path: str = "config.yaml") -> FunASRService:
    """创建 ASR 服务实例"""
    return FunASRService(config_path)


if __name__ == "main":
    # 测试
    service = FunASRService()
    print("FunASR 服务已启动")
    print(service.get_model_info())
