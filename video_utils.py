"""
视频处理工具
支持从视频文件中提取音频
"""
import os
import subprocess
import logging
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# 视频文件扩展名
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.m4a', '.ogg', '.aac', '.wma'}


def is_video_file(file_path: str) -> bool:
    """判断是否为视频文件"""
    ext = Path(file_path).suffix.lower()
    return ext in VIDEO_EXTENSIONS


def is_audio_file(file_path: str) -> bool:
    """判断是否为音频文件"""
    ext = Path(file_path).suffix.lower()
    return ext in AUDIO_EXTENSIONS


def extract_audio_from_video(
    video_path: str,
    output_path: Optional[str] = None,
    sample_rate: int = 16000,
    channels: int = 1
) -> str:
    """
    从视频文件中提取音频

    Args:
        video_path: 视频文件路径
        output_path: 输出音频文件路径（可选）
        sample_rate: 采样率（默认16kHz）
        channels: 声道数（默认单声道）

    Returns:
        str: 提取的音频文件路径
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    # 生成输出路径
    if output_path is None:
        output_dir = tempfile.gettempdir()
        output_path = os.path.join(output_dir, f"extracted_audio_{os.getpid()}.wav")

    # 构建 ffmpeg 命令
    # -vn: 不处理视频
    # -ar: 采样率
    # -ac: 声道数
    # -acodec pcm_s16le: 16-bit PCM 编码
    cmd = [
        'ffmpeg',
        '-y',  # 覆盖输出文件
        '-i', video_path,  # 输入文件
        '-vn',  # 禁用视频
        '-ar', str(sample_rate),  # 采样率
        '-ac', str(channels),  # 声道数
        '-acodec', 'pcm_s16le',  # 音频编码
        '-f', 'wav',  # 输出格式
        output_path
    ]

    logger.info(f"正在从视频提取音频: {video_path} -> {output_path}")

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )

        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            logger.info(f"音频提取成功: {output_path} ({file_size} bytes)")
            return output_path
        else:
            raise RuntimeError("音频提取失败，输出文件未生成")

    except subprocess.CalledProcessError as e:
        logger.error(f"ffmpeg 执行失败: {e.stderr}")
        raise RuntimeError(f"音频提取失败: {e.stderr}")
    except FileNotFoundError:
        raise RuntimeError("未找到 ffmpeg，请确保已安装 ffmpeg 并添加到系统 PATH")


def get_media_duration(file_path: str) -> float:
    """
    获取媒体文件时长（秒）

    Args:
        file_path: 媒体文件路径

    Returns:
        float: 时长（秒）
    """
    cmd = [
        'ffprobe',
        '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        file_path
    ]

    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, ValueError):
        return 0.0


def get_media_info(file_path: str) -> dict:
    """
    获取媒体文件信息

    Args:
        file_path: 媒体文件路径

    Returns:
        dict: 媒体信息
    """
    cmd = [
        'ffprobe',
        '-v', 'error',
        '-show_entries', 'format=duration',
        '-show_entries', 'stream=codec_type,codec_name,sample_rate,channels',
        '-of', 'json',
        file_path
    ]

    try:
        import json
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return json.loads(result.stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return {}


def process_media_file(
    file_path: str,
    sample_rate: int = 16000
) -> str:
    """
    处理媒体文件，返回可用于 ASR 的音频文件路径

    Args:
        file_path: 媒体文件路径
        sample_rate: 采样率

    Returns:
        str: 音频文件路径（如果是视频则提取音频，如果是音频则直接返回）
    """
    if is_video_file(file_path):
        return extract_audio_from_video(file_path, sample_rate=sample_rate)
    elif is_audio_file(file_path):
        return file_path
    else:
        raise ValueError(f"不支持的文件类型: {Path(file_path).suffix}")


if __name__ == "__main__":
    # 测试
    import sys

    if len(sys.argv) > 1:
        test_path = sys.argv[1]
        print(f"处理文件: {test_path}")
        print(f"是否为视频: {is_video_file(test_path)}")
        print(f"是否为音频: {is_audio_file(test_path)}")

        if is_video_file(test_path):
            try:
                audio_path = extract_audio_from_video(test_path)
                print(f"提取音频成功: {audio_path}")
                duration = get_media_duration(audio_path)
                print(f"音频时长: {duration:.2f}秒")
            except Exception as e:
                print(f"处理失败: {e}")
    else:
        print("用法: python video_utils.py <文件路径>")