"""
FunASR API 测试脚本
用于测试 API 服务各项功能
"""
import os
import sys
import json
import time
import requests
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_URL = "http://localhost:8000"


def test_health():
    """测试健康检查"""
    logger.info("测试健康检查...")
    try:
        response = requests.get(f"{BASE_URL}/api/health")
        if response.status_code == 200:
            data = response.json()
            logger.info(f"服务状态: {data['status']}")
            logger.info(f"时间戳: {data['timestamp']}")
            return True
        else:
            logger.error(f"健康检查失败: {response.status_code}")
            return False
    except Exception as e:
        logger.error(f"健康检查异常: {e}")
        return False


def test_models():
    """测试模型信息"""
    logger.info("测试模型信息...")
    try:
        response = requests.get(f"{BASE_URL}/api/models")
        if response.status_code == 200:
            data = response.json()
            logger.info(f"模型信息: {json.dumps(data, ensure_ascii=False, indent=2)}")
            return True
        else:
            logger.error(f"获取模型信息失败: {response.status_code}")
            return False
    except Exception as e:
        logger.error(f"获取模型信息异常: {e}")
        return False


def test_recognize_file(audio_path: str, language: str = "zh"):
    """测试文件识别"""
    logger.info(f"测试文件识别: {audio_path}, 语言: {language}")

    if not os.path.exists(audio_path):
        logger.warning(f"音频文件不存在: {audio_path}")
        return False

    try:
        with open(audio_path, 'rb') as f:
            files = {'file': (os.path.basename(audio_path), f, 'audio/wav')}
            data = {
                'language': language,
                'enable_timestamp': 'true',
                'enable_speaker': 'false'
            }

            start_time = time.time()
            response = requests.post(f"{BASE_URL}/api/recognize/file", files=files, data=data)
            elapsed = time.time() - start_time

            if response.status_code == 200:
                result = response.json()
                if result.get('success'):
                    logger.info(f"识别成功!")
                    logger.info(f"  文本: {result['text']}")
                    logger.info(f"  语言: {result['language']}")
                    logger.info(f"  置信度: {result['confidence']}")
                    logger.info(f"  处理时间: {elapsed:.2f}s")
                    return True
                else:
                    logger.error(f"识别失败: {result.get('message', 'Unknown')}")
                    return False
            else:
                logger.error(f"请求失败: {response.status_code}")
                return False

    except Exception as e:
        logger.error(f"文件识别异常: {e}")
        return False


def test_websocket():
    """测试 WebSocket 实时识别"""
    logger.info("测试 WebSocket 实时识别...")
    try:
        import websocket
        import base64

        ws = websocket.create_connection(f"ws://localhost:8000/api/ws/recognize")

        # 发送配置
        config = {
            "type": "config",
            "params": {"language": "zh", "chunk_duration": 0.6}
        }
        ws.send(json.dumps(config))
        response = ws.recv()
        logger.info(f"配置响应: {response}")

        # 发送结束信号
        ws.send(json.dumps({"type": "end"}))
        response = ws.recv()
        logger.info(f"结束响应: {response}")

        ws.close()
        return True

    except ImportError:
        logger.warning("未安装 websocket-client，跳过 WebSocket 测试")
        logger.info("安装: pip install websocket-client")
        return False
    except Exception as e:
        logger.error(f"WebSocket 测试异常: {e}")
        return False


def test_all():
    """运行所有测试"""
    logger.info("=" * 50)
    logger.info("FunASR API 测试开始")
    logger.info("=" * 50)

    tests = [
        ("健康检查", test_health),
        ("模型信息", test_models),
        # ("文件识别", lambda: test_recognize_file("./data/test.wav")),
        ("WebSocket", test_websocket),
    ]

    results = []
    for name, test_func in tests:
        logger.info(f"\n{'=' * 30}")
        logger.info(f"测试: {name}")
        logger.info(f"{'=' * 30}")
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            logger.error(f"测试 {name} 异常: {e}")
            results.append((name, False))

    # 打印测试结果
    logger.info(f"\n{'=' * 50}")
    logger.info("测试结果汇总")
    logger.info(f"{'=' * 50}")
    for name, result in results:
        status = "通过" if result else "失败"
        logger.info(f"{name}: {status}")

    passed = sum(1 for _, r in results if r)
    total = len(results)
    logger.info(f"\n总计: {passed}/{total} 通过")

    return all(r for _, r in results)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="FunASR API 测试脚本")
    parser.add_argument("--url", default="http://localhost:8000", help="API 地址")
    parser.add_argument("--file", help="测试音频文件路径")
    args = parser.parse_args()

    BASE_URL = args.url

    if args.file:
        test_recognize_file(args.file)
    else:
        test_all()