"""
数据准备工具脚本
用于创建示例数据、转换音频格式、预处理数据
"""
import os
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_sample_dataset(output_dir: str, num_samples: int = 10):
    """
    创建示例数据集

    Args:
        output_dir: 输出目录
        num_samples: 样本数量
    """
    os.makedirs(output_dir, exist_ok=True)

    # 创建训练数据
    train_data = []
    for i in range(num_samples):
        train_data.append({
            "audio": f"train/audio_{i:04d}.wav",
            "text": f"这是第{i+1}句示例文本，用于训练语音识别模型"
        })

    train_path = os.path.join(output_dir, "train.json")
    with open(train_path, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    # 创建评估数据
    eval_data = []
    for i in range(max(1, num_samples // 5)):
        eval_data.append({
            "audio": f"eval/audio_{i:04d}.wav",
            "text": f"这是第{i+1}句评估文本"
        })

    eval_path = os.path.join(output_dir, "eval.json")
    with open(eval_path, 'w', encoding='utf-8') as f:
        for item in eval_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    # 创建数据说明文件
    readme_content = """# 数据集说明

## 数据格式

每行一个 JSON 对象:

```json
{"audio": "path/to/audio.wav", "text": "对应的文本"}
```

## 字段说明

- `audio`: 音频文件路径 (支持 WAV, MP3, FLAC 等格式)
- `text`: 对应的文本内容

## 注意事项

1. 音频文件应为 16kHz 采样率
2. 文本应为 UTF-8 编码
3. 建议使用单声道音频
4. 音频时长建议在 1-30 秒之间

## 目录结构

```
data/
├── train.json    # 训练数据
├── eval.json     # 评估数据
└── audio/        # 音频文件目录
    ├── train/
    └── eval/
```
"""
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)

    logger.info(f"示例数据集已创建: {output_dir}")
    logger.info(f"  训练样本: {len(train_data)}")
    logger.info(f"  评估样本: {len(eval_data)}")
    logger.info(f"  请根据示例格式准备实际数据")


def validate_dataset(data_dir: str) -> Dict:
    """
    验证数据集格式

    Args:
        data_dir: 数据目录

    Returns:
        Dict: 验证结果
    """
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }

    train_path = os.path.join(data_dir, "train.json")
    if not os.path.exists(train_path):
        results["valid"] = False
        results["errors"].append(f"训练数据文件不存在: {train_path}")
        return results

    # 检查训练数据
    train_count = 0
    with open(train_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if "audio" not in item:
                    results["errors"].append(f"缺少 'audio' 字段")
                    results["valid"] = False
                if "text" not in item:
                    results["errors"].append(f"缺少 'text' 字段")
                    results["valid"] = False
                train_count += 1
            except json.JSONDecodeError:
                results["errors"].append(f"JSON 格式错误: {line[:50]}")
                results["valid"] = False

    results["stats"]["train_count"] = train_count

    # 检查评估数据
    eval_path = os.path.join(data_dir, "eval.json")
    if os.path.exists(eval_path):
        eval_count = 0
        with open(eval_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    eval_count += 1
        results["stats"]["eval_count"] = eval_count
    else:
        results["warnings"].append("缺少评估数据文件 eval.json")

    return results


def convert_audio_format(input_dir: str, output_dir: str, target_sr: int = 16000):
    """
    批量转换音频格式

    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        target_sr: 目标采样率
    """
    try:
        import soundfile as sf
        import librosa

        os.makedirs(output_dir, exist_ok=True)

        for filename in os.listdir(input_dir):
            if filename.lower().endswith(('.wav', '.mp3', '.flac', '.m4a')):
                input_path = os.path.join(input_dir, filename)
                output_path = os.path.join(output_dir, f"{Path(filename).stem}.wav")

                try:
                    # 加载音频
                    audio, sr = librosa.load(input_path, sr=target_sr, mono=True)
                    # 保存为标准格式
                    sf.write(output_path, audio, target_sr)
                    logger.info(f"已转换: {filename} -> {output_path}")
                except Exception as e:
                    logger.error(f"转换失败 {filename}: {e}")

        logger.info("音频转换完成")

    except ImportError:
        logger.error("请先安装依赖: pip install librosa soundfile")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="数据准备工具")
    parser.add_argument("--create-sample", action="store_true", help="创建示例数据集")
    parser.add_argument("--validate", help="验证数据集目录")
    parser.add_argument("--convert-audio", help="转换音频格式 (输入目录)")
    parser.add_argument("--output-dir", default="./data", help="输出目录")
    parser.add_argument("--num-samples", type=int, default=10, help="样本数量")
    parser.add_argument("--target-sr", type=int, default=16000, help="目标采样率")
    args = parser.parse_args()

    if args.create_sample:
        create_sample_dataset(args.output_dir, args.num_samples)
    elif args.validate:
        results = validate_dataset(args.validate)
        print(json.dumps(results, ensure_ascii=False, indent=2))
    elif args.convert_audio:
        convert_audio_format(args.convert_audio, args.output_dir, args.target_sr)
    else:
        parser.print_help()
        print("\n示例:")
        print("  python prepare_data.py --create-sample --output-dir ./data")
        print("  python prepare_data.py --validate ./data")
        print("  python prepare_data.py --convert-audio ./raw_audio --output-dir ./data/audio")


if __name__ == "__main__":
    main()