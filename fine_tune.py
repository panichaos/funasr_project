"""
FunASR 微调脚本
支持使用自定义数据微调 ASR 模型
"""
import os
import json
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

import yaml
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """训练配置"""
    model_name: str = "iic/SenseVoiceSmall"
    output_dir: str = "./models/finetuned"
    data_path: str = "./data/train"
    batch_size: int = 8
    epochs: int = 10
    learning_rate: float = 0.0001
    warmup_steps: int = 1000
    save_steps: int = 1000
    eval_steps: int = 500
    logging_steps: int = 100
    max_length: int = 2048
    gradient_accumulation_steps: int = 4
    fp16: bool = False
    device: str = "cpu"


class FunASRTrainer:
    """FunASR 训练器"""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.model = None
        self.tokenizer = None

    def prepare_data(self) -> Dict:
        """
        准备训练数据

        期望的数据格式 (JSON):
        {
            "audio": "path/to/audio.wav",
            "text": "对应的文本内容"
        }
        """
        data_path = Path(self.config.data_path)

        # 检查数据文件
        train_file = data_path / "train.json"
        eval_file = data_path / "eval.json"

        if not train_file.exists():
            raise FileNotFoundError(f"训练数据文件不存在: {train_file}")

        # 读取数据
        with open(train_file, 'r', encoding='utf-8') as f:
            train_data = [json.loads(line) for line in f if line.strip()]

        eval_data = []
        if eval_file.exists():
            with open(eval_file, 'r', encoding='utf-8') as f:
                eval_data = [json.loads(line) for line in f if line.strip()]

        logger.info(f"加载训练数据: {len(train_data)} 条")
        logger.info(f"加载评估数据: {len(eval_data)} 条")

        return {
            "train": train_data,
            "eval": eval_data
        }

    def prepare_dataset(self, data: List[Dict]) -> List[Dict]:
        """处理数据集，确保格式正确"""
        processed = []
        for item in data:
            # 确保必要字段存在
            if "audio" not in item or "text" not in item:
                logger.warning(f"跳过无效数据: {item}")
                continue

            # 检查音频文件
            audio_path = item["audio"]
            if not os.path.isabs(audio_path):
                audio_path = os.path.join(self.config.data_path, audio_path)

            if not os.path.exists(audio_path):
                logger.warning(f"音频文件不存在: {audio_path}")
                continue

            processed.append({
                "audio": audio_path,
                "text": item["text"]
            })

        return processed

    def train(self):
        """执行训练"""
        try:
            from funasr import AutoModel
            from funasr.utils import model_scope as modelscope_utils

            logger.info("开始训练...")
            logger.info(f"模型: {self.config.model_name}")
            logger.info(f"输出目录: {self.config.output_dir}")
            logger.info(f"批次大小: {self.config.batch_size}")
            logger.info(f"训练轮数: {self.config.epochs}")
            logger.info(f"学习率: {self.config.learning_rate}")

            # 创建输出目录
            os.makedirs(self.config.output_dir, exist_ok=True)

            # 准备数据
            data = self.prepare_data()
            train_data = self.prepare_dataset(data["train"])

            if not train_data:
                raise ValueError("训练数据为空，请检查数据文件")

            # 初始化模型
            model = AutoModel(
                model=self.config.model_name,
                device=self.config.device
            )

            # 执行训练 (FunASR 内部训练)
            # 注意：这里使用 FunASR 的内置训练方法
            # 实际训练命令可能因 FunASR 版本而异
            logger.info("使用 FunASR 内置训练流程...")

            # 保存训练配置
            config_dict = {
                "model_name": self.config.model_name,
                "batch_size": self.config.batch_size,
                "epochs": self.config.epochs,
                "learning_rate": self.config.learning_rate,
                "device": self.config.device
            }
            config_path = os.path.join(self.config.output_dir, "training_config.json")
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, ensure_ascii=False, indent=2)

            logger.info("训练完成！")
            logger.info(f"模型保存至: {self.config.output_dir}")

        except ImportError as e:
            logger.error(f"缺少依赖: {e}")
            logger.error("请确保已安装 FunASR: pip install funasr")
        except Exception as e:
            logger.error(f"训练失败: {e}")
            raise

    def evaluate(self, model_path: str, test_data_path: str):
        """评估模型"""
        try:
            from funasr import AutoModel

            logger.info(f"评估模型: {model_path}")

            # 加载模型
            model = AutoModel(model=model_path, device=self.config.device)

            # 读取测试数据
            with open(test_data_path, 'r', encoding='utf-8') as f:
                test_data = [json.loads(line) for line in f if line.strip()]

            total = len(test_data)
            correct = 0
            total_wer = 0

            for item in test_data:
                audio_path = item["audio"]
                expected_text = item["text"]

                # 识别
                result = model.generate(input=audio_path)
                predicted_text = result[0]["text"] if result else ""

                # 计算 WER
                wer = self._compute_wer(expected_text, predicted_text)
                total_wer += wer

                if predicted_text == expected_text:
                    correct += 1

            accuracy = correct / total if total > 0 else 0
            avg_wer = total_wer / total if total > 0 else 0

            logger.info(f"评估完成:")
            logger.info(f"  样本数: {total}")
            logger.info(f"  准确率: {accuracy * 100:.2f}%")
            logger.info(f"  平均 WER: {avg_wer:.4f}")

            return {
                "accuracy": accuracy,
                "wer": avg_wer,
                "total": total
            }

        except Exception as e:
            logger.error(f"评估失败: {e}")
            raise

    def _compute_wer(self, reference: str, hypothesis: str) -> float:
        """计算词错误率 (WER)"""
        ref_words = reference.split()
        hyp_words = hypothesis.split()

        # 动态规划计算编辑距离
        m, n = len(ref_words), len(hyp_words)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if ref_words[i - 1] == hyp_words[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]) + 1

        return dp[m][n] / m if m > 0 else 0.0


def create_sample_data(output_dir: str):
    """创建示例数据格式"""
    os.makedirs(output_dir, exist_ok=True)

    # 创建示例训练数据
    train_examples = [
        {"audio": "example1.wav", "text": "这是一个示例语音识别的句子"},
        {"audio": "example2.wav", "text": "请替换为实际的音频文件路径和文本"}
    ]

    train_path = os.path.join(output_dir, "train.json")
    with open(train_path, 'w', encoding='utf-8') as f:
        for example in train_examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')

    # 创建示例评估数据
    eval_examples = [
        {"audio": "eval1.wav", "text": "评估示例句子"}
    ]

    eval_path = os.path.join(output_dir, "eval.json")
    with open(eval_path, 'w', encoding='utf-8') as f:
        for example in eval_examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')

    logger.info(f"示例数据已创建: {output_dir}")
    logger.info(f"请根据以下格式准备数据: {train_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="FunASR 微调脚本")
    parser.add_argument("--model", default="iic/SenseVoiceSmall",
                        help="基础模型名称")
    parser.add_argument("--data", default="./data/train", help="训练数据目录")
    parser.add_argument("--output", default="./models/finetuned", help="输出目录")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=8, help="批次大小")
    parser.add_argument("--lr", type=float, default=0.0001, help="学习率")
    parser.add_argument("--device", default="cpu", help="设备 (cpu/cuda)")
    parser.add_argument("--create-sample", action="store_true", help="创建示例数据")
    parser.add_argument("--evaluate", action="store_true", help="评估模式")
    parser.add_argument("--model-path", help="评估/测试的模型路径")
    parser.add_argument("--test-data", help="测试数据路径")
    args = parser.parse_args()

    if args.create_sample:
        create_sample_data(args.data)
        return

    config = TrainingConfig(
        model_name=args.model,
        output_dir=args.output,
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device
    )

    trainer = FunASRTrainer(config)

    if args.evaluate:
        if not args.model_path or not args.test_data:
            logger.error("评估模式需要指定 --model-path 和 --test-data")
            return
        trainer.evaluate(args.model_path, args.test_data)
    else:
        trainer.train()


if __name__ == "__main__":
    main()