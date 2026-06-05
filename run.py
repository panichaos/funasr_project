#!/usr/bin/env python3
"""
FunASR 项目启动脚本
一键安装依赖、下载模型、启动服务
"""
import os
import sys
import subprocess
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_python_version():
    """检查 Python 版本"""
    if sys.version_info < (3, 8):
        logger.error("需要 Python 3.8 或更高版本")
        sys.exit(1)
    logger.info(f"Python 版本: {sys.version}")


def install_dependencies():
    """安装项目依赖"""
    logger.info("正在安装依赖...")
    requirements_file = "requirements.txt"

    if not os.path.exists(requirements_file):
        logger.error(f"找不到依赖文件: {requirements_file}")
        return False

    try:
        # 升级 pip
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        # 安装依赖
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", requirements_file])
        logger.info("依赖安装完成")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"依赖安装失败: {e}")
        return False


def download_models():
    """预下载所有模型"""
    logger.info("正在预下载模型...")
    try:
        from modelscope import snapshot_download

        models = {
            "sensevoice": "iic/SenseVoiceSmall",
            "sv": "iic/speech_campplus_sv_zh-cn_16k-common",
        }

        for name, model_id in models.items():
            try:
                logger.info(f"下载模型: {name} ({model_id})")
                snapshot_download(model_id)
                logger.info(f"模型 {name} 下载完成")
            except Exception as e:
                logger.warning(f"模型 {name} 下载失败: {e}")

        logger.info("模型预下载完成")
        return True
    except ImportError:
        logger.warning("无法导入 modelscope，请先安装依赖: pip install modelscope")
        return False


def start_server(host: str = "0.0.0.0", port: int = 8000):
    """启动 API 服务"""
    logger.info(f"启动 API 服务: http://{host}:{port}")
    logger.info(f"API 文档: http://{host}:{port}/docs")
    logger.info(f"演示页面: http://{host}:{port}/demo")

    try:
        from api_server import run_server
        run_server(host=host, port=port)
    except ImportError as e:
        logger.error(f"导入失败: {e}")
        logger.error("请确保已安装所有依赖: pip install -r requirements.txt")
        sys.exit(1)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="FunASR 项目启动脚本")
    parser.add_argument("--install", action="store_true", help="安装依赖")
    parser.add_argument("--download-models", action="store_true", help="预下载模型")
    parser.add_argument("--start", action="store_true", help="启动服务")
    parser.add_argument("--all", action="store_true", help="执行完整流程(安装+下载+启动)")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    args = parser.parse_args()

    # 如果没有参数，显示帮助信息
    if len(sys.argv) == 1:
        parser.print_help()
        print("\n快速开始:")
        print("  python run.py --all           # 安装依赖、下载模型并启动服务")
        print("  python run.py --install       # 仅安装依赖")
        print("  python run.py --start         # 仅启动服务")
        return

    # 检查 Python 版本
    check_python_version()

    # 执行完整流程
    if args.all:
        args.install = True
        args.download_models = True
        args.start = True

    # 安装依赖
    if args.install:
        if not install_dependencies():
            logger.error("依赖安装失败，退出")
            sys.exit(1)

    # 下载模型
    if args.download_models:
        download_models()

    # 启动服务
    if args.start:
        start_server(args.host, args.port)


if __name__ == "__main__":
    main()