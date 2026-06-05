"""
诊断脚本 - 检查环境和依赖
"""
import sys
import subprocess

def check_python_version():
    """检查 Python 版本"""
    print(f"Python 版本: {sys.version}")
    if sys.version_info < (3, 8):
        print("❌ 需要 Python >= 3.8")
        return False
    print("✅ Python 版本符合要求")
    return True

def check_package(name, import_name=None):
    """检查 Python 包是否安装"""
    if import_name is None:
        import_name = name
    try:
        __import__(import_name)
        print(f"✅ {name} 已安装")
        return True
    except ImportError:
        print(f"❌ {name} 未安装")
        return False

def check_ffmpeg():
    """检查 ffmpeg 是否安装"""
    try:
        result = subprocess.run(['ffmpeg', '-version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        version = result.stdout.split('\n')[0]
        print(f"✅ ffmpeg 已安装: {version}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ ffmpeg 未安装或未添加到 PATH")
        return False

def check_model():
    """检查是否能加载模型"""
    try:
        from funasr import AutoModel
        print("✅ funasr 可以导入")

        # 尝试加载 SenseVoice
        print("正在测试加载 SenseVoiceSmall 模型（首次需要下载，请耐心等待）...")
        model = AutoModel(
            model="iic/SenseVoiceSmall",
            device="cpu"
        )
        print("✅ SenseVoiceSmall 模型加载成功")
        return True
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return False

def main():
    print("=" * 60)
    print("FunASR 环境诊断")
    print("=" * 60)
    print()

    results = []

    # 1. Python 版本
    print("1. Python 版本检查")
    results.append(check_python_version())
    print()

    # 2. 检查关键包
    print("2. 依赖包检查")
    results.append(check_package("funasr"))
    results.append(check_package("modelscope"))
    results.append(check_package("fastapi"))
    results.append(check_package("uvicorn"))
    results.append(check_package("numpy"))
    results.append(check_package("soundfile"))
    results.append(check_package("librosa"))
    results.append(check_package("pydantic"))
    results.append(check_package("pyyaml", "yaml"))
    print()

    # 3. 检查 ffmpeg
    print("3. ffmpeg 检查")
    results.append(check_ffmpeg())
    print()

    # 4. 检查模型加载
    print("4. 模型加载检查")
    results.append(check_model())
    print()

    # 总结
    print("=" * 60)
    if all(results):
        print("✅ 所有检查通过！可以开始使用 FunASR 服务。")
    else:
        print("❌ 部分检查未通过，请根据上方提示安装缺失的依赖。")
        print()
        print("安装命令:")
        print("  pip install -r requirements.txt")
        print()
        print("如果模型加载失败，请确保网络连接正常，ModelScope 会自动下载模型。")
    print("=" * 60)

if __name__ == "__main__":
    main()