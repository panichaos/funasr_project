@echo off
chcp 65001

echo ============================================
echo   FunASR 语音识别服务
echo ============================================

:: 检查 Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 找不到 Python，请确保已安装 Python 3.8+
    exit /b 1
)

echo [1/3] Python 版本: 
python --version

echo.
echo [2/3] 检查依赖...
pip show funasr >nul 2>&1
if errorlevel 1 (
    echo [信息] 正在安装依赖...
    pip install -r requirements.txt
) else (
    echo [信息] 依赖已安装
)

echo.
echo [3/3] 启动 API 服务...
echo.
echo ============================================
echo   服务地址: http://localhost:8000
echo   API 文档: http://localhost:8000/docs
echo   演示页面: http://localhost:8000/demo
echo ============================================
echo.

python api_server.py

pause