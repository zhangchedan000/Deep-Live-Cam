@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title Deep-Live-Cam

if not exist "python\python.exe" (
    echo [错误] 找不到 python\python.exe，请把压缩包完整解压后再运行。
    pause
    exit /b 1
)

where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo [提示] 没检测到 NVIDIA 显卡驱动，软件会用 CPU 运行，画面会很卡。
    echo        请先到 https://www.nvidia.cn/drivers/ 安装最新的显卡驱动。
    echo.
) else (
    for /f "tokens=*" %%i in ('nvidia-smi --query-gpu^=name^,driver_version --format^=csv^,noheader 2^>nul') do echo 显卡: %%i
)

rem 人脸检测模型 insightface 固定从用户目录读取，首次运行时从包里复制过去，免得再联网下载。
set "IF_DIR=%USERPROFILE%\.insightface\models\buffalo_l"
if exist "models\buffalo_l\det_10g.onnx" if not exist "%IF_DIR%\det_10g.onnx" (
    echo 首次运行，正在复制人脸检测模型...
    xcopy /E /I /Y /Q "models\buffalo_l" "%IF_DIR%\" >nul
)

echo 正在启动，第一次打开可能要等 1 到 2 分钟...
"python\python.exe" run.py --execution-provider cuda --lang zh %*
if errorlevel 1 (
    echo.
    echo [出错了] 请把上面的报错截图发给开发者。
    pause
)
endlocal
