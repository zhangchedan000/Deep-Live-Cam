"""直播同传：中文语音实时翻译成英文语音。"""

APP_NAME = "LiveTranslator"
APP_TITLE = "直播同传"

try:  # 打包时由构建流程写入
    from ._build import VERSION
except Exception:
    try:  # 合并进 Deep-Live-Cam 后，用整个软件的版本号
        from modules._build import VERSION
    except Exception:  # 本地运行
        VERSION = "dev"
