-- Follow Balatro's own language setting, not the OS or inference environment.
local strings = {
  zh = {
    modes = {"关闭", "手动", "托管"},
    install = "请先安装 AI 推理组件",
    challenge = "仅支持普通牌局",
    waiting = "等候当前局面",
    exited = "推理服务退出，请切换模式重试",
  },
  en = {
    modes = {"Off", "Manual", "Autoplay"},
    install = "Please install the AI inference component first.",
    challenge = "Standard runs only",
    waiting = "Waiting for current position",
    exited = "Inference service stopped. Switch modes to retry.",
  },
}
return function(language)
  local code = type(language) == "string" and language:lower() or ""
  local key = (code == "zh" or code:match("^zh[_%-]")) and "zh" or "en"
  return strings[key], key
end
