local capture = assert(SMODS.load_file("src/lua/red_ai/snapshot.lua"))()
local function copy(value)
  if type(value) ~= "table" then return value end
  local out = {}
  for k,v in pairs(value) do out[k] = copy(v) end
  return out
end
local mode, revision, snapshot, run = 1, 0, nil, nil
local action, sent, worker, font, font_size, pressed
local modes = {"关闭", "手动", "托管"}
local function invalidate()
  revision = revision + 1
  action, sent = nil, false
end

local function equal(a,b)
  if type(a) ~= "table" or type(b) ~= "table" then return a == b end
  for k,v in pairs(a) do if not equal(v,b[k]) then return false end end
  for k in pairs(b) do if a[k]==nil then return false end end
  return true
end

local function refresh()
  local next_state = mode ~= 1 and capture() or nil
  if run ~= G.GAME or not equal(next_state,snapshot) then
    invalidate()
    run = G.GAME
    snapshot = copy(next_state)
  end
end

local function endpoint(name,schema,execute)
  assert(BB_DISPATCHER.register({name=name,description=name,schema=schema,execute=execute}))
end
local int={type="integer",required=true}
local str={type="string",required=true}
endpoint("red_ai_status",{revision=int},function(p,reply)
  refresh()
  reply({mode=mode,revision=revision,run=tostring(run),snapshot=p.revision~=revision and snapshot or nil})
end)
endpoint("red_ai_info",{revision=int,action=str},function(p,reply)
  refresh()
  if mode~=1 and snapshot and p.revision==revision then action=p.action end
  reply({ok=true})
end)
local allowed={select=true,skip=true,play=true,discard=true,cash_out=true,next_round=true,
  buy=true,sell=true,use=true,pack=true,rearrange=true,reroll=true}
endpoint("red_ai_act",{revision=int,method=str,args={type="table",required=true}},function(p,reply)
  refresh()
  if mode~=3 or not snapshot or sent or p.revision~=revision or not allowed[p.method] then
    reply({accepted=false})
    return
  end
  sent=true
  BB_DISPATCHER.dispatch({method=p.method,params=p.args})
end)

local function choose(i)
  if i==mode then return end
  mode=i
  invalidate()
  snapshot=nil
  if mode==1 then return end
  if worker and worker:isRunning() then return end
  local windows=love.system.getOS()=="Windows"
  local name=windows and "red-ai-worker.cmd" or "red-ai-worker.sh"
  if not love.filesystem.getInfo(name) then action="请先安装 AI 推理组件" return end
  local path=love.filesystem.getSaveDirectory().."/"..name
  local quoted=windows and ('""'..path..'" '..BB_SETTINGS.port..'"')
    or ("sh '"..path:gsub("'","'\\''").."' "..BB_SETTINGS.port)
  love.thread.getChannel("red_ai_exit"):clear()
  worker=love.thread.newThread([[local cmd=...
    local ok=os.execute(cmd)
    love.thread.getChannel("red_ai_exit"):push(tostring(ok))
  ]])
  worker:start(quoted)
end

local function layout()
  local w,h=love.graphics.getDimensions()
  local size=math.max(12,math.floor(math.min(h/48,w/80)))
  local cell=math.floor(size*4)
  return w-cell*3-size, size, cell, math.ceil(size*1.9),size
end

local old_draw=love.draw
love.draw=function(...)
  old_draw(...)
  if not G or G.STAGE~=G.STAGES.RUN then return end
  local x,y,c,h,s=layout()
  local g=love.graphics
  g.push("all")
  g.origin()
  if font_size~=s then font=g.newFont("resources/fonts/NotoSansSC-Bold.ttf",s); font_size=s end
  g.setFont(font)
  for i,label in ipairs(modes) do
    local left=x+(i-1)*c
    if mode==i then g.setColor(.13,.42,.37,.98) else g.setColor(.11,.14,.17,.95) end
    g.rectangle("fill",left,y,c-1,h,4,4)
    g.setColor(1,1,1,1)
    g.printf(label,left,y+(h-font:getHeight())/2,c,"center")
  end
  if mode~=1 then
    local width=c*4.8
    local left=x+c*3-width
    local supported=G.GAME.selected_back and G.GAME.selected_back.effect.center.key=="b_red"
    local info=action or (supported and "等候当前局面" or "仅支持红牌组")
    if love.thread.getChannel("red_ai_exit"):peek() then info="推理服务退出，请切换模式重试" end
    local _,lines=font:getWrap(info,width-s)
    local height=#lines*font:getHeight()+s
    g.setColor(.09,.12,.15,.94)
    g.rectangle("fill",left,y+h+2,width,height,4,4)
    g.setColor(1,1,1,1)
    g.printf(info,left+s/2,y+h+3,width-s,"left")
  end
  g.pop()
end

local old_press,old_release=love.mousepressed,love.mousereleased
love.mousepressed=function(mx,my,button,...)
  if button==1 and G and G.STAGE==G.STAGES.RUN then
    local x,y,c,h=layout()
    if mx>=x and mx<x+3*c and my>=y and my<y+h then
      pressed=true
      choose(1+math.floor((mx-x)/c))
      return
    end
  end
  return old_press(mx,my,button,...)
end
love.mousereleased=function(mx,my,button,...)
  if button==1 and pressed then pressed=false return end
  return old_release(mx,my,button,...)
end
