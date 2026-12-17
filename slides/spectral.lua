--[[
spectral.lua - lets the reveal.js-oriented markup of the lecture decks also
render as Beamer (PDF). For HTML output the filter does nothing: there the
classes are styled by spectral.css. Runs at the pre-ast stage (_quarto.yml).

  ::: {.keybox} ... :::               -> \begin{keybox} ... \end{keybox}  (tcolorbox)
  ::: {.sidebox} ... :::              -> \begin{sidebox} ... \end{sidebox}
  ::: {.keybox .small} / {.large}     -> \scriptsize / \large inside the box
  [Examples]{.boxtitle}               -> bold title line in the box colour
  [text]{.red} / [text]{.blue}        -> \textcolor{smred}{..} / \textcolor{smblue}{..}
  ## Title {.dense} / {.smaller}      -> frame typeset in \small
  ## Title {.code-full}               -> code in \scriptsize, frame may break over pages
  ## Title {.scrollable}              -> frame may break over pages
  ::: {.panel-tabset}                 -> one frame per tab, titled "Title: Tab";
                                         a tab whose heading has {.html-only} is dropped
  ::: {.fig-fill style="width: 72%"}  -> images inside get width 0.72\linewidth
  ::: {.fig-fill pdf-height="0.6"}    -> ... and at most 0.6\textheight (default 0.66)
  $\color{#c62a3d} x$                 -> \color[HTML]{C62A3D} (LaTeX has no #rrggbb)
]]

local function is_beamer()
  if quarto and quarto.doc and quarto.doc.is_format then
    return quarto.doc.is_format("beamer")
  end
  return FORMAT:match("beamer") ~= nil
end

local function raw(tex) return pandoc.RawBlock("latex", tex) end

-- 1. Tabsets -> consecutive frames -----------------------------------------
local function split_tabsets(doc)
  local out = pandoc.List()
  local hdr_idx = nil                    -- index in `out` of the current slide title
  for _, blk in ipairs(doc.blocks) do
    if blk.t == "Header" and blk.level <= 2 then
      out:insert(blk)
      hdr_idx = (blk.level == 2) and #out or nil
    elseif blk.t == "Div" and blk.classes:includes("panel-tabset") and hdr_idx then
      local hdr = out[hdr_idx]
      local tabs = {}
      for _, b in ipairs(blk.content) do
        if b.t == "Header" then
          tabs[#tabs + 1] = { title = b.content, blocks = pandoc.List(),
                              skip = b.classes:includes("html-only") }
        elseif #tabs > 0 then
          tabs[#tabs].blocks:insert(b)
        end
      end
      local kept = {}
      for _, tab in ipairs(tabs) do
        if not tab.skip then kept[#kept + 1] = tab end
      end
      for k, tab in ipairs(kept) do
        local title = hdr.content:clone()
        title:extend({ pandoc.Str(":"), pandoc.Space() })
        title:extend(tab.title)
        local id = hdr.identifier
        if k > 1 and id ~= "" then id = id .. "-" .. k end
        local h = pandoc.Header(2, title, pandoc.Attr(id, hdr.classes:clone(), {}))
        if k == 1 then out[hdr_idx] = h else out:insert(h) end
        out:extend(tab.blocks)
      end
    else
      out:insert(blk)
    end
  end
  doc.blocks = out
  return doc
end

-- 2. Slide classes -> frame options / font size ------------------------------
local function frame_options(doc)
  local out = pandoc.List()
  for _, blk in ipairs(doc.blocks) do
    out:insert(blk)
    if blk.t == "Header" and blk.level == 2 then
      local cls = blk.classes
      if cls:includes("code-full") or cls:includes("scrollable") then
        if not cls:includes("allowframebreaks") then cls:insert("allowframebreaks") end
      end
      if cls:includes("dense") or cls:includes("smaller") then out:insert(raw("\\small")) end
      if cls:includes("code-full") then out:insert(raw("\\fvset{fontsize=\\scriptsize}")) end
    end
  end
  doc.blocks = out
  return doc
end

-- 3. Boxes, coloured spans, figure sizes, colours in maths ------------------
local function frac(style)            -- "width: 72%" -> "0.72"
  local p = style and style:match("width:%s*([%d%.]+)%%")
  return p and string.format("%.3g", tonumber(p) / 100) or nil
end

-- every figure fits below the frame title: at most `w` of the line width and
-- `h` of the text height (fig-fill: pdf-height="0.6" overrides the default)
local DEFAULT_H = "0.66"
local function bounded(img, w, h)
  return pandoc.RawInline("latex", string.format(
    "\\includegraphics[width=%s\\linewidth,height=%s\\textheight,keepaspectratio]{%s}",
    w or "1", h or DEFAULT_H, img.src))
end

-- a paragraph holding only an image (a code-cell figure) is centred
local function centred_figure(w, h)
  return function(para)
    local imgs, other = {}, false
    for _, el in ipairs(para.content) do
      if el.t == "Image" then imgs[#imgs + 1] = el
      elseif el.t ~= "Space" and el.t ~= "SoftBreak" and el.t ~= "LineBreak" then other = true end
    end
    if #imgs == 1 and not other then
      return pandoc.RawBlock("latex", "{\\centering " .. bounded(imgs[1], w, h).text .. "\\par}")
    end
  end
end

local function boxes(div)
  local env = div.classes:includes("keybox") and "keybox"
           or div.classes:includes("sidebox") and "sidebox" or nil
  local size = div.classes:includes("small") and "\\scriptsize"
            or div.classes:includes("large") and "\\large" or nil
  if env then
    local blocks = pandoc.List({ raw("\\begin{" .. env .. "}") })
    if size then blocks:insert(raw(size)) end
    blocks:extend(div.content)
    blocks:insert(raw("\\end{" .. env .. "}"))
    return blocks
  end
  if div.classes:includes("fig-fill") then
    local w, h = frac(div.attributes.style), div.attributes["pdf-height"]
    -- two passes: a walk visits inlines before blocks, so the Para pass must run first
    return div:walk({ Para = centred_figure(w, h) })
              :walk({ Image = function(img) return bounded(img, w, h) end })
  end
  if size then                       -- a plain ::: {.small} block
    local blocks = pandoc.List({ raw("{" .. size) })
    blocks:extend(div.content)
    blocks:insert(raw("}"))
    return blocks
  end
end

local function spans(sp)
  local function wrap(pre, post)
    local l = pandoc.List({ pandoc.RawInline("latex", pre) })
    l:extend(sp.content)
    l:insert(pandoc.RawInline("latex", post))
    return l
  end
  if sp.classes:includes("boxtitle") then return wrap("\\smboxtitle{", "}") end
  if sp.classes:includes("red") then return wrap("\\textcolor{smred}{", "}") end
  if sp.classes:includes("blue") then return wrap("\\textcolor{smblue}{", "}") end
end

local function math_colors(m)
  local hex = function(h) return "[HTML]{" .. h:upper() .. "}" end
  m.text = m.text:gsub("(\\color)%s*{#(%x%x%x%x%x%x)}", function(c, h) return c .. hex(h) end)
  m.text = m.text:gsub("(\\textcolor)%s*{#(%x%x%x%x%x%x)}", function(c, h) return c .. hex(h) end)
  return m
end

if not is_beamer() then return {} end

return {
  { Pandoc = split_tabsets },
  { Pandoc = frame_options },
  { Div = boxes, Span = spans, Math = math_colors },
  { Para = centred_figure() },                          -- figures outside .fig-fill:
  { Image = function(img) return bounded(img) end },    -- centre first, then bound
}
