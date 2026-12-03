-- launch: "Open in Colab" and "Open in molab" buttons for a chapter notebook.
--
-- Usage, on its own line near the top of a chapter:
--
--   {{< launch path="notebooks/087-logistic-regression-binary" >}}
--
-- `path` is the notebook path in the repository WITHOUT an extension. The Colab
-- button opens `<path>.ipynb` and the molab button opens `<path>.py` (a marimo
-- notebook). Both notebooks are produced by scripts/build_notebooks.py.
--
-- Optional keyword arguments:
--   repo="owner/name"  GitHub repository (default: from book.repo-url)
--   branch="main"      branch to open (default: book.repo-branch, else "main")
--   colab="false"      hide the Colab button
--   molab="false"      hide the molab button
--
-- HTML output gets badge images; any other format gets plain text links, so the
-- shortcode never breaks a non-HTML render.

local function str(x)
  if x == nil then
    return nil
  end
  local s = pandoc.utils.stringify(x)
  if s == "" then
    return nil
  end
  return s
end

local function book_value(meta, key)
  local book = meta and meta["book"]
  if type(book) == "table" then
    return str(book[key])
  end
  return nil
end

local function repo_from_meta(meta)
  local url = book_value(meta, "repo-url")
  if url then
    local owner_repo = url:match("github%.com/([^/]+/[^/%s]+)")
    if owner_repo then
      return (owner_repo:gsub("%.git$", ""):gsub("/$", ""))
    end
  end
  return "mikenguyen13/ai_in_action"
end

local function escape_attr(s)
  return (s:gsub("&", "&amp;"):gsub('"', "&quot;"):gsub("<", "&lt;"):gsub(">", "&gt;"))
end

return {
  ["launch"] = function(args, kwargs, meta)
    local path = str(kwargs["path"]) or str(args[1])
    if not path then
      quarto.log.error("launch shortcode: missing path=\"...\"")
      return pandoc.Inlines({})
    end
    path = path:gsub("^/", ""):gsub("%.ipynb$", ""):gsub("%.py$", ""):gsub("%.qmd$", "")

    local repo = str(kwargs["repo"]) or repo_from_meta(meta)
    local branch = str(kwargs["branch"]) or book_value(meta, "repo-branch") or "main"
    local show_colab = str(kwargs["colab"]) ~= "false"
    local show_molab = str(kwargs["molab"]) ~= "false"

    local colab_url = "https://colab.research.google.com/github/" .. repo
      .. "/blob/" .. branch .. "/" .. path .. ".ipynb"
    -- molab mirrors a GitHub notebook when github.com is replaced by
    -- molab.marimo.io/github. Without the /wasm suffix the notebook runs on a
    -- molab server, which has torch and the rest of the scientific stack.
    local molab_url = "https://molab.marimo.io/github/" .. repo
      .. "/blob/" .. branch .. "/" .. path .. ".py"

    if quarto.doc.is_format("html") then
      quarto.doc.add_html_dependency({
        name = "launch-buttons",
        version = "0.1.0",
        stylesheets = { "launch.css" },
      })
      local parts = {}
      if show_colab then
        table.insert(parts, '<a class="launch-button" href="' .. escape_attr(colab_url)
          .. '" target="_blank" rel="noopener">'
          .. '<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>')
      end
      if show_molab then
        table.insert(parts, '<a class="launch-button" href="' .. escape_attr(molab_url)
          .. '" target="_blank" rel="noopener">'
          .. '<img src="https://marimo.io/molab-shield.svg" alt="Open in molab"></a>')
      end
      return pandoc.RawInline("html",
        '<span class="launch-buttons" role="group" aria-label="Run this chapter as a notebook">'
        .. table.concat(parts, " ") .. "</span>")
    end

    local inlines = pandoc.Inlines({})
    if show_colab then
      inlines:insert(pandoc.Link("Open in Colab", colab_url))
    end
    if show_molab then
      if #inlines > 0 then
        inlines:insert(pandoc.Str(" |"))
        inlines:insert(pandoc.Space())
      end
      inlines:insert(pandoc.Link("Open in molab", molab_url))
    end
    return inlines
  end
}
