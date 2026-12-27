-- Keep Pandoc's original heading IDs. The numbers appear in the page and TOC.
function Pandoc(doc)
  local section = doc.meta["llmsys-section"]
  if not section then
    return doc
  end

  local counts = {0, 0, 0}

  -- Quarto's automatic preview covers figures but skips inline illustrations.
  if quarto.doc.is_format("html") and doc.meta.lightbox then
    doc = doc:walk({
      traverse = "topdown",
      Link = function(link) return link, false end,
      Figure = function(figure) return figure, false end,
      Image = function(image)
        if image.src:match("^images/") and not image.classes:includes("nolightbox")
            and not image.classes:includes("lightbox") then
          image.classes:insert("lightbox")
          return image
        end
      end
    })
  end

  return doc:walk({
    OrderedList = function(list)
      for _, item in ipairs(list.content) do
        local first = item[1]
        if first and (first.t == "Plain" or first.t == "Para") then
          local inlines = first.content
          local anchor = inlines[1]
          if anchor and anchor.t == "Span" and anchor.identifier:match("^ref%-") then
            local index = inlines[2] and inlines[2].t == "Space" and 3 or 2
            if inlines[index] and inlines[index].t == "Strong" then
              inlines[index] = pandoc.Span(inlines[index].content, pandoc.Attr("", {"reference-kind"}))
            end
            for _, inline in ipairs(inlines) do
              if inline.t == "Link" then
                inline.classes:insert("reference-title")
                break
              end
            end
          end
        end
      end
      return list
    end,
    Header = function(heading)
      local depth = heading.level - 1
      if depth < 1 or depth > 3 or heading.classes:includes("unnumbered") then
        return nil
      end

      -- A heading can skip a level. Start its missing parent at one.
      for level = 1, depth - 1 do
        counts[level] = math.max(counts[level], 1)
      end
      counts[depth] = counts[depth] + 1
      for level = depth + 1, 3 do
        counts[level] = 0
      end

      local number = table.concat(counts, ".", 1, depth)
      heading.content:insert(1, pandoc.Space())
      heading.content:insert(1, pandoc.Span({pandoc.Str(number)}, pandoc.Attr("", {"llmsys-heading-number"})))
      return heading
    end
  })
end
