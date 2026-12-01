-- Keep Pandoc's original heading IDs. The numbers appear in the page and TOC.
function Pandoc(doc)
  local section = doc.meta["llmsys-section"]
  if not section then
    return doc
  end

  local prefix = pandoc.utils.stringify(section)
  local counts = {0, 0, 0}

  return doc:walk({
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
      if prefix ~= "" then
        number = prefix .. "." .. number
      end
      heading.content:insert(1, pandoc.Space())
      heading.content:insert(1, pandoc.Span({pandoc.Str(number)}, pandoc.Attr("", {"llmsys-heading-number"})))
      return heading
    end
  })
end
