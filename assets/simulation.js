// Keep the original option values and model-specific constraints behind a stepped slider.
document.addEventListener("DOMContentLoaded", () => {
  for (const select of document.querySelectorAll("label select")) {
    const options = Array.from(select.options);
    if (!options.every(option => /^-?\d+(\.\d+)?%?$/.test(option.text.trim()))) continue;
    const range = document.createElement("input");
    range.type = "range";
    range.min = 0;
    range.step = 1;
    range.setAttribute("aria-label", select.getAttribute("aria-label") || select.parentNode.firstChild.textContent.trim());
    select.hidden = true;
    select.after(range);
    function sync() {
      range.max = options.findLastIndex(option => !option.disabled);
      range.value = select.selectedIndex;
      range.setAttribute("aria-valuetext", options[select.selectedIndex].text);
    }
    sync();
    range.addEventListener("input", () => {
      select.selectedIndex = Number(range.value);
      select.dispatchEvent(new Event("input", { bubbles: true }));
      select.dispatchEvent(new Event("change", { bubbles: true }));
      sync();
    });
    new MutationObserver(() => { sync(); range.dispatchEvent(new Event("refresh")); })
      .observe(select, { subtree: true, attributes: true, attributeFilter: ["disabled"] });
  }
  for (const range of document.querySelectorAll("label input[type=range]")) {
    if (range.parentElement.querySelector("b, strong")) continue;
    const value = document.createElement("span");
    value.className = "reading";
    value.setAttribute("aria-hidden", "true");
    range.after(value);
    const reflect = () => { value.textContent = range.getAttribute("aria-valuetext") || range.value; };
    reflect();
    range.addEventListener("input", reflect);
    range.addEventListener("refresh", reflect);
    range.form?.addEventListener("reset", () => queueMicrotask(reflect));
  }
});
