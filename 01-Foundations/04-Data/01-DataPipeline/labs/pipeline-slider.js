"use strict";
// A list of stops represents a model configuration; a numeric interval uses its actual scale.
function addSlider(container, spec, onInput) {
  const {label, unit = "", initial, stops, min, max, step = 1} = spec;
  const field = document.createElement("div");
  field.className = "slider";
  const heading = document.createElement("label");
  const name = document.createElement("span");
  const readout = document.createElement("strong");
  const input = document.createElement("input");
  const id = "parameter-" + container.childElementCount;
  name.id = id + "-name";
  name.textContent = label;
  readout.setAttribute("aria-hidden", "true");
  input.type = "range";
  input.id = id;
  input.setAttribute("aria-labelledby", name.id);
  input.min = stops ? 0 : min;
  input.max = stops ? stops.length - 1 : max;
  input.step = stops ? 1 : step;
  input.value = stops ? stops.indexOf(initial) : initial;
  heading.htmlFor = id;
  heading.append(name, readout);
  field.append(heading, input);
  container.append(field);
  function value() {
    return stops ? stops[input.valueAsNumber] : input.valueAsNumber;
  }
  function reflect() {
    const text = value() + (unit ? " " + unit : "");
    readout.textContent = text;
    input.setAttribute("aria-valuetext", text);
  }
  reflect();
  input.addEventListener("input", () => { reflect(); onInput(); });
  return value;
}
