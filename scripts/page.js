const all = (selector, root = document) => [...root.querySelectorAll(selector)];
const picker = document.getElementById("picker");
const plot = document.querySelector(".plot");
const tip = document.querySelector(".tip");
const table = document.getElementById("all-models");

// One chosen model, marked everywhere it appears.
function pick(name) {
  picker.value = name;
  for (const el of all("[data-m]")) el.classList.toggle("on", el.dataset.m === name);
  const dot = plot.querySelector(".pt.on");
  if (dot) dot.parentNode.append(dot); // last in an SVG paints on top
}

// Two models share one size and nearly overlap, so take the closest dot, not the one on top.
function nearest(event) {
  let found = null;
  let limit = 32;
  for (const dot of all(".pt", plot)) {
    const box = dot.querySelector(".dot").getBoundingClientRect();
    const x = box.x + box.width / 2;
    const y = box.y + box.height / 2;
    const distance = Math.hypot(x - event.clientX, y - event.clientY);
    if (distance < limit) {
      limit = distance;
      found = { dot, x, y };
    }
  }
  return found;
}

function hover(event) {
  const hit = event.type === "pointermove" && event.pointerType === "mouse" && nearest(event);
  const wasOpen = tip.classList.contains("open");
  tip.classList.toggle("open", Boolean(hit));
  tip.toggleAttribute("data-instant", wasOpen && Boolean(hit));
  plot.style.cursor = hit ? "pointer" : "";
  if (!hit) return;
  const { name, acc, size } = hit.dot.dataset;
  const value = document.createElement("b");
  value.textContent = acc;
  tip.replaceChildren(value, ` ${name}, ${size}`);
  const box = plot.getBoundingClientRect();
  const half = tip.offsetWidth / 2;
  tip.style.left = `${Math.min(Math.max(hit.x - box.x, half), box.width - half)}px`;
  tip.style.top = `${hit.y - box.y}px`;
}

function sort(event) {
  const th = event.target.closest("button")?.closest("th");
  if (!th) return;
  const down = th.getAttribute("aria-sort") === "ascending";
  for (const el of all("[aria-sort]", table)) el.removeAttribute("aria-sort");
  th.setAttribute("aria-sort", down ? "descending" : "ascending");
  const value = row => Number(row.cells[th.cellIndex].dataset.v);
  const rows = all("tbody tr", table).sort((a, b) => (down ? value(b) - value(a) : value(a) - value(b)));
  table.tBodies[0].append(...rows);
}

document.documentElement.classList.add("js");
for (const el of all(":disabled")) el.disabled = false;
picker.addEventListener("change", () => pick(picker.value));
plot.addEventListener("click", event => {
  const hit = nearest(event);
  if (hit) pick(hit.dot.dataset.m);
});
plot.addEventListener("pointermove", hover);
plot.addEventListener("pointerleave", hover);
table.tHead.addEventListener("click", sort);
document.addEventListener("click", event => {
  const row = event.target.closest("tr[data-m]");
  if (row) pick(row.dataset.m);
});
pick(picker.value); // browsers restore the last choice on reload
