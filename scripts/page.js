const $ = id => document.getElementById(id);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];
const data = JSON.parse($("data").textContent);
const { models } = data;
const best = models[data.best];
const TYPES = "gqtwz";
const NAME = ["gluon", "quark", "top", "W", "Z"];
const COLOR = { fp: "#2272d8", qt: "#e05a10", pr: "#0a9a78", bl: "#858585" };
const BAD = "#d93a3f";

const number = (v, digits = 0) => v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const percent = v => (v > 0.995 ? ">99%" : `${number(v * 100, v < 0.0995 ? 1 : 0)}%`);
const peak = values => values.indexOf(Math.max(...values));
const mix = (a, b, t) => a + (b - a) * t;
const within = (v, low, high) => Math.min(high, Math.max(low, v));
const travel = t => (t < 0.5 ? 8 * t ** 4 : 1 - 8 * (1 - t) ** 4); // the same curve as --ease-in-out

const shuffled = n => Array.from({ length: n }, (_, i) => [Math.random(), i]).sort(([a], [b]) => a - b).map(([, i]) => i);

const calm = matchMedia("(prefers-reduced-motion: reduce)");
const bring = element => element.scrollIntoView({ block: "nearest", behavior: calm.matches ? "auto" : "smooth" });
const frames = {};

// Calls draw with 0 to 1. A new run under the same key takes over from the one before.
function run(key, ms, draw, done = () => {}) {
  cancelAnimationFrame(frames[key]);
  const start = performance.now();
  const step = now => {
    const t = calm.matches ? 1 : within((now - start) / ms, 0, 1);
    draw(t);
    if (t < 1) frames[key] = requestAnimationFrame(step);
    else done();
  };
  step(start);
}

// A canvas that stays sharp, follows its size, and costs nothing while it is off screen.
function board(id, draw) {
  const canvas = $(id);
  const ctx = canvas.getContext("2d");
  let visible = false;
  const paint = () => {
    if (!visible) return;
    const { clientWidth: w, clientHeight: h } = canvas;
    const sharp = Math.min(devicePixelRatio, 2); // a third pixel is hard to see and takes twice the work
    const size = { width: Math.round(w * sharp), height: Math.round(h * sharp) };
    if (canvas.width !== size.width || canvas.height !== size.height) Object.assign(canvas, size);
    ctx.setTransform(sharp, 0, 0, sharp, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.globalAlpha = 1;
    draw(ctx, w, h);
  };
  new ResizeObserver(paint).observe(canvas);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    paint();
  }).observe(canvas);
  return paint;
}

function whenSeen(element, start) {
  const seen = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) return;
      seen.disconnect();
      start();
    },
    { threshold: 0.35 },
  );
  seen.observe(element);
}

function dot(ctx, x, y, r, color, alpha = 1) {
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 7);
  ctx.fill();
}

/* Opening: every byte a square */

const goal = data.squares.findIndex(([id]) => id === data.start);
let opening;

function squeeze(step) {
  const [id, columns, rows, rest] = data.squares[step];
  const { group, bytes, right, recipe } = models[id];
  const x = n => `${(n / data.squares[0][1]) * 100}%`;
  const y = n => `${(n / data.squares[0][2]) * 100}%`;
  const bottom = y(rows + (rest > 0));
  $("square").className = group;
  $("square").style.clipPath =
    `polygon(0 0, ${x(columns)} 0, ${x(columns)} ${y(rows)}, ${x(rest)} ${y(rows)}, ${x(rest)} ${bottom}, 0 ${bottom})`;
  $("square-bytes").textContent = `${number(bytes)} bytes`;
  $("square-right").textContent = `${number(right, 2)}% right`;
  const neurons = recipe[0].replace("-", ", ").replace("-", " and ");
  $("square-what").textContent =
    recipe[0] === "none" ? "No hidden layers left: one step too far" : `${neurons} neurons, ${recipe[1]} bits per weight`;
  $("squeeze").value = step;
  $("squeeze").setAttribute("aria-valuetext", `${number(bytes)} bytes, ${number(right, 2)}% right`);
}

squeeze(calm.matches ? goal : 0);
if (!calm.matches) {
  whenSeen($("square"), () => {
    opening ??= setInterval(() => {
      squeeze(Number($("squeeze").value) + 1);
      if (Number($("squeeze").value) === goal) clearInterval(opening);
    }, 700);
  });
}
for (const event of ["pointerdown", "keydown", "input"]) {
  $("squeeze").addEventListener(event, () => {
    clearInterval(opening);
    opening = 0;
  });
}
$("squeeze").addEventListener("input", () => squeeze(Number($("squeeze").value)));

/* The 525-byte network: whole numbers in, five probabilities out. src/demo.py does the same in Python. */

function think(inputs) {
  const { layers, input_fraction_bits, relu_fraction_bits } = data.network;
  const one = 2 ** relu_fraction_bits;
  const values = [inputs.map(v => v / 2 ** input_fraction_bits)];
  const signals = []; // how much each connection carries, 1 for the strongest in its layer
  layers.forEach((layer, l) => {
    const parts = layer.weights.map((row, o) => row.map((w, i) => (w * values[l][i]) / 2 ** layer.weight_fraction_bits[o]));
    const most = Math.max(...parts.flat().map(Math.abs));
    signals.push(parts.map(row => row.map(v => Math.abs(v) / most)));
    values.push(
      parts.map((row, o) => {
        const sum = row.reduce((a, b) => a + b) + layer.biases[o] / 2 ** layer.bias_fraction_bits;
        return l < layers.length - 1 ? within(Math.floor(sum * one + 0.5), 0, 255) / one : sum;
      }),
    );
  });
  const scores = values.pop();
  const powers = scores.map(v => Math.exp(v - Math.max(...scores)));
  const chances = powers.map(v => v / powers.reduce((a, b) => a + b));
  return { values, signals, chances };
}

const real = ([, mean, spread], input) => (input / 2 ** data.network.input_fraction_bits) * spread + mean;
const whole = ([, mean, spread], value) => Math.floor(((value - mean) / spread) * 2 ** data.network.input_fraction_bits + 0.5);

function say(id, ...answers) {
  all("li", $(id)).forEach((row, c) => {
    all("i", row).forEach((bar, n) => (bar.style.transform = `scaleX(${answers[n]?.[c] ?? 0})`));
    row.lastElementChild.textContent = answers.length ? percent(answers[0][c]) : "";
    row.classList.toggle("top", answers.length > 0 && c === peak(answers[0]));
  });
}

/* Guess a jet */

const guesses = all(".guess");
const deck = shuffled(data.jets.types.length);
const score = { you: 0, small: 0, large: 0, jets: 0 };
let turn = 0;
let thought = null;
let progress = 0; // columns of the network that the signal has passed

const paintMind = board("mind", (ctx, w, h) => {
  const shape = [16, 16, 8, 8, 5];
  const x = l => 5 + ((w - 10) * l) / 4;
  const y = (l, i) => ((i + 0.5) * h) / shape[l];
  for (let l = 0; l < 4; l++) {
    const reach = within(progress - l, 0, 1);
    for (let o = 0; o < shape[l + 1]; o++) {
      for (let i = 0; i < shape[l]; i++) {
        ctx.beginPath();
        ctx.moveTo(x(l), y(l, i));
        ctx.lineTo(x(l + 1), y(l + 1, o));
        ctx.globalAlpha = Math.min(0.07, w / 3300); // fainter where the lines are closer together
        ctx.strokeStyle = "#000";
        ctx.lineWidth = 1;
        ctx.stroke();
        const signal = thought && reach ? thought.signals[l][o][i] : 0;
        if (signal < 0.03) continue;
        ctx.beginPath();
        ctx.moveTo(x(l), y(l, i));
        ctx.lineTo(mix(x(l), x(l + 1), reach), mix(y(l, i), y(l + 1, o), reach));
        ctx.globalAlpha = signal ** 1.2;
        ctx.strokeStyle = COLOR.qt;
        ctx.lineWidth = 0.75 + 1.75 * signal;
        ctx.stroke();
      }
    }
  }
  shape.forEach((n, l) => {
    const values = l === 4 ? thought?.chances : thought?.values[l].map(Math.abs);
    const most = values && Math.max(...values);
    for (let i = 0; i < n; i++) {
      dot(ctx, x(l), y(l, i), 4.5, "#c4c4c4");
      dot(ctx, x(l), y(l, i), 3.5, "#fff");
      if (values && progress >= l) dot(ctx, x(l), y(l, i), 4.5, COLOR.qt, most && values[i] / most);
    }
  });
});

function deal() {
  cancelAnimationFrame(frames.mind);
  const inputs = data.jets.inputs[deck[turn]];
  const mass = real(data.scale.mass, inputs[data.scale.mass[0]]);
  const count = real(data.scale.count, inputs[data.scale.count[0]]);
  $("jet-mass").textContent = `${number(mass, mass < 10 ? 1 : 0)} GeV`;
  $("jet-count").textContent = number(count);
  for (const row of guesses) {
    const [first, second] = all(".here", row);
    first.style.transform = `translateX(${Math.min(mass / 2, 109.6)}px)`;
    second.style.transform = `translateX(${Math.min(count / 4, 32.9)}px)`;
    row.className = "guess";
    row.querySelector("small").textContent = "";
  }
  thought = null;
  progress = 0;
  paintMind();
  say("say");
  $("verdict").textContent = "Pick the type you think it is.";
}

function guess(yours) {
  if (thought) return;
  const jet = deck[turn];
  const truth = TYPES.indexOf(data.jets.types[jet]);
  const large = data.jets.large[jet];
  thought = think(data.jets.inputs[jet]);
  guesses[yours].classList.add("yours");
  guesses[yours].querySelector("small").textContent = "your guess";
  bring(document.querySelector(".foot"));
  const show = t => {
    progress = t * 4;
    paintMind();
  };
  run("mind", score.jets < 2 ? 1500 : 800, show, () => {
    const small = peak(thought.chances);
    score.jets += 1;
    score.you += yours === truth;
    score.small += small === truth;
    score.large += peak(large) === truth;
    for (const who of ["you", "small", "large"]) $(`score-${who}`).textContent = `${score[who]} of ${score.jets}`;
    guesses[truth].classList.add("truth");
    guesses[truth].querySelector("small").textContent = yours === truth ? "you got it" : "it was this";
    say("say", thought.chances, large);
    $("verdict").textContent =
      `${yours === truth ? `Right, it was a ${NAME[truth]} jet.` : `It was a ${NAME[truth]} jet, not a ${NAME[yours]}.`} ` +
      `The small network says ${NAME[small]}, ${percent(thought.chances[small])} sure${small === truth ? "." : ", and is wrong."}` +
      (peak(large) === small ? "" : ` The large one says ${NAME[peak(large)]}.`);
  });
}

guesses.forEach((row, c) =>
  row.addEventListener("click", event => {
    guess(c);
    if (event.detail === 0) $("next").focus(); // chosen with the keyboard
  }),
);
$("next").addEventListener("click", event => {
  turn = (turn + 1) % deck.length;
  deal();
  bring(document.querySelector(".rows"));
  if (event.detail === 0) guesses[0].focus();
});

/* Change one number of a typical W jet */

function turnDial() {
  const inputs = [...data.typical];
  for (const id of ["mass", "count"]) {
    inputs[data.scale[id][0]] = whole(data.scale[id], Number($(id).value));
    $(`${id}-value`).textContent = number(Number($(id).value), id === "mass" ? 1 : 0);
  }
  const { chances } = think(inputs);
  const answer = `It says ${NAME[peak(chances)]}, ${percent(Math.max(...chances))} sure.`;
  $("now").textContent = answer;
  for (const id of ["mass", "count"]) $(id).setAttribute("aria-valuetext", `${$(id).value}. ${answer}`);
  say("say-dials", chances);
}
for (const id of ["mass", "count"]) $(id).addEventListener("input", turnDial);

/* One network is chosen for the rest of the page */

let chosen = data.start;
const RECIPE = ["neurons", "bits", "removed"];
const PART = ["the neurons", "the bits", "the removed weights"];
const NETWORK = { shown: data.start, before: data.start, blend: 1 };

function choose(id) {
  chosen = id;
  showLab();
  showTypes();
  showTrust();
}

/* Three ways to make it smaller */

const shape = m => (m.recipe[0] === "none" ? [16, 5] : [16, ...m.recipe[0].split("-").map(Number), 5]);

// One network. fold moves its neurons towards the places they have in the other one if that has fewer.
function drawWires(ctx, w, h, id, otherId, fold, alpha) {
  const m = models[id];
  const sizes = shape(m);
  const other = shape(models[otherId]);
  const mask = data.kept[id] && atob(data.kept[id]);
  const x = l => 8 + ((w - 16) * l) / (sizes.length - 1);
  const y = (l, i) => {
    const n = sizes[l];
    const own = (i + 0.5) / n;
    if (sizes.length !== other.length || other[l] >= n) return own * h;
    return mix(own, (Math.floor((i * other[l]) / n) + 0.5) / other[l], fold) * h;
  };
  const lines = sizes.slice(1).reduce((sum, n, l) => sum + n * sizes[l], 0);
  ctx.strokeStyle = COLOR[m.group];
  ctx.lineWidth = { 32: 1.3, 6: 0.65, 4: 0.5 }[m.recipe[1]] ?? 0.8;
  ctx.globalAlpha = Math.min(0.7, 6.5 / Math.sqrt(lines)) * alpha;
  let start = 0;
  for (let l = 0; l < sizes.length - 1; l++) {
    for (let i = 0; i < sizes[l]; i++) {
      ctx.beginPath();
      for (let o = 0; o < sizes[l + 1]; o++) {
        const n = start + o * sizes[l] + i;
        if (mask && !((mask.charCodeAt(n >> 3) >> (7 - (n & 7))) & 1)) continue;
        ctx.moveTo(x(l), y(l, i));
        ctx.lineTo(x(l + 1), y(l + 1, o));
      }
      ctx.stroke(); // once per neuron, so that its lines do not darken each other
    }
    start += sizes[l] * sizes[l + 1];
  }
  sizes.forEach((n, l) => {
    for (let i = 0; i < n; i++) dot(ctx, x(l), y(l, i), within((h / n) * 0.32, 1.4, 4), "#171717", alpha);
  });
}

const paintWires = board("wires", (ctx, w, h) => {
  const { shown, before, blend } = NETWORK;
  if (blend < 1) drawWires(ctx, w, h, before, shown, blend, 1 - blend);
  drawWires(ctx, w, h, shown, before, 1 - blend, blend);
});

$("weights").innerHTML =
  `<rect class="levels-8" y="-2" width="16" height="4"/>` +
  [6, 4].map(bits => {
    const step = 4 / 2 ** bits;
    return `<path class="levels-${bits}" d="${Array.from({ length: 2 ** bits }, (_, i) => `M0 ${2 - i * step}h16`).join("")}"/>`;
  }).join("") +
  `<path class="zero" d="M0 0h16"/>` +
  Array.from({ length: 16 }, (_, i) => `<rect class="weight" x="${i + 0.2}" width="0.6" height="1"/>`).join("");

function explainWeights(m, weights) {
  const zeros = weights.filter(v => v === 0).length;
  const [neurons, bits, removed] = m.recipe;
  if (neurons === "none") return "Without hidden layers there is no neuron in between. These 16 weights lead straight to the answer W.";
  if (removed !== "0") return `Each bar is a weight. ${zeros} of these 16 are gone. The others keep their 32 bits.`;
  if (bits === "32") return "Each bar is a weight. With 32 bits it can take almost any value.";
  if (bits === "late") return "Each bar is a weight, rounded to 8 bits after training. The network never got to adjust.";
  const values = `Each bar is a weight. With ${bits} bits it can take ${2 ** bits} values,`;
  if (bits === "8") return `${values} so close together that they fill the grey area.`;
  return `${values} the grey lines.${zeros ? ` ${zeros} of these 16 became zero.` : ""}`;
}

function showLab() {
  const m = models[chosen];
  RECIPE.forEach((part, p) => {
    for (const input of all("input", $(part))) {
      input.checked = input.value === m.recipe[p];
      const wish = m.recipe.map((value, q) => (q === p ? input.value : value)).join();
      input.parentNode.classList.toggle("far", !Object.values(models).some(other => other.recipe.join() === wish));
    }
  });

  if (NETWORK.shown !== chosen) {
    NETWORK.before = NETWORK.shown;
    NETWORK.shown = chosen;
    run("wires", 600, t => {
      NETWORK.blend = travel(t);
      paintWires();
    });
  }

  $("lab-bytes").textContent = `${number(m.bytes)} bytes`;
  $("lab-right").textContent = `${number(m.right, 2)}% right`;
  const times = best.bytes / m.bytes;
  $("lab-cost").textContent =
    m === best
      ? "The most accurate network. All others are measured against it."
      : `${number(times, times < 10 ? 1 : 0)}× smaller than the most accurate one, for ${number(m.cost, 2)} points of accuracy.`;

  const { weights } = data.neuron[chosen];
  const reach = m.recipe[0] === "none" ? 10 : 2;
  $("weights").setAttribute("class", `${m.group} bits-${m.recipe[0] === "none" ? "" : m.recipe[1]}`);
  all(".weight", $("weights")).forEach((bar, i) => {
    const height = weights[i] && Math.max(0.035, (Math.abs(weights[i]) * 2) / reach); // the smallest still shows
    bar.style.transform = `scaleY(${-Math.sign(weights[i]) * height})`;
  });
  $("weight-top").textContent = `+${reach}`;
  $("weight-low").textContent = `−${reach}`;
  $("weights-note").textContent = explainWeights(m, weights);

  for (const mark of all(".pt")) mark.classList.toggle("on", mark.dataset.m === chosen);
  const here = document.querySelector(".pt.on .dot");
  $("spot").classList.toggle("off", !here);
  if (here) $("spot").style.translate = `${parseFloat(here.getAttribute("cx"))}cqw ${parseFloat(here.getAttribute("cy"))}cqh`;
}

RECIPE.forEach((part, p) =>
  $(part).addEventListener("change", event => {
    const now = models[chosen];
    const kept = m => m.recipe.filter((value, q) => q !== p && value === now.recipe[q]).length;
    const away = m => Math.abs(Math.log(m.bytes / now.bytes));
    const [id, m] = Object.entries(models)
      .filter(([, other]) => other.recipe[p] === event.target.value)
      .sort(([, a], [, b]) => kept(b) - kept(a) || away(a) - away(b))[0];
    const moved = PART.filter((_, q) => q !== p && m.recipe[q] !== now.recipe[q]);
    $("snap").textContent = moved.length ? `That mix was not built, so ${moved.join(" and ")} changed too.` : "";
    choose(id);
  }),
);

/* The chart: two networks share one size and nearly overlap, so take the closest dot, not the one on top. */

const plot = document.querySelector(".plot");
const tip = plot.querySelector(".tip");

function nearest(event) {
  let found = null;
  let limit = 32;
  for (const mark of all(".pt", plot)) {
    const box = mark.querySelector(".dot").getBoundingClientRect();
    const x = box.x + box.width / 2;
    const y = box.y + box.height / 2;
    const distance = Math.hypot(x - event.clientX, y - event.clientY);
    if (distance < limit) {
      limit = distance;
      found = { id: mark.dataset.m, x, y };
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
  const m = models[hit.id];
  tip.innerHTML = `<b>${number(m.right, 2)}%</b> ${m.name}<br>${number(m.bytes)} bytes`;
  const box = plot.getBoundingClientRect();
  const half = tip.offsetWidth / 2;
  tip.style.left = `${within(hit.x - box.x, half, box.width - half)}px`;
  tip.style.top = `${hit.y - box.y}px`;
}

plot.addEventListener("pointermove", hover);
plot.addEventListener("pointerleave", hover);
plot.addEventListener("click", event => {
  const hit = nearest(event);
  if (!hit) return;
  $("snap").textContent = "";
  choose(hit.id);
});

/* Who pays: 1,000 jets of one type sorted by the label they get, ten squares for each percent */

const jets = Array.from({ length: 1000 }, () => ({ at: [0, 0, 0] })); // at: column, lane, place in the column
let type = null; // the type the squares stand for at the moment
let labels = []; // the squares under each label
let typesSeen = false;

const paintFlow = board("flow", (ctx, w, h) => {
  if (type === null) return;
  const lane = h / 5;
  const cell = Math.min(w / 100, (lane - 10) / 10);
  const pad = (lane - cell * 10) / 2;
  for (const { at, label } of jets) {
    ctx.fillStyle = label === type ? "#c4c4c4" : BAD;
    ctx.fillRect(at[0] * cell, at[1] * lane + pad + at[2] * cell, cell * 0.8, cell * 0.8);
  }
  ctx.fillStyle = "#171717";
  best.labels[type].forEach((n, l) => ctx.fillRect((n / 10) * cell - 1, l * lane + pad - 3, 2, cell * 10 + 6));
});

function showTypes() {
  for (const select of all(".model")) select.value = chosen;
  const m = models[chosen];
  const c = TYPES.indexOf(document.querySelector("#type input:checked").value);
  const right = m.labels[c][c];
  const more = right - best.labels[c][c];
  const wrong = peak(m.labels[c].map((n, l) => (l === c ? 0 : n)));
  const change = more > 0 ? `${more} more than` : more < 0 ? `${-more} fewer than` : "as many as";
  $("flow-title").textContent = `1,000 ${NAME[c]} jets, and the label they get`;
  all("li", $("flow-counts")).forEach((item, l) => {
    item.textContent = number(m.labels[c][l]);
    item.className = l === c ? "right" : "";
  });
  $("flow-note").textContent =
    `${right} get the right label${m === best ? "" : `, ${change} with the largest network (dark marks)`}. ` +
    `The most common mistake is ${NAME[wrong]}.`;
  $("alarm-title").textContent = `10,000 other jets, and those that pass as ${NAME[c]}`;
  $("alarm-note").textContent =
    `${m.alarms[c]} slip through${m === best ? "" : `, against ${best.alarms[c]} with the largest network`}. ` +
    `The bar is set so that half of the real ${NAME[c]} jets get in.`;
  if (!typesSeen) return;
  sortJets(c, m.labels[c]);
  showAlarms(m.alarms[c]);
}

function sortJets(c, counts) {
  const place = l => labels[l].forEach((jet, n) => Object.assign(jet, { label: l, to: [Math.floor(n / 10), l, n % 10] }));
  const fresh = c !== type;
  if (fresh) {
    // A new type starts out sorted without a mistake
    type = c;
    labels = counts.map((_, l) => (l === c ? [...jets] : []));
    place(c);
    for (const jet of jets) jet.at = jet.to;
  }
  const moving = labels.flatMap((group, l) => group.splice(counts[l]));
  labels.forEach((group, l) => group.push(...moving.splice(0, counts[l] - group.length)));
  labels.forEach((_, l) => place(l));
  const going = jets.filter(jet => jet.at.join() !== jet.to.join());
  going.forEach((jet, n) => Object.assign(jet, { from: jet.at, wait: (n / going.length) * 0.5 }));
  run("flow", fresh ? 1200 : 700, t => {
    for (const jet of going) {
      const own = travel(within((t - jet.wait) / 0.5, 0, 1));
      jet.at = jet.from.map((v, i) => mix(v, jet.to[i], own));
    }
    paintFlow();
  });
}

const cells = shuffled(10000);
const alarm = { from: 0, to: 0, t: 1 };

const paintAlarms = board("alarms", (ctx, w) => {
  const cell = w / 100;
  ctx.fillStyle = "#e4e4e4";
  ctx.fillRect(0, 0, w, w);
  ctx.fillStyle = "#fff";
  for (let i = 0.72; i < 100; i++) {
    ctx.fillRect(i * cell, 0, cell * 0.28, w);
    ctx.fillRect(0, i * cell, w, cell * 0.28);
  }
  const stay = Math.min(alarm.from, alarm.to);
  cells.slice(0, Math.max(alarm.from, alarm.to)).forEach((i, n) => {
    const size = n < stay ? 1 : alarm.to > alarm.from ? alarm.t : 1 - alarm.t;
    dot(ctx, ((i % 100) + 0.36) * cell, (Math.floor(i / 100) + 0.36) * cell, Math.max(2.2, cell * 0.95) * mix(0.5, 1, size), BAD, size);
  });
});

function showAlarms(n) {
  alarm.from = alarm.to;
  alarm.to = n;
  run("alarms", 400, t => {
    alarm.t = 1 - (1 - t) ** 3;
    paintAlarms();
  });
}

$("type").addEventListener("change", showTypes);
whenSeen($("flow"), () => {
  typesSeen = true;
  showTypes();
});

/* Does it know: what it claims against what is right */

const edge = i => Math.round(((i + 4) * 100) / 15);
const gap = ([claimed, right]) => claimed - right;
let lines = [];

$("gaps").innerHTML =
  `<rect class="band" y="-1" width="1" height="2"/><path class="zero" d="M0 0h11"/>` +
  data.seeds.map(() => `<path class="line"/>`).join("") +
  `<path class="end"/>`;

function showTrust() {
  const m = models[chosen];
  const inputs = all("#seed input");
  for (const input of inputs) input.disabled = Number(input.value) >= m.bins.length;
  if (inputs.find(input => input.checked).disabled) inputs[0].checked = true;
  const seed = Number(inputs.find(input => input.checked).value);
  const i = Number($("confidence").value);
  const [claimed, right] = m.bins[seed][i];

  $("confidence-value").textContent = `${edge(i)}–${edge(i + 1)}%`;
  $("hundred").className = `hundred ${m.group}`;
  all("i", $("hundred")).forEach((square, n) => square.classList.toggle("lit", n < Math.round(right)));
  $("claim").style.translate = `${claimed}cqw`;
  const off = claimed - right;
  const verdict = Math.abs(off) < 1 ? "That fits." : `It is too ${off > 0 ? "sure" : "modest"} here.`;
  $("claims-note").textContent = `Of 100 such jets it expects to get ${number(claimed)} right (the mark). It gets ${number(right)}. ${verdict}`;
  $("confidence").setAttribute("aria-valuetext", `${edge(i)} to ${edge(i + 1)}%. ${$("claims-note").textContent}`);

  const reach = m.bins.length === 1 ? 20 : 5;
  $("gap-top").textContent = `+${reach}`;
  $("gap-low").textContent = `−${reach}`;
  const goalLines = data.seeds.map((_, s) => (m.bins[s] ?? m.bins[0]).map(bin => -gap(bin) / reach));
  const from = lines.length ? lines : goalLines;
  const marks = all(".line", $("gaps"));
  marks.forEach((line, s) => line.classList.toggle("on", s === seed));
  $("gaps").setAttribute("class", m.group);
  $("gaps").querySelector(".band").style.transform = `translateX(${i}px)`;
  run("gaps", 350, t => {
    lines = goalLines.map((line, s) => line.map((v, n) => mix(from[s][n], v, travel(t))));
    marks.forEach((line, s) => line.setAttribute("d", `M${lines[s].map((v, n) => `${n + 0.5} ${v}`).join("L")}`));
    $("gaps").querySelector(".end").setAttribute("d", `M${i + 0.5} ${lines[seed][i]}h0`);
  });
  $("gaps-note").textContent =
    (m.bins.length === 1 ? "Above zero it claims too much. This one was trained once. " : "Above zero it claims too much. Each line is one seed. ") +
    `On average this network is off by ${number(m.ece, 2)} points` +
    (m === best ? "." : `, the largest one by ${number(best.ece, 2)}.`);
}

$("seed").addEventListener("change", showTrust);
$("confidence").addEventListener("input", showTrust);

/* Speed: a race in slow motion */

const lanes = all("#lanes li");

function race() {
  const load = document.querySelector("#load input:checked").value;
  const longest = Math.max(...data.timing.map(t => t[load]));
  const slow = load === "one" ? 100000 : 8000;
  $("race-note").textContent =
    `Time for one call, slowed down ${number(slow)} times. Shorter is faster.` +
    (load === "one" ? " The dark part is what one jet costs when 1,024 go in together." : "");
  lanes.forEach((lane, n) => {
    const { [load]: time, shared } = data.timing[n];
    const [bar, dark] = all("i", lane);
    const result = lane.lastElementChild;
    bar.style.width = `${(time / longest) * 100}%`;
    dark.style.width = load === "one" ? `${(shared / longest) * 100}%` : 0;
    result.textContent = "";
    const finish = () => (result.textContent = `${number(time, time < 100 ? 1 : 0)} µs`);
    for (const old of lane.getAnimations({ subtree: true })) old.cancel();
    if (calm.matches) return finish();
    bar.animate({ transform: ["scaleX(0)", "scaleX(1)"] }, (time * slow) / 1000).onfinish = finish;
    dark.animate({ transform: ["scaleX(0)", "scaleX(1)"] }, (shared * slow) / 1000);
  });
}

$("load").addEventListener("change", race);
$("again").addEventListener("click", race);
whenSeen($("lanes"), race);

/* Choices outside the figures */

for (const select of all(".model")) select.addEventListener("change", () => choose(select.value));
for (const button of all(".set")) {
  button.addEventListener("click", () => {
    if (button.dataset.type) document.querySelector(`#type [value="${button.dataset.type}"]`).checked = true;
    $("snap").textContent = "";
    choose(button.dataset.model);
    bring(document.querySelector(button.dataset.show) ?? button.closest("section").querySelector("figure"));
  });
}

deal();
turnDial();
showLab();
showTypes();
showTrust();
