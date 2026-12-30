const TOKENS = 300;
const ENGINES = [
  { name: "My engine", format: "INT8", rate: 285.1, mine: true },
  { name: "llama.cpp", format: "Q8_0", rate: 198.4 },
  { name: "My engine", format: "FP32", rate: 130.4, mine: true },
  { name: "Hugging Face", format: "FP16", rate: 72.2 },
];
const STEPS = [
  { name: "PyTorch with a KV cache", why: "The starting point, in FP32", rate: 53.8 },
  { name: "CUDA graph", why: "Each token is one replay instead of about 1,100 launches", rate: 108.8 },
  { name: "INT8 weights and my kernel", why: "4x fewer bytes to read, and now it shows", rate: 161.5 },
  { name: "INT8 output layer", why: "The largest matrix in the model", rate: 195.7 },
  { name: "Merged and fused kernels", why: "Small operations were taking 46% of each step", rate: 293.4 },
];

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

class Lane {
  constructor({ name, format, rate, mine }) {
    this.rate = rate;
    this.shown = 0;
    this.root = el("article", mine ? "lane mine" : "lane");
    const title = el("h3", "", name);
    const tokens = el("div", "tokens");
    tokens.setAttribute("aria-hidden", "true");
    let seed = 7;
    this.blocks = Array.from({ length: TOKENS }, () => {
      const block = el("i");
      seed = seed * 16807 % 2147483647;
      block.style.width = `${5 + seed % 17}px`;
      return block;
    });
    tokens.append(...this.blocks);
    this.time = el("p", "time");
    this.root.append(title, el("span", "format", format), tokens, this.time, el("p", "rate", `${Math.round(rate)} tokens per second`));
  }

  get duration() {
    return TOKENS / this.rate;
  }

  draw(seconds) {
    const count = Math.min(TOKENS, Math.floor(seconds * this.rate));
    if (count < this.shown) this.blocks.forEach(b => b.classList.remove("on"));
    for (let i = count < this.shown ? 0 : this.shown; i < count; i++) this.blocks[i].classList.add("on");
    this.shown = count;
    this.time.textContent = `${Math.min(seconds, this.duration).toFixed(2)} s`;
  }
}

class Race {
  constructor(root, engines) {
    this.lanes = engines.map(e => new Lane(e));
    this.length = Math.max(...this.lanes.map(l => l.duration));
    root.append(...this.lanes.map(l => l.root));
  }

  draw(seconds) {
    this.lanes.forEach(l => l.draw(seconds));
  }

  run() {
    cancelAnimationFrame(this.frame);
    const start = performance.now();
    const tick = now => {
      const seconds = Math.max(0, now - start) / 1000;
      this.draw(seconds);
      if (seconds < this.length) this.frame = requestAnimationFrame(tick);
    };
    this.draw(0);
    this.frame = requestAnimationFrame(tick);
  }
}

const race = new Race(document.getElementById("race"), ENGINES);
if (matchMedia("(prefers-reduced-motion: reduce)").matches) race.draw(race.length + 1);
else race.run();
document.getElementById("replay").addEventListener("click", () => race.run());

const fastest = Math.max(...STEPS.map(s => s.rate));
document.getElementById("steps").append(...STEPS.map(({ name, why, rate }) => {
  const row = el("li");
  const label = el("div");
  label.append(el("strong", "", name), el("span", "", why));
  const bar = el("div", "bar", `${rate} tok/s`);
  bar.style.setProperty("--share", rate / fastest);
  row.append(label, bar);
  return row;
}));
