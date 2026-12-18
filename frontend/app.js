const btn = document.getElementById("send");
const out = document.getElementById("output");
const status = document.getElementById("status");

// same origin when the server hosts this page at /ui, localhost when it is opened as a file
const API = location.protocol.startsWith("http") ? "" : "http://localhost:8000";

// live-update the slider value labels
const temp = document.getElementById("temperature");
const topP = document.getElementById("topP");
temp.addEventListener("input", () => document.getElementById("tempValue").textContent = temp.value);
topP.addEventListener("input", () => document.getElementById("topPValue").textContent = topP.value);

btn.addEventListener("click", send);

async function errorMessage(resp) {
  try {
    const { detail } = await resp.json();
    // validation errors come as a list, one entry per bad field
    if (Array.isArray(detail)) return detail.map(d => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
    return detail || resp.statusText;
  } catch {
    return resp.statusText;
  }
}

async function send() {
  const prompt = document.getElementById("prompt").value;
  const maxTokens = parseInt(document.getElementById("maxTokens").value);

  btn.disabled = true;
  out.textContent = "";
  status.textContent = "Generating...";

  const start = performance.now();
  let firstToken = null;

  try {
    const resp = await fetch(`${API}/generate/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: prompt,
        max_tokens: maxTokens,
        temperature: parseFloat(temp.value),
        top_p: parseFloat(topP.value),
      }),
    });
    if (!resp.ok) throw new Error(await errorMessage(resp));

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      firstToken ??= performance.now();
      // stream: true keeps a character split across two chunks from turning into �
      out.textContent += decoder.decode(value, { stream: true });
    }
    out.textContent += decoder.decode();

    const total = (performance.now() - start) / 1000;
    const ttft = firstToken === null ? "" : ` · first token ${((firstToken - start) / 1000).toFixed(2)}s`;
    status.textContent = `Done · ${total.toFixed(1)}s${ttft}`;
  } catch (err) {
    status.textContent = "Error: " + err.message;
  } finally {
    btn.disabled = false;
  }
}
