// same origin when the server hosts this page at /ui, localhost when it is opened as a file
const API = location.protocol.startsWith("http") ? "" : "http://localhost:8000";
const $ = id => document.getElementById(id);

class ChatClient {
  constructor(url) {
    this.url = url;
  }

  async *stream(body, signal) {
    const resp = await fetch(this.url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, stream: true }),
      signal,
    });
    if (!resp.ok) throw new Error(await this.reason(resp));

    const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) throw new Error("the server closed the connection early");
      buffer += value;
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const event of events) {
        const data = event.slice("data: ".length);
        if (data === "[DONE]") return;
        const { delta, finish_reason } = JSON.parse(data).choices[0];
        yield { text: delta.content || "", reason: finish_reason };
      }
    }
  }

  async reason(resp) {
    if (resp.status === 429) return "the server is full, try again in a moment";
    try {
      const { detail } = await resp.json();
      if (resp.status === 400) return `${detail}. Lower max tokens or start a new chat`;
      if (Array.isArray(detail)) return detail.map(d => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
      return detail || resp.statusText;
    } catch {
      return resp.statusText;
    }
  }
}

class ChatPage {
  constructor(client) {
    this.client = client;
    this.messages = [];
    this.running = null;
    for (const [input, label] of [["temperature", "tempValue"], ["topP", "topPValue"]]) {
      $(input).addEventListener("input", () => $(label).textContent = $(input).value);
    }
    $("form").addEventListener("submit", e => {
      e.preventDefault();
      if (this.running) this.running.abort();
      else this.send($("prompt").value.trim());
    });
    $("prompt").addEventListener("keydown", e => {
      if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
      e.preventDefault();
      if (!this.running) this.send($("prompt").value.trim());
    });
    $("reset").addEventListener("click", () => this.reset());
  }

  reset() {
    this.running?.abort();
    this.finish();
    this.messages = [];
    $("chat").replaceChildren();
    $("status").textContent = "";
    $("prompt").focus();
  }

  bubble(role, text = "") {
    const div = document.createElement("div");
    div.className = `message ${role}`;
    div.textContent = text;
    $("chat").append(div);
    return div;
  }

  async send(prompt) {
    if (!prompt) return;
    const messages = [...this.messages, { role: "user", content: prompt }];
    const question = this.bubble("user", prompt);
    const answer = this.bubble("assistant");
    const run = this.running = new AbortController();
    $("prompt").value = "";
    $("send").textContent = "Stop";
    $("status").textContent = "Generating...";

    const start = performance.now();
    let first = null;
    let reply = "";
    let ending = "";
    try {
      const settings = {
        messages,
        max_tokens: parseInt($("maxTokens").value) || parseInt($("maxTokens").defaultValue),
        temperature: parseFloat($("temperature").value),
        top_p: parseFloat($("topP").value),
      };
      for await (const { text, reason } of this.client.stream(settings, run.signal)) {
        if (text) first ??= performance.now();
        reply += text;
        answer.textContent = reply;
        if (reason === "length") ending = ", cut off at max tokens";
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        question.remove();
        answer.remove();
        if (this.running === run) {
          $("prompt").value = prompt;
          $("status").textContent = `Error: ${err.message}`;
          this.finish();
        }
        return;
      }
      ending = ", stopped";
    }
    if (this.running !== run) return;
    if (reply) this.messages = [...messages, { role: "assistant", content: reply }];
    else {
      question.remove();
      answer.remove();
    }
    const seconds = t => `${((t - start) / 1000).toFixed(2)}s`;
    $("status").textContent = `Done in ${seconds(performance.now())}${first ? `, first token ${seconds(first)}` : ""}${ending}`;
    this.finish();
  }

  finish() {
    this.running = null;
    $("send").textContent = "Send";
  }
}

new ChatPage(new ChatClient(`${API}/v1/chat/completions`));
