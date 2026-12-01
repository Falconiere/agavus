const promptBox = document.querySelector("#fluency-prompts");
const checkpoint = document.querySelector("#fluency-checkpoint");
const output = document.querySelector("#fluency-output");

async function run(promptId, name) {
  output.textContent = `Gerado pelo checkpoint ${name}: `;
  const response = await fetch("/api/fluency", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt_id: promptId }),
  });
  if (!response.ok || !response.body) throw new Error("Teste indisponível.");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    const lines = (pending + value).split("\n");
    pending = lines.pop();
    for (const line of lines) {
      const event = JSON.parse(line);
      if (typeof event.text === "string") output.textContent += event.text;
    }
  }
  if (output.textContent.endsWith(": ")) output.textContent += "[sem continuação]";
}

function addPrompt({ id, label }, name) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.onclick = async () => {
    button.disabled = true;
    try {
      await run(id, name);
    } catch {
      output.textContent = "Não foi possível executar este teste agora.";
    } finally {
      button.disabled = false;
    }
  };
  promptBox.append(button);
}

try {
  const response = await fetch("/api/model");
  if (!response.ok) throw new Error();
  const model = await response.json();
  checkpoint.textContent = `Checkpoint: ${model.name} (${model.parameters.toLocaleString("pt-BR")} parâmetros).`;
  for (const prompt of model.fluency_prompts || []) addPrompt(prompt, model.name);
} catch {
  checkpoint.textContent = "Checkpoint indisponível para o teste de português.";
}
