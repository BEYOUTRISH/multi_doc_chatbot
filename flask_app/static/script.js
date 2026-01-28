async function upload() {
  alert("Upload button clicked"); // 🔥 DEBUG LINE

  const filesInput = document.getElementById("files");
  const modelSelect = document.getElementById("model");

  if (!filesInput.files.length) {
    alert("Please select a file first");
    return;
  }

  const data = new FormData();
  for (let f of filesInput.files) {
    data.append("files", f);
  }
  data.append("model", modelSelect.value);

  const res = await fetch("/upload", {
    method: "POST",
    body: data
  });

  const result = await res.json();

  if (result.error) {
    alert("❌ " + result.error);
  } else {
    alert(`✅ Uploaded!\nChunks: ${result.chunks}`);
  }
}



async function send() {
  const msgInput = document.getElementById("msg");
  const msg = msgInput.value.trim();
  if (!msg) return;

  msgInput.value = "";

  const chat = document.getElementById("chat");

  chat.innerHTML += `<p class="user"><b>You:</b> ${msg}</p>`;
  const botPara = document.createElement("p");
  botPara.className = "bot";
  botPara.innerHTML = "<b>Bot:</b> ";
  chat.appendChild(botPara);

  chat.scrollTop = chat.scrollHeight;

  const res = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: msg })
  });

  const reader = res.body.getReader();
  const decoder = new TextDecoder();

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    const chunk = decoder.decode(value);
    const lines = chunk.split("\n\n");

    for (let line of lines) {
      if (line.startsWith("data:")) {
        botPara.innerHTML += line.replace("data:", "");
        chat.scrollTop = chat.scrollHeight;
      }
    }
  }
}

