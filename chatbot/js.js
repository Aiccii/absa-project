const chatBody = document.getElementById("chat-body");
    const userInput = document.getElementById("user-input");
    const sendBtn = document.getElementById("send-btn");
    const chatbotType = document.getElementById("chatbot-type");

    sendBtn.addEventListener("click", sendMessage);
    userInput.addEventListener("keypress", (e) => {
      if (e.key === "Enter") sendMessage();
    });

    async function sendMessage() {
      const text = userInput.value.trim();
      if (!text) return;

      const model = chatbotType.value;
      appendMessage(text, "user");
      userInput.value = "";

      appendMessage("Typing...", "bot", true);

      try {
        const response = await fetch("http://127.0.0.1:8000/api/chat", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ message: text, model }),
        });

        const data = await response.json();
        removeTypingIndicator();
        appendMessage(data.reply || "No response from server.", "bot");
      } catch (error) {
        removeTypingIndicator();
        appendMessage("Error: Unable to reach the API.", "bot");
      }
    }

    function appendMessage(message, sender, isTyping = false) {
      const msgDiv = document.createElement("div");
      msgDiv.classList.add("message", sender);
      msgDiv.textContent = message;
      if (isTyping) msgDiv.id = "typing-msg";
      chatBody.appendChild(msgDiv);
      chatBody.scrollTop = chatBody.scrollHeight;
    }

    function removeTypingIndicator() {
      const typingMsg = document.getElementById("typing-msg");
      if (typingMsg) typingMsg.remove();
    }