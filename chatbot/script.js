// Wait for DOM to be fully loaded before accessing elements
document.addEventListener('DOMContentLoaded', function() {
    const chatBody = document.getElementById("chat-body");
    const userInput = document.getElementById("user-input");
    const sendBtn = document.getElementById("send-btn");
    const chatbotType = document.getElementById("chatbot-type");

    // Check if all required elements exist
    if (!chatBody || !userInput || !sendBtn || !chatbotType) {
        console.error("One or more required elements not found:", {
            chatBody: !!chatBody,
            userInput: !!userInput,
            sendBtn: !!sendBtn,
            chatbotType: !!chatbotType
        });
        return;
    }

    // Add welcome message
    appendMessage("Hello! I'm your sentiment analysis chatbot. Send me a message to analyze!", "bot");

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

        const typingId = appendTypingIndicator();

        try {
            const response = await fetch("/api/chat", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({ message: text, model }),
            });

            removeTypingIndicator(typingId);

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();

            // Handle different response formats
            if (typeof data.reply === 'string') {
                try {
                    // Try to parse if it's a JSON string
                    const parsed = JSON.parse(data.reply);
                    appendFormattedResults(parsed);
                } catch {
                    // If not JSON, just display as text
                    appendMessage(data.reply, "bot");
                }
            } else if (Array.isArray(data.reply)) {
                appendFormattedResults(data.reply);
            } else if (typeof data.reply === 'object') {
                appendFormattedResults([data.reply]);
            } else {
                appendMessage("No response from server.", "bot");
            }
        } catch (error) {
            removeTypingIndicator(typingId);
            console.error("Error:", error);
            appendMessage(`Error: ${error.message}. Make sure the backend is running.`, "bot error-message");
        }
    }

    function appendMessage(message, sender, additionalClass = "") {
        const msgDiv = document.createElement("div");
        msgDiv.classList.add("message", sender);
        if (additionalClass) {
            msgDiv.classList.add(additionalClass);
        }

        msgDiv.textContent = message;
        chatBody.appendChild(msgDiv);
        chatBody.scrollTop = chatBody.scrollHeight;
    }

    function appendFormattedResults(results) {
        const msgDiv = document.createElement("div");
        msgDiv.classList.add("message", "bot");

        if (!Array.isArray(results) || results.length === 0) {
            msgDiv.textContent = "No sentiment detected.";
            chatBody.appendChild(msgDiv);
            return;
        }

        let html = '<div style="margin-bottom: 10px; font-weight: 500;">Sentiment Analysis Results ('+ chatbotType.value +'):</div>';
        results.forEach((item, index) => {
            const sentimentClass = item.sentiment === 'positive' ? 'sentiment-positive' :
                                   item.sentiment === 'negative' ? 'sentiment-negative' : 'sentiment-neutral';

            const confidence = (item.confidence * 100).toFixed(1);

            html += `
                <div class="sentiment-result ${sentimentClass}">
                    <div style="font-weight: 500; margin-bottom: 4px;">
                        Aspect: ${item.aspect}
                    </div>
                    <div style="font-size: 13px; color: #6b7280;">
                        Sentiment: <span style="text-transform: capitalize; font-weight: 500;">${item.sentiment}</span> | 
                        Confidence: <span style="font-weight: 500;">${confidence}%</span>
                    </div>
                </div>
            `;
        });

        msgDiv.innerHTML = html;
        chatBody.appendChild(msgDiv);
        chatBody.scrollTop = chatBody.scrollHeight;
    }

    function appendTypingIndicator() {
        const msgDiv = document.createElement("div");
        msgDiv.classList.add("message", "bot");
        const typingDiv = document.createElement("div");
        typingDiv.classList.add("typing-indicator");
        typingDiv.innerHTML = '<span></span><span></span><span></span>';
        msgDiv.appendChild(typingDiv);

        const id = 'typing-' + Date.now();
        msgDiv.id = id;
        chatBody.appendChild(msgDiv);
        chatBody.scrollTop = chatBody.scrollHeight;
        return id;
    }

    function removeTypingIndicator(id) {
        const typingMsg = document.getElementById(id);
        if (typingMsg) typingMsg.remove();
    }
});