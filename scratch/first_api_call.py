import os
import anthropic

client = anthropic.Anthropic()

MODEL = os.environ.get("LLM_MODEL", "claude-haiku-5-5")

response = client.messages.create(
    model=MODEL,
    max_tokens=256,
messages=[{"role": "user", "content" : "What is a neural network in one scentence?"}]
)

print(response.content[0].text)