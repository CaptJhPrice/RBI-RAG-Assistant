import requests

payload = {
    "model": "mistral",
    "prompt": "What is e-mandate registration?",
    "stream": False
}

response = requests.post(
    "http://localhost:11434/api/generate",
    json=payload,
    timeout=120
)

print(response.json()["response"])