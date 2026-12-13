# scripts/test_large_prompt.py
import requests

prompt = """
Summarize this:

The Digital Payments - E-Mandate Framework, 2026 applies to...
"""

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "mistral",
        "prompt": prompt,
        "stream": False
    },
    timeout=120
)

print(response.status_code)
print(response.text[:500])