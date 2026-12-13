import ollama

context = """
Digital Payments – E-mandate Framework, 2026

Registration and revocation of E-mandate
Processing of recurring transactions
Transaction limits
"""

query = "What is e-mandate registration?"

prompt = f"""
Context:
{context}

Question:
{query}
"""

response = ollama.chat(
    model="mistral",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print(response["message"]["content"])