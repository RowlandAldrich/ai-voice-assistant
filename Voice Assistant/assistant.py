import requests
import json

def llama_answer(prompt):
    url = "http://localhost:11434/api/generate"
    
    payload = {
        "model": "llama3:8b-instruct-q4_K_M",
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(url, json=payload)
    data = response.json()
    return data["response"]


if __name__ == "__main__":
    question = "Hi, what is 2+2?"
    answer = llama_answer(question)
    print(answer)