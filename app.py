from flask import Flask, request, jsonify
from flask_cors import CORS
import requests

app = Flask(__name__)
CORS(app)

OLLAMA_URL = "http://localhost:11434/api/generate"


def generate_response(symptoms):
    prompt = f"""
You are a professional medical assistant.

Based on the symptoms, provide:

Disease:
Confidence:
Medicines:
Precautions:
Doctor Advice:

Symptoms: {symptoms}
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": "tinyllama",
                "prompt": prompt,
                "stream": False
            },
            timeout=60
        )
        if response.status_code != 200:
            return f"Error: Ollama returned status {response.status_code}"

        data = response.json()

        if "response" in data:
            return data["response"]

        elif "message" in data and "content" in data["message"]:
            return data["message"]["content"]

        else:
            return f"Unexpected response format: {data}"

    except requests.exceptions.ConnectionError:
        return "Cannot connect to Ollama."

    except requests.exceptions.Timeout:
        return "Ollama took too long to respond."

    except Exception as e:
        return f"Error: {str(e)}"


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()

    if not data or "symptoms" not in data:
        return jsonify({"response": "Please enter symptoms"}), 400

    symptoms = data["symptoms"]

    result = generate_response(symptoms)

    return jsonify({"response": result})


@app.route("/")
def home():
    return "Backend is running!"


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)