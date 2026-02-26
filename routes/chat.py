from flask import Blueprint, request, Response
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import json
import requests

chat_bp = Blueprint("chat", __name__)
sia = SentimentIntensityAnalyzer()

# Update this to your Ollama URL
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"


@chat_bp.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "")
    lower_msg = user_message.lower()

    # ---- SENTIMENT ANALYSIS ----
    sentiment = sia.polarity_scores(user_message)
    compound = sentiment["compound"]

    # ---- CUSTOM ATHARVA LOGIC ----
    if "atharva" in lower_msg and compound <= -0.4:
        def custom_response():
            yield json.dumps({
                "response": (
                    "😌 Hey, let’s keep it respectful.\n\n"
                    "Atharva built this system as a learning-focused project. "
                    "Constructive feedback is always welcome 👍"
                )
            }) + "\n"

        return Response(custom_response(), mimetype="text/plain")

    # ---- NORMAL OLLAMA FLOW ----
    payload = {
        "model": MODEL_NAME,
        "prompt": user_message,
        "stream": True
    }

    def stream_response():
        with requests.post(OLLAMA_URL, json=payload, stream=True) as r:
            for line in r.iter_lines():
                if line:
                    yield line.decode() + "\n"

    return Response(stream_response(), mimetype="text/plain")
