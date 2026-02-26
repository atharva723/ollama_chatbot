from deep_translator import GoogleTranslator
from flask import Flask, render_template, request, Response
import requests
from config import OLLAMA_BASE_URL, MODEL_NAME

# 🔥 Sentiment analysis
from nltk.sentiment.vader import SentimentIntensityAnalyzer

app = Flask(__name__)

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()

# 🔥 Multilingual abuse lexicon (fallback safety net)
ABUSE_WORDS = {
    # English
    "idiot", "stupid", "useless", "hate", "worst",

    # Hindi / Hinglish
    "gandu", "chutiya", "madarchod", "bhosdike", "harami",

    # Marathi
    "bhikari", "bhand", "bhadya", "gandu"
}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "")
    lower_msg = user_message.lower()

    # 🔥 Translate to English for sentiment analysis
    try:
        translated = GoogleTranslator(source="auto", target="en").translate(user_message)
    except Exception:
        translated = user_message  # fail-safe

    sentiment = sia.polarity_scores(translated)
    compound_score = sentiment["compound"]

    # 🔥 Abuse detection (lexicon-based)
    contains_abuse = any(word in lower_msg for word in ABUSE_WORDS)

    # 🔥 FINAL DECISION LOGIC
    if "atharva" in lower_msg and (compound_score <= -0.4 or contains_abuse):
        def custom_response():
            yield (
                '{"response":" Hey, Maaz aalay ka re tula lavdya\\n\\n'
                'Atharva cha choco pahije ka....\\n\\n'
                'Masti dekho mc👍"}\n'
            )
        return Response(custom_response(), mimetype="text/plain")

    # ⬇️ ORIGINAL OLLAMA FLOW (UNCHANGED)
    payload = {
        "model": MODEL_NAME,
        "prompt": f"""
You are a helpful AI assistant.
Always respond in a clear, structured format using:
- Headings
- Bullet points
- Numbered lists
- Short paragraphs
Use Markdown formatting.

User question:
{user_message}
""",
        "stream": True
    }

    def generate():
        with requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            stream=True
        ) as r:
            for line in r.iter_lines():
                if line:
                    yield line.decode() + "\n"

    return Response(generate(), mimetype="text/plain")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
