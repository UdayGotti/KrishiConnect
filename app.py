from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from openai import OpenAI
from deep_translator import GoogleTranslator
from langdetect import detect
from dotenv import load_dotenv
from collections import defaultdict, deque
import numpy as np
import os
import uuid
import warnings
import json
import traceback
import concurrent.futures
import requests


# ----------------------------------------------------
# ⚙️ Setup & Configuration
# ----------------------------------------------------
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

app = Flask(__name__, template_folder="templates", static_folder="static")

# Load environment variables
load_dotenv()
openai_key = os.getenv("OPENAI_API_KEY")
google_key = os.getenv("GOOGLE_API_KEY")

if not (openai_key or google_key):
    raise ValueError("❌ Missing both OpenAI and Google API keys in .env file!")

client = OpenAI(api_key=openai_key) if openai_key else None

# Simple conversation memory per user
chat_memory = defaultdict(lambda: deque(maxlen=6))

# ----------------------------------------------------
# 🧠 Load Model and Class Labels
# ----------------------------------------------------
MODEL_PATH = os.path.join(os.getcwd(), "best_crop_model.h5")
CLASS_JSON_PATH = os.path.join(os.getcwd(), "class_indices.json")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found: {MODEL_PATH}")
if not os.path.exists(CLASS_JSON_PATH):
    raise FileNotFoundError(f"❌ Class label file not found: {CLASS_JSON_PATH}")

print("🔄 Loading crop disease model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

with open(CLASS_JSON_PATH, "r") as f:
    class_indices = json.load(f)
class_labels = {int(v): k for k, v in class_indices.items()}

if model.output_shape[-1] != len(class_labels):
    raise ValueError("❌ Model and label mapping mismatch!")
print("✅ Model and label mapping verified!\n")

# ----------------------------------------------------
# 🌍 Translation Utilities
# ----------------------------------------------------
def translate_to_english(text):
    """Detect language and translate to English safely."""
    try:
        lang = detect(text)
        if lang not in ["en", "hi", "kn"]:
            lang = "en"
        if lang == "en":
            return text, lang
        translated = GoogleTranslator(source=lang, target="en").translate(text)
        return translated, lang
    except Exception:
        return text, "en"


def translate_from_english(text, lang):
    """Translate English text back to Hindi/Kannada if needed."""
    try:
        if lang == "en":
            return text
        elif lang in ["hi", "kn"]:
            return GoogleTranslator(source="en", target=lang).translate(text)
        else:
            return text
    except Exception:
        return text

# ----------------------------------------------------
# 🕒 Safe Gemini Execution Wrapper
# ----------------------------------------------------
def generate_with_timeout(model, prompt, timeout=15):
    """Run Gemini safely with timeout to prevent hanging."""
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future = executor.submit(model.generate_content, prompt)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            print("⚠️ Gemini request timed out.")
            return None

# ----------------------------------------------------
# 🌿 ROUTES
# ----------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")

# ------------------ CROP DISEASE PREDICTION ------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        os.makedirs("static/uploads", exist_ok=True)
        temp_name = f"{uuid.uuid4().hex}.jpg"
        upload_path = os.path.join("static/uploads", temp_name)
        file.save(upload_path)

        img = image.load_img(upload_path, target_size=(224, 224))
        img_array = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)
        preds = model.predict(img_array)
        predicted_index = int(np.argmax(preds))
        confidence = float(np.max(preds) * 100)

        CONFIDENCE_THRESHOLD = 70.0
        result = (
            "Uncertain___Low_confidence"
            if confidence < CONFIDENCE_THRESHOLD
            else class_labels.get(predicted_index, "Unknown")
        )

        crop_name, disease_name = (result.split("___") + ["Unknown"])[:2]
        status = (
            "Healthy 🌱"
            if "healthy" in disease_name.lower()
            else "Uncertain 🤔"
            if "uncertain" in disease_name.lower()
            else "Diseased 🚜"
        )

        return jsonify(
            {
                "crop": crop_name,
                "disease": disease_name,
                "confidence": round(confidence, 2),
                "status": status,
                "image_url": f"/{upload_path.replace(os.sep, '/')}",
            }
        )

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# ------------------ CHATBOT ENDPOINT (MULTILINGUAL STABLE) ------------------
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(force=True)
        user_message = data.get("message", "").strip()
        session_id = request.remote_addr or "default_user"

        if not user_message:
            return jsonify({"error": "Message is empty"}), 400

        print(f"\n🟢 Farmer said: {user_message}")
        translated_text, lang = translate_to_english(user_message)
        print(f"🌐 Detected language: {lang}")

        english_reply, used_model = None, None
        history = chat_memory[session_id]
        history.append({"role": "user", "content": translated_text})

        language_map = {"en": "English", "hi": "Hindi", "kn": "Kannada"}
        target_lang = language_map.get(lang, "English")

        # ⿡ Try OpenAI GPT first
        if client:
            try:
                print("🤖 Using OpenAI GPT (multilingual)...")
                messages = [
                    {
                        "role": "system",
                        "content": (
                            f"You are KrishiConnect — a helpful, multilingual farming chatbot for Indian farmers. "
                            f"Respond ONLY in {target_lang}. "
                            f"Write natural, WhatsApp-style sentences. "
                            f"Be factual, friendly, and short. "
                            f"Include emojis 🌾🚜🌱 where suitable. "
                            f"DO NOT switch language."
                        ),
                    }
                ] + list(history)

                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    max_tokens=400,
                    temperature=0.7,
                )

                english_reply = response.choices[0].message.content.strip()
                used_model = "OpenAI GPT-4o-mini"
                history.append({"role": "assistant", "content": english_reply})
                print("✅ OpenAI multilingual success!")

            except Exception as e:
                print("⚠ OpenAI failed:", e)

        # ⿢ Gemini fallback
        if not english_reply and google_key:
            try:
                print("⚡ Using Gemini fallback...")
                import google.generativeai as genai
                genai.configure(api_key=google_key)

                possible_models = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-pro-latest"]
                model = None
                for m in possible_models:
                    try:
                        model = genai.GenerativeModel(m)
                        print(f"✅ Gemini model loaded: {m}")
                        break
                    except Exception as err:
                        print(f"⚠ {m} not available, trying next...")

                if not model:
                    raise Exception("No Gemini model found!")

                context_text = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in history])
                prompt = f"""
You are **KrishiConnect**, an AI assistant designed to support Indian farmers with accurate and practical guidance.

🔹 **Conversation Context**
{context_text}

🔹 **Response Rules**
• Respond only in **{target_lang}**  
• If the language is Kannada or Hindi, use the **native script**  
• Maintain a **professional, clear, and respectful tone**  
• Avoid casual or WhatsApp-style language  
• Use **minimal, meaningful emojis** (🌾🚜🌱💧) only when helpful  

🔹 **Formatting Rules**
• Use **modern bullet points**:
  - Use "•" for main points  
  - Use "–" for sub-points  
• Keep answers structured and scannable  
• Avoid long paragraphs 
• Small Simple Short Sentences

🔹 **Behaviour Guidelines**
• Be polite and respectful  
• Focus on farmer-friendly practical advice  
• Provide direct, useful answers  
• Do not add meta explanations  

🔹 **Task**
Generate a clear, structured response in **{target_lang}** using modern bullet formatting.
"""


                gemini_response = generate_with_timeout(model, prompt)
                if not gemini_response:
                    english_reply = "Sorry 🌾, the system took too long. Please try again."
                else:
                    raw_reply = ""
                    if hasattr(gemini_response, "text") and gemini_response.text:
                        raw_reply = gemini_response.text.strip()
                    elif hasattr(gemini_response, "candidates"):
                        try:
                            candidate = gemini_response.candidates[0]
                            if hasattr(candidate, "content") and hasattr(candidate.content, "parts"):
                                raw_reply = "".join(
                                    [getattr(p, "text", "") for p in candidate.content.parts]
                                ).strip()
                        except Exception:
                            raw_reply = ""

                    english_reply = raw_reply or "Sorry 🌾, I couldn’t process that."
                    history.append({"role": "assistant", "content": english_reply})
                    used_model = m
                    print(f"✅ Gemini {m} success!")

            except Exception as e:
                print("❌ Gemini failed:", e)
                traceback.print_exc()

        # ⿣ Fallback message
        if not english_reply:
            return jsonify({
                "reply": "Sorry 🌱, the system is temporarily unavailable. Please try again later.",
                "language": "en",
                "model_used": "None",
            })

        # 🌐 Ensure correct final translation
        if lang in ["hi", "kn"]:
            try:
                detected_lang = detect(english_reply[:40])
                if detected_lang != lang:
                    english_reply = translate_from_english(english_reply, lang)
            except Exception:
                english_reply = translate_from_english(english_reply, lang)

        return jsonify({
            "reply": english_reply.replace("*", "•").replace("\n", "<br>"),
            "language": lang,
            "model_used": used_model or "Gemini",
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "reply": "Sorry 🌾, internal error occurred. Please try again.",
            "language": "en",
            "model_used": "None",
        }), 500




# ----------------------------------------------------
# 🌾 AGRI NEWS (GNews, NO RSS)
# ----------------------------------------------------
GNEWS_API_KEY = os.getenv("GNEWS_API_KEY", "").strip()

LANG_MAP = {
    "Hindi": "hi",
    "English": "en",
    "Kannada": "kn",
    "Tamil": "ta",
    "Telugu": "te",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Gujarati": "gu",
    "Punjabi": "pa",
    "Bengali": "bn",
    "Odia": "or",
    "Urdu": "ur",
}

GNEWS_BASE_URL = "https://gnews.io/api/v4/search"


@app.route("/news/<lang>")
def news(lang):
    lang_name = lang.capitalize()
    lang_code = LANG_MAP.get(lang_name, "en")

    if not GNEWS_API_KEY:
        # No key configured -> return empty but safe response
        return jsonify({
            "language": lang_name,
            "articles": [],
            "error": "GNEWS_API_KEY missing in .env"
        }), 200

    params = {
    "q": "agriculture OR farming OR crop OR mandi",
    "lang": lang_code,     # must be kn for Kannada
    "country": "in",
    "max": 10,
    "apikey": GNEWS_API_KEY,
}


    try:
        res = requests.get(GNEWS_BASE_URL, params=params, timeout=8)
        data = res.json()
        articles = data.get("articles", [])
        return jsonify({"language": lang_name, "articles": articles})
    except Exception as e:
        print("❌ /news error:", e)
        return jsonify({"language": lang_name, "articles": []}), 200


# ----------------------------------------------------
# 🌦 Live Weather
# ----------------------------------------------------
@app.route("/weather")
def weather():
    url = "https://api.open-meteo.com/v1/forecast?latitude=15.43&longitude=75.63&current_weather=true"
    try:
        res = requests.get(url, timeout=8).json()
        return jsonify(res.get("current_weather", {}))
    except Exception as e:
        print("❌ /weather error:", e)
        return jsonify({"error": "weather unavailable"}), 200


# ----------------------------------------------------
# 💰 Mandi Prices (with safe fallback)
# ----------------------------------------------------
@app.route("/mandi")
def mandi():
    url = "https://apimandi.com/api/mandi/today"
    try:
        res = requests.get(url, timeout=8).json()
        records = res.get("data", [])
        return jsonify(records[:10])
    except Exception as e:
        print("❌ /mandi error:", e)

        # Fallback static sample data so UI doesn't break
        fallback = [
            {"commodity": "Wheat", "modal_price": "2400", "market": "Delhi"},
            {"commodity": "Paddy", "modal_price": "2200", "market": "Karnal"},
            {"commodity": "Tomato", "modal_price": "2100", "market": "Bengaluru"},
        ]
        return jsonify(fallback), 200
# ----------------------------------------------------
# 🚀 Run Flask App
# ----------------------------------------------------
if __name__ == "__main__":
    print("🌾 KrishiConnect running at http://127.0.0.1:5000/")
    app.run(debug=True)