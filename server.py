import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import agent

app = Flask(__name__)
CORS(app)

PORT = int(os.environ.get("PORT", 10000))
BASE_MODEL = os.environ.get("BASE_MODEL_PATH", "./model/Qwen2.5-0.5B-Instruct")
LORA_MODEL = os.environ.get("LORA_MODEL_PATH", "./model/health_advice_qwen0.5b_cpu_final")

print("正在加载模型，请稍候...")
MODEL, TOKENIZER = agent.load_model_for_inference(BASE_MODEL, LORA_MODEL)
print("模型加载完成！")

@app.route("/api/advice", methods=["POST"])
def advice():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "消息格式错误"}), 400
    user_text = data["message"]
    try:
        reply = agent.generate_advice(MODEL, TOKENIZER, user_text)
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/", methods=["GET"])
def home():
    return "Health Helper backend running."

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
