Railway deployment package for Qwen2.5 + LoRA health advice model.

IMPORTANT:
- Upload the base model and LoRA files into the `model/` directory:
  - model/Qwen2.5-0.5B-Instruct/   (folder with base model files)
  - model/health_advice_qwen0.5b_cpu_final/  (folder with LoRA files)
- Due to large model sizes, ensure Railway plan supports the required disk/ram, or use a smaller model.
- Set environment variables in Railway if models are placed elsewhere:
  - BASE_MODEL_PATH (default: ./model/Qwen2.5-0.5B-Instruct)
  - LORA_MODEL_PATH (default: ./model/health_advice_qwen0.5b_cpu_final)
  - DEVICE (default: cpu)

Deployment:
1. Unzip and push this repo to GitHub.
2. Connect Railway to the GitHub repo and deploy as a Web Service.
3. Railway will run `pip install -r requirements.txt` and start with `python server.py`.
4. Monitor logs for model loading messages.
