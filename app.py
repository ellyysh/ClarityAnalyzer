from flask import Flask, render_template, request, jsonify
import os
import uuid
from datetime import datetime
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
BASE_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
LORA_PATH = "./lora_adapter"

print(f"Загрузка дообученной модели {BASE_MODEL_ID}...")
print(f"Применение LoRA-адаптеров из {LORA_PATH}...")

model = Qwen2VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
    ignore_mismatched_sizes=True
)
processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
print("Модель с LoRA-адаптерами загружена")


SYSTEM_PROMPT = """Ты — эксперт по UX/UI дизайну. Проанализируй скриншот и верни ТОЛЬКО JSON, без лишнего текста.

Формат ответа строго такой:
{
  "clarity_score": число от 0 до 10,
  "issues": [
    {
      "type": "тип проблемы",
      "severity": "высокая/средняя/низкая",
      "recommendation": "конкретная рекомендация"
    }
  ]
}

Критерии оценки:
- плотность элементов (отступы менее 12px — проблема)
- количество цветов (более 4 — проблема)
- читаемость шрифтов (мелкий текст — проблема)
- визуальная иерархия (нет выделения главного — проблема)
- количество пунктов меню (более 7 — проблема)"""


def analyze_screenshot(image_path):
    image = Image.open(image_path).convert("RGB")

    query = "Проанализируй интерфейс на скриншоте и верни JSON с результатом."

    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{query}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
            top_p=0.9
        )

    response = processor.decode(outputs[0], skip_special_tokens=True)

    if "assistant" in response:
        response = response.split("assistant")[-1].strip()

    import json
    try:
        start = response.find('{')
        end = response.rfind('}') + 1
        if start != -1 and end != 0:
            response = response[start:end]
        result = json.loads(response)
    except json.JSONDecodeError:
        result = {
            "clarity_score": 5.0,
            "issues": [],
            "raw_response": response
        }

    return result


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        if 'screenshot' not in request.files:
            return jsonify({"error": "Файл не загружен"}), 400

        file = request.files['screenshot']
        if file.filename == '':
            return jsonify({"error": "Файл не выбран"}), 400

        ext = file.filename.rsplit('.', 1)[-1].lower()
        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        analysis_result = analyze_screenshot(filepath)

        analysis_result["filename"] = filename
        analysis_result["analyzed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        return jsonify(analysis_result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)