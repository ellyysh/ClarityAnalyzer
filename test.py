import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
import time

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

print("Загрузка модели...")
start = time.time()
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
print(f"Модель загружена за {time.time() - start:.1f} сек")

image = Image.open("uploads/123.png").convert("RGB")

query = "Опиши коротко, что на этом скриншоте."
prompt = f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{query}<|im_end|>\n<|im_start|>assistant\n"

print("Запрос к модели...")
start = time.time()
inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=100)

response = processor.decode(outputs[0], skip_special_tokens=True)
print(f"Ответ получен за {time.time() - start:.1f} сек")
print(f"Ответ: {response}")