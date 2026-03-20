from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch

device = torch.device("cpu")

tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base").to(device)


def answer_question(disease, question):
    prompt = f"""
    Context: The patient has {disease}.
    Question: {question}
    Answer:
    """
    
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    outputs = model.generate(**inputs, max_length=100)
    
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return answer