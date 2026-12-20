import json

import torch
from google import genai
from google.genai import types
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from core.config import ADAPTER_DIR, BASE_MODEL, HOSTED_MODEL, MAX_NEW_TOKENS
from core.prompt import SYSTEM_PROMPT, build_messages


def load_model(name):
    """Load a model in 4-bit NF4 on the GPU, plus its tokenizer."""
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(name, quantization_config=quant, device_map="cuda", use_kernels=False)
    tokenizer = AutoTokenizer.from_pretrained(name)
    return model, tokenizer


def generate_local(model, tokenizer, emails, shots=()):
    """Greedy answers of a local model for a batch of emails."""
    tokenizer.padding_side = "left"
    prompts = [tokenizer.apply_chat_template(build_messages(e, shots), add_generation_prompt=True, tokenize=False) for e in emails]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
    output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def hosted_response(email):
    """Full Gemini response for one email (answer text plus token counts)."""
    client = genai.Client()  # keep a reference: an unreferenced client can be closed mid-request
    return client.models.generate_content(
        model=HOSTED_MODEL,
        contents=email,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            response_mime_type="application/json",
        ),
    )


def generate_hosted(email):
    """Answer of the hosted Gemini model for one email."""
    return hosted_response(email).text


def parse_answer(text):
    """Model text -> dict, or None if it does not contain one valid JSON object."""
    try:
        answer = json.loads(text[text.find("{") : text.rfind("}") + 1])
    except json.JSONDecodeError:
        return None
    return answer if isinstance(answer, dict) else None


def load_tuned_model():
    """The base model with the final LoRA adapter on top (one model serves both tuned and base)."""
    model, tokenizer = load_model(BASE_MODEL)
    return PeftModel.from_pretrained(model, ADAPTER_DIR), tokenizer


def simplify(model, tokenizer, email, name):
    """One email -> raw answer text from 'tuned', 'base' (adapter switched off) or 'hosted'."""
    if name == "tuned":
        return generate_local(model, tokenizer, [email])[0]
    if name == "base":
        with model.disable_adapter():
            return generate_local(model, tokenizer, [email])[0]
    if name == "hosted":
        return generate_hosted(email)
    raise ValueError("model must be 'tuned', 'hosted' or 'base'")
