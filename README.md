troolbot.netlify.app
# Troll Chatbot Training 

A complete training pipeline for fine-tuning language models to create a witty, sarcastic troll chatbot.

## Files

- `dataset.json` - 300 synthetic conversation examples
- `train_troll_bot.py` - Training script supporting multiple methods
- `troll-chatbot.html` - Web interface for testing the bot
- `requirements.txt` - Python dependencies

## Installation

```bash
pip install -r requirements.txt
```

For minimal installation (just for data conversion):
```bash
pip install openai google-generativeai
```

## Training Methods

### 1. Hugging Face Transformers (Local Training)

Best for: Complete control, local training, open-source models

**Quick Start with GPT-2:**
```bash
python train_troll_bot.py \
    --method huggingface \
    --model gpt2 \
    --epochs 3 \
    --batch-size 4 \
    --output-dir ./troll-bot-model
```

**With Larger Models (GPT-Neo, LLaMA, etc.):**
```bash
python train_troll_bot.py \
    --method huggingface \
    --model EleutherAI/gpt-neo-125M \
    --epochs 3 \
    --batch-size 2 \
    --gradient-accumulation 8 \
    --output-dir ./troll-bot-neo
```

**Recommended Models:**
- `gpt2` - Small, fast, good for testing (124M params)
- `gpt2-medium` - Better quality (355M params)
- `EleutherAI/gpt-neo-125M` - Good balance
- `EleutherAI/gpt-neo-1.3B` - High quality (requires GPU)
- `meta-llama/Llama-2-7b-hf` - Best quality (requires GPU + access request)

### 2. OpenAI Fine-tuning (Cloud)

Best for: Production use, minimal setup, high quality

**Requirements:**
- OpenAI API key
- Credits in your OpenAI account

**Usage:**
```bash
export OPENAI_API_KEY="sk-your-api-key"

python train_troll_bot.py \
    --method openai \
    --model gpt-3.5-turbo \
    --epochs 3
```

Or with inline API key:
```bash
python train_troll_bot.py \
    --method openai \
    --model gpt-3.5-turbo \
    --epochs 3 \
    --api-key sk-your-api-key
```

**Supported Models:**
- `gpt-3.5-turbo` - Fast and affordable
- `gpt-4` - Highest quality (more expensive)

**Cost Estimate:**
- GPT-3.5-turbo: ~$0.80 per 1M tokens
- With 300 examples: approximately $0.10-0.50 per training run

### 3. Google Gemini Fine-tuning (Cloud)

Best for: Free tier, Google ecosystem integration

**Usage:**
```bash
python train_troll_bot.py \
    --method gemini \
    --model gemini-1.5-flash \
    --api-key YOUR_GOOGLE_API_KEY
```

This will create `dataset_gemini.json` that you can upload to Google AI Studio.

**Steps:**
1. Run the command above to convert the dataset
2. Go to https://aistudio.google.com/
3. Click "Fine-tune model"
4. Upload `dataset_gemini.json`
5. Follow the prompts to complete training

## Training Parameters

### Hugging Face Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 3 | Number of training epochs |
| `--batch-size` | 4 | Training batch size |
| `--learning-rate` | 5e-5 | Learning rate |
| `--max-length` | 256 | Maximum sequence length |
| `--gradient-accumulation` | 4 | Gradient accumulation steps |
| `--warmup-steps` | 100 | Learning rate warmup steps |
| `--output-dir` | ./troll-bot-model | Where to save the model |

### Adjust for Your Hardware

**Low-end GPU (4-6GB VRAM):**
```bash
python train_troll_bot.py \
    --method huggingface \
    --model gpt2 \
    --batch-size 1 \
    --gradient-accumulation 16 \
    --max-length 128
```

**High-end GPU (16GB+ VRAM):**
```bash
python train_troll_bot.py \
    --method huggingface \
    --model gpt2-medium \
    --batch-size 8 \
    --gradient-accumulation 2 \
    --max-length 512
```

**CPU Only (slow but works):**
```bash
python train_troll_bot.py \
    --method huggingface \
    --model gpt2 \
    --batch-size 1 \
    --gradient-accumulation 32 \
    --epochs 1
```

## Using Your Trained Model

### Hugging Face Model

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load your trained model
tokenizer = AutoTokenizer.from_pretrained("./troll-bot-model")
model = AutoModelForCausalLM.from_pretrained("./troll-bot-model")

# Generate response
user_input = "Hello"
prompt = f"User: {user_input}\nAssistant:"

inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(
    **inputs,
    max_length=100,
    temperature=0.9,
    top_p=0.9,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

### OpenAI Fine-tuned Model

After training completes, you'll receive a model ID like `ft:gpt-3.5-turbo:org:name:id`

```python
import openai

openai.api_key = "your-api-key"

response = openai.ChatCompletion.create(
    model="ft:gpt-3.5-turbo:org:name:id",  # Your fine-tuned model ID
    messages=[
        {"role": "system", "content": "You are a sarcastic troll chatbot."},
        {"role": "user", "content": "Hello"}
    ]
)

print(response.choices[0].message.content)
```

## Dataset Format

The `dataset.json` contains 300 examples in this format:

```json
[
  {
    "user": "Hello",
    "assistant": "Wow, what a groundbreaking opening. Did it take you all day to come up with that one?"
  },
  ...
]
```

### Customize the Dataset

Edit `dataset.json` to add your own examples or modify existing ones:

```python
import json

# Load dataset
with open('dataset.json', 'r') as f:
    data = json.load(f)

# Add new examples
data.append({
    "user": "Your custom user message",
    "assistant": "Your custom sarcastic response"
})

# Save
with open('dataset.json', 'w') as f:
    json.dump(data, f, indent=2)
```

## Tips for Better Results

1. **More Data = Better Results**: 300 examples is a start, but 1000+ would be better
2. **Consistent Personality**: Keep the tone consistent across all responses
3. **Diverse Inputs**: Include many different types of user messages
4. **Epoch Tuning**: Start with 3 epochs, increase if underfitting, decrease if overfitting
5. **Temperature**: Use higher temperature (0.8-1.2) during inference for more creative responses

## Troubleshooting

### Out of Memory Error
```bash
# Reduce batch size and increase gradient accumulation
--batch-size 1 --gradient-accumulation 16
```

### Model Not Learning
```bash
# Increase epochs or learning rate
--epochs 5 --learning-rate 1e-4
```

### Responses Too Generic
- Add more diverse examples to dataset
- Increase training epochs
- Use higher temperature during inference

### Installation Issues
```bash
# If CUDA issues
pip install torch --index-url https://download.pytorch.org/whl/cu118

# If transformers issues
pip install transformers --upgrade
```

## License

MIT License - Feel free to use and modify!

## Contributing

Feel free to add more training examples or improve the training script!
