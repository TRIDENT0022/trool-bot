"""
Training Script for Troll Chatbot
Supports multiple training methods:
1. Hugging Face Transformers (GPT-2, GPT-Neo, LLaMA, etc.)
2. OpenAI Fine-tuning API
3. Google Gemini Fine-tuning API

Usage:
    python train_troll_bot.py --method huggingface --model gpt2
    python train_troll_bot.py --method openai --model gpt-3.5-turbo
    python train_troll_bot.py --method gemini --model gemini-1.5-flash
"""

import json
import os
import argparse
from typing import List, Dict
import sys

# Check if required libraries are installed
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not installed. Install with: pip install transformers torch")

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: openai not installed. Install with: pip install openai")

try:
    import google.generativeai as genai
    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False
    print("Warning: google-generativeai not installed. Install with: pip install google-generativeai")


class TrollChatDataset(Dataset):
    """Custom Dataset for Troll Chatbot training"""

    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Format: User: {user_message}\nAssistant: {assistant_response}
        text = f"User: {item['user']}\nAssistant: {item['assistant']}"

        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze()
        }


def load_dataset_for_openai(data_path: str) -> str:
    """Convert dataset to OpenAI fine-tuning format (JSONL)"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    output_path = 'dataset_openai.jsonl'

    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            # OpenAI format
            formatted = {
                "messages": [
                    {"role": "system", "content": "You are a sarcastic, witty troll chatbot who makes fun of users in a playful way."},
                    {"role": "user", "content": item['user']},
                    {"role": "assistant", "content": item['assistant']}
                ]
            }
            f.write(json.dumps(formatted) + '\n')

    print(f"OpenAI format dataset saved to: {output_path}")
    return output_path


def load_dataset_for_gemini(data_path: str) -> List[Dict]:
    """Convert dataset to Gemini fine-tuning format"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    training_data = []

    for item in data:
        # Gemini format
        formatted = {
            "text_input": item['user'],
            "output": item['assistant']
        }
        training_data.append(formatted)

    output_path = 'dataset_gemini.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2)

    print(f"Gemini format dataset saved to: {output_path}")
    return training_data


def train_huggingface(args):
    """Train using Hugging Face Transformers"""
    if not TRANSFORMERS_AVAILABLE:
        print("Error: transformers library not installed!")
        print("Install with: pip install transformers torch accelerate")
        return

    print(f"Loading model: {args.model}")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Add padding token if it doesn't exist
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None
    )

    # Prepare dataset
    print("Loading dataset...")
    train_dataset = TrollChatDataset(args.dataset, tokenizer, max_length=args.max_length)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        logging_dir=f"{args.output_dir}/logs",
        report_to="none"
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Save final model
    print(f"Saving model to {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("Training complete!")


def train_openai(args):
    """Fine-tune using OpenAI API"""
    if not OPENAI_AVAILABLE:
        print("Error: openai library not installed!")
        print("Install with: pip install openai")
        return

    if not args.api_key:
        print("Error: OpenAI API key required!")
        print("Use --api-key YOUR_KEY or set OPENAI_API_KEY environment variable")
        return

    openai.api_key = args.api_key

    print("Converting dataset to OpenAI format...")
    jsonl_path = load_dataset_for_openai(args.dataset)

    print("Uploading training file...")
    with open(jsonl_path, 'rb') as f:
        response = openai.File.create(
            file=f,
            purpose='fine-tune'
        )

    file_id = response['id']
    print(f"File uploaded: {file_id}")

    print(f"Creating fine-tuning job for model: {args.model}")
    fine_tune_response = openai.FineTuningJob.create(
        training_file=file_id,
        model=args.model,
        hyperparameters={
            "n_epochs": args.epochs
        }
    )

    job_id = fine_tune_response['id']
    print(f"Fine-tuning job created: {job_id}")
    print(f"Monitor at: https://platform.openai.com/finetune/{job_id}")
    print("\nTo check status, run:")
    print(f"  openai api fine_tunes.get -i {job_id}")


def train_gemini(args):
    """Fine-tune using Google Gemini API"""
    if not GOOGLE_AVAILABLE:
        print("Error: google-generativeai library not installed!")
        print("Install with: pip install google-generativeai")
        return

    if not args.api_key:
        print("Error: Google API key required!")
        print("Use --api-key YOUR_KEY")
        return

    genai.configure(api_key=args.api_key)

    print("Converting dataset to Gemini format...")
    training_data = load_dataset_for_gemini(args.dataset)

    print("Note: Gemini fine-tuning requires using Google AI Studio")
    print("1. Go to: https://aistudio.google.com/")
    print("2. Click on 'Fine-tune model'")
    print("3. Upload the dataset_gemini.json file")
    print("4. Follow the prompts to complete fine-tuning")
    print("\nAlternatively, use the Gemini API for tuned models:")
    print("Documentation: https://ai.google.dev/tutorials/python_quickstart#fine-tuning")


def main():
    parser = argparse.ArgumentParser(description='Train Troll Chatbot')

    # Common arguments
    parser.add_argument('--method', type=str, required=True,
                        choices=['huggingface', 'openai', 'gemini'],
                        help='Training method to use')
    parser.add_argument('--dataset', type=str, default='dataset.json',
                        help='Path to training dataset')
    parser.add_argument('--model', type=str, default='gpt2',
                        help='Model to use (gpt2, gpt-3.5-turbo, gemini-1.5-flash, etc.)')
    parser.add_argument('--api-key', type=str, default=None,
                        help='API key for OpenAI or Gemini')

    # Hugging Face specific arguments
    parser.add_argument('--output-dir', type=str, default='./troll-bot-model',
                        help='Output directory for trained model')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=5e-5,
                        help='Learning rate')
    parser.add_argument('--max-length', type=int, default=256,
                        help='Maximum sequence length')
    parser.add_argument('--gradient-accumulation', type=int, default=4,
                        help='Gradient accumulation steps')
    parser.add_argument('--warmup-steps', type=int, default=100,
                        help='Number of warmup steps')

    args = parser.parse_args()

    # Get API key from environment if not provided
    if args.api_key is None:
        if args.method == 'openai':
            args.api_key = os.getenv('OPENAI_API_KEY')
        elif args.method == 'gemini':
            args.api_key = os.getenv('GOOGLE_API_KEY')

    # Execute training based on method
    if args.method == 'huggingface':
        train_huggingface(args)
    elif args.method == 'openai':
        train_openai(args)
    elif args.method == 'gemini':
        train_gemini(args)


if __name__ == '__main__':
    main()
