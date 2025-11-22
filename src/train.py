import torch
import json
import logging
from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer

# Set up logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# --- Configuration (Set your base model and hyperparameters) ---
# Choose a small, efficient LLM
MODEL_ID = "mistralai/Mistral-7B-v0.1" # Mistral is a great choice for QLoRA
# MODEL_ID = "google/gemma-2b" # Gemma 2B is also a good, smaller choice

# Your Data File
DATA_FILE_PATH = "data/custom_data.json" 
# Output directory for your LoRA adapter weights
OUTPUT_DIR = "./results" 
# Hugging Face token (needed if using gated models like Llama 2 or specific Gemma variants)
HF_TOKEN = "YOUR_HF_READ_TOKEN_HERE" 

# --- 1. Data Formatting Function (From previous step) ---
# NOTE: This template must exactly match the one used in your generate_data.py output
INSTRUCTION_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context.
Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

def load_and_format_dataset(file_path: str) -> Dataset:
    """
    Loads the raw JSON data and applies the instruction template to
    format it into a single 'text' column for SFTTrainer.
    """
    logger.info(f"Loading data from: {file_path}")
    
    # 1. Load the raw JSON file using the 'json' format loader
    try:
        # We load the dataset using the 'json' loader, specifying 'train' split
        raw_dataset = load_dataset('json', data_files=file_path, split='train')
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        logger.error("Please ensure your custom_data.json file exists and is correctly formatted.")
        return None

    # 2. Define the formatting function
    def formatting_prompts_func(example):
        """
        Takes one raw example (dict) and returns a formatted text string
        by applying the INSTRUCTION_TEMPLATE.
        """
        # INSTRUCTION_TEMPLATE is defined globally at the top of train.py
        text = INSTRUCTION_TEMPLATE.format_map(example)
        return {"text": text}

    # 3. Apply the formatting function to the entire dataset
    logger.info("Applying instruction template to the dataset...")
    formatted_dataset = raw_dataset.map(
        formatting_prompts_func, 
        # Remove original columns as they are now combined into the 'text' column
        remove_columns=['instruction', 'input', 'output'] 
    )
    
    # Show the first example of the final training format for verification
    logger.info("\n--- Example of Final Training Text (First Sample) ---")
    logger.info(formatted_dataset[0]['text'])
    logger.info("---------------------------------------------------\n")

    return formatted_dataset

# --- 2. QLoRA and Model Setup ---

def train():
    # Load and Format Data
    train_dataset = load_and_format_dataset(DATA_FILE_PATH)
    if train_dataset is None:
        return

    # 4-bit Quantization Configuration (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4", # Normal Float 4-bit format
        bnb_4bit_compute_dtype=torch.bfloat16 # Use bfloat16 for computation
    )

    # Load Base Model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        token=HF_TOKEN
    )
    # Ensure attention mechanism is compatible with gradient checkpointing
    model.config.use_cache = False 
    model.config.pretraining_tp = 1
    
    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, token=HF_TOKEN)
    tokenizer.pad_token = tokenizer.eos_token # Necessary for batching and SFT
    tokenizer.padding_side = "right"

    # LoRA Configuration (PEFT) 
    # LoRA is a method to fine-tune large models efficiently by only training small adapter weights.
    peft_config = LoraConfig(
        lora_alpha=16,
        lora_dropout=0.1,
        r=64, # Rank (r) is the dimensionality of the LoRA matrices
        bias="none",
        task_type="CAUSAL_LM",
    )

    # --- 3. Training Arguments ---

    training_arguments = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3, # Small, high-quality dataset allows for fewer epochs
        per_device_train_batch_size=4, # Adjust based on your GPU VRAM
        gradient_accumulation_steps=1, 
        optim="paged_adamw_32bit", # Optimized AdamW for QLoRA
        save_strategy="epoch",
        logging_steps=10,
        learning_rate=2e-4, # Standard learning rate for LoRA
        fp16=False, # Use False if using bfloat16 above, or True if your GPU supports it
        bf16=True, # Use this if your GPU supports bfloat16 (recommended for performance)
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        disable_tqdm=False, # Show progress bar
        report_to="tensorboard" # Or "wandb" if configured
    )

    # --- 4. Initialize SFTTrainer and Run ---

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=peft_config,
        dataset_text_field="text", # The name of the column containing the formatted text
        max_seq_length=512, # Max length of the input sequence
        tokenizer=tokenizer,
        args=training_arguments,
    )
    
    logger.info("Starting fine-tuning...")
    trainer.train()
    logger.info("Training complete! Saving final model adapter weights.")

    # Save the final adapter weights
    trainer.model.save_pretrained(OUTPUT_DIR + "/final_adapter")

if __name__ == "__main__":
    train()