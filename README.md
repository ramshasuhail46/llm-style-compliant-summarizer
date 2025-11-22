# LLM Style-Compliant Summarizer

A fine-tuning pipeline for creating custom language models that can summarize technical documents while strictly adhering to specific style constraints and formatting requirements.

## Overview

This project implements a two-stage approach to train a style-compliant document summarizer:

1. **Data Generation**: Uses a high-quality teacher model (GPT-4o) to generate training examples from raw technical documents with various style constraints
2. **Model Fine-tuning**: Fine-tunes a base model (Mistral-7B) using QLoRA (Quantized Low-Rank Adaptation) for efficient parameter-efficient training

The resulting model can generate summaries that follow specific formatting rules, such as:
- Exact bullet point counts
- Required opening phrases
- Specific sentence structures
- Numbered lists with particular formatting
- Tone and style requirements

## Documentation

- **Technical Documentation**: [View Full Technical Document](https://docs.google.com/document/d/1MaBnXTz0uwXzv3-l0FrfBMAgx1fKLuICfUAKGz42XbY/edit?usp=sharing)
- **Google Colab Notebook**: [Open in Colab](https://colab.research.google.com/drive/1HDw0gAU7zq8euViQwH9wa7vqe2BxBcT6?usp=sharing)

## Features

- **Automated Training Data Generation**: Leverages GPT-4o to create high-quality instruction-following examples
- **QLoRA Fine-tuning**: Efficient 4-bit quantization with LoRA adapters for memory-efficient training
- **Multiple Style Templates**: Pre-configured instruction templates for various summarization styles
- **Flexible Configuration**: Easy-to-modify hyperparameters and model selection
- **Comprehensive Logging**: Structured logging throughout the training pipeline

## Project Structure

```
llm-style-compliant-summarizer/
├── src/
│   ├── generate_data.py    # Data generation using teacher model
│   └── train.py            # QLoRA fine-tuning script
├── data/
│   └── custom_data.json    # Generated training dataset
├── raw_documents/          # Input technical documents (.txt files)
├── results/                # Training outputs and adapter weights
├── requirements.txt        # Python dependencies
└── README.md              
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd llm-style-compliant-summarizer
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   Create a `.env` file in the project root:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Usage

### Step 1: Prepare Raw Documents

Place your technical documents (`.txt` files) in the `raw_documents/` directory.

### Step 2: Generate Training Data

Run the data generation script to create training examples:

```bash
python src/generate_data.py
```

**Configuration** (in `generate_data.py`):
- `NUM_SAMPLES_TO_GENERATE`: Number of training examples to generate (default: 5)
- `TEACHER_MODEL`: Teacher model for data generation (default: "gpt-4o")
- `RAW_DOCS_DIR`: Directory containing raw documents
- `OUTPUT_FILE`: Output path for generated dataset

The script will:
- Load documents from `raw_documents/`
- Generate training examples using random instruction templates
- Save the formatted dataset to `data/custom_data.json`

### Step 3: Fine-tune the Model

Train the model using QLoRA:

```bash
python src/train.py
```

**Configuration** (in `train.py`):
- `MODEL_ID`: Base model to fine-tune (default: "mistralai/Mistral-7B-v0.1")
- `DATA_FILE_PATH`: Path to training dataset
- `OUTPUT_DIR`: Directory for saving checkpoints and adapters
- `HF_TOKEN`: Hugging Face token (if using gated models)

**Training Parameters**:
- Epochs: 3
- Batch size: 4 (adjust based on GPU VRAM)
- Learning rate: 2e-4
- LoRA rank: 64
- LoRA alpha: 16
- Quantization: 4-bit NF4 with bfloat16 compute

### Step 4: Use the Fine-tuned Model

After training, the adapter weights will be saved in `results/final_adapter/`. Load and use the model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.1")
model = PeftModel.from_pretrained(base_model, "./results/final_adapter")
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")
```

## Instruction Templates

The project includes several pre-configured instruction templates:

1. **Bullet Point Summary**: Exactly three bullet points, each starting with a capitalized verb
2. **One-Paragraph Overview**: Must begin with "The key finding is that" and not exceed 75 words
3. **Risk Extraction**: Three critical risks as a numbered list with mitigation suggestions
4. **Executive Summary**: Exactly four sentences with confident, decisive tone

You can customize these templates in `src/generate_data.py`.

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended for training)
- OpenAI API key (for data generation)
- Hugging Face account (for model access)

### Key Dependencies

- `torch`: PyTorch framework
- `transformers`: Hugging Face transformers library
- `trl`: Transformer Reinforcement Learning library
- `peft`: Parameter-Efficient Fine-Tuning
- `bitsandbytes`: 4-bit quantization support
- `datasets`: Dataset handling
- `openai`: OpenAI API client
- `python-dotenv`: Environment variable management

## Configuration Tips

### GPU Memory Optimization

If you encounter out-of-memory errors:
- Reduce `per_device_train_batch_size` in `train.py`
- Increase `gradient_accumulation_steps`
- Use a smaller base model (e.g., `google/gemma-2b`)

### Data Generation

- Start with `NUM_SAMPLES_TO_GENERATE=5` for testing
- Increase gradually as you validate the quality
- Monitor OpenAI API usage and costs

### Model Selection

- **Mistral-7B**: Good balance of quality and efficiency
- **Gemma-2B**: Smaller, faster, lower memory requirements
- **Llama-2-7B**: Alternative option (requires Hugging Face token)

## Output

After training, you'll find:
- `results/`: Training checkpoints and logs
- `results/final_adapter/`: Final LoRA adapter weights
- TensorBoard logs (if configured)

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or use gradient accumulation
2. **OpenAI API Errors**: Check API key and rate limits
3. **Dataset Loading Errors**: Verify JSON format in `custom_data.json`
4. **Model Download Issues**: Ensure Hugging Face token is set for gated models


## Acknowledgments

- Mistral AI for the base model
- Hugging Face for the transformers ecosystem
- OpenAI for the teacher model API

