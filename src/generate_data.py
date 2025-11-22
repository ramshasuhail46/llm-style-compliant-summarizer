import os
import json
import random
from openai import OpenAI
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
TEACHER_MODEL = "gpt-4o"  # High-quality model for best results
RAW_DOCS_DIR = "raw_documents"
OUTPUT_FILE = "data/custom_data.json"
NUM_SAMPLES_TO_GENERATE = 5  # Start small for testing, increase this later!

# --- System Prompt & Constraint Templates ---
SYSTEM_PROMPT = """You are an expert technical document summarizer and editor. Your task is to generate a perfect training example for an instruction-tuned LLM.
You will be given a technical document (Input). You must generate a summary (Output) that adheres to the Instruction and the formatting constraints.
The Output MUST be a perfect example of compliance. Respond only with a single, valid JSON object containing the keys: 'instruction', 'input', and 'output'.
"""

INSTRUCTION_TEMPLATES = [
    "Summarize the following document into exactly three bullet points. Each bullet point MUST start with a capitalized verb.",
    "Provide a one-paragraph, high-level overview of the technical document. The summary MUST begin with the phrase 'The key finding is that' and must not exceed 75 words.",
    "Extract the three most critical technical risks mentioned and present them as a numbered list (1., 2., 3.). Each item MUST include a risk mitigation suggestion in parentheses.",
    "Write a concise summary for an executive audience. The summary MUST consist of exactly four sentences. The tone must be highly confident and decisive.",
]

def generate_training_example(document_text: str, client: OpenAI) -> dict:
    """
    Calls the Teacher Model API to generate a single instruction-tuning example.
    """
    # 1. Select a random instruction template
    instruction_template = random.choice(INSTRUCTION_TEMPLATES)

    # 2. Build the User Prompt
    user_prompt = f"""
    Generate an instruction-tuning example based on the following document.
    
    Instruction Constraint: {instruction_template}

    Technical Document (Input):
    ---
    {document_text[:4000]}  # Truncate long documents to fit context window
    ---
    """
    
    # 3. API Call
    try:
        response = client.chat.completions.create(
            model=TEACHER_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.7,  # Use a moderate temperature for creativity but good compliance
        )
        
        # 4. Parse the response
        content = response.choices[0].message.content
        return json.loads(content)
        
    except Exception as e:
        print(f"An error occurred during API call: {e}")
        return None

def main():
    client = OpenAI()

    # Ensure the data directory exists
    Path("data").mkdir(exist_ok=True)
    
    # Load existing data if the file exists, to append new examples
    existing_data = []
    if Path(OUTPUT_FILE).exists():
        with open(OUTPUT_FILE, 'r') as f:
            try:
                existing_data = json.load(f)
            except json.JSONDecodeError:
                print(f"Warning: {OUTPUT_FILE} exists but could not be read. Starting fresh.")
                existing_data = []

    print(f"Starting with {len(existing_data)} existing samples. Generating {NUM_SAMPLES_TO_GENERATE} new ones.")
    
    # Find all raw document chunks to use as 'Input'
    doc_files = list(Path(RAW_DOCS_DIR).glob("*.txt"))
    if not doc_files:
        print(f"Error: No raw documents found in the '{RAW_DOCS_DIR}' directory.")
        print("Please create the folder and add some text files (e.g., 'doc1.txt').")
        return

    # Generate the samples
    new_examples = []
    for i in range(NUM_SAMPLES_TO_GENERATE):
        # Select a random document to generate an example from
        doc_path = random.choice(doc_files)
        print(f"Generating sample {i+1}/{NUM_SAMPLES_TO_GENERATE} using: {doc_path.name}")
        
        with open(doc_path, 'r', encoding='utf-8') as f:
            doc_text = f.read()

        example = generate_training_example(doc_text, client)
        
        if example and all(k in example for k in ['instruction', 'input', 'output']):
            new_examples.append(example)
            print("✅ Success.")
        else:
            print("❌ Failed to generate a valid example. Skipping.")

    # Append new examples to existing data and save
    final_dataset = existing_data + new_examples
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_dataset, f, indent=4)
        
    print(f"\nData generation complete. Total samples saved to '{OUTPUT_FILE}': {len(final_dataset)}")

if __name__ == "__main__":
    main()