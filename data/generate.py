"""
Generate AI Essays for Dataset

This script generates synthetic college admissions essays using various LLM APIs
(OpenAI, Anthropic, Gemini) and saves them to the data/ai/ directory, appending
the metadata to labels.csv.

Requires the appropriate API key to be set in the environment:
- OPENAI_API_KEY
- ANTHROPIC_API_KEY
- GEMINI_API_KEY
"""

import argparse
import os
import csv
import glob

def get_next_filename(directory, prefix="essay_"):
    """Finds the next available filename in the directory based on incrementing numbers."""
    existing_files = glob.glob(os.path.join(directory, f"{prefix}*.txt"))
    max_num = 0
    for file in existing_files:
        try:
            basename = os.path.basename(file)
            num_str = basename.replace(prefix, "").replace(".txt", "")
            num = int(num_str)
            max_num = max(max_num, num)
        except ValueError:
            pass
    return f"{prefix}{max_num + 1:02d}.txt"

def generate_openai(prompt):
    import openai
    client = openai.OpenAI() # Picks up OPENAI_API_KEY from environment
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content

def generate_anthropic(prompt):
    import anthropic
    client = anthropic.Anthropic() # Picks up ANTHROPIC_API_KEY from environment
    response = client.messages.create(
        model="claude-3-5-sonnet-20240620",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text

def generate_gemini(prompt):
    import google.generativeai as genai
    genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
    model = genai.GenerativeModel('gemini-1.5-pro')
    response = model.generate_content(prompt)
    return response.text

def main():
    parser = argparse.ArgumentParser(description="Generate AI essays for the dataset.")
    parser.add_argument("--provider", choices=["openai", "anthropic", "gemini"], required=True, help="LLM provider to use")
    parser.add_argument("--prompt-file", required=True, help="Path to text file containing the prompt")
    parser.add_argument("--count", type=int, default=5, help="Number of essays to generate")
    args = parser.parse_args()

    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ai_dir = os.path.join(base_dir, "ai")
    labels_file = os.path.join(base_dir, "labels.csv")

    os.makedirs(ai_dir, exist_ok=True)

    try:
        with open(args.prompt_file, 'r', encoding='utf-8') as f:
            prompt = f.read()
    except Exception as e:
        print(f"Error reading prompt file: {e}")
        return

    print(f"Generating {args.count} essays using {args.provider}...")

    for i in range(args.count):
        print(f"Generating essay {i+1}/{args.count}...")
        try:
            if args.provider == "openai":
                essay_text = generate_openai(prompt)
            elif args.provider == "anthropic":
                essay_text = generate_anthropic(prompt)
            elif args.provider == "gemini":
                essay_text = generate_gemini(prompt)
            
            filename = get_next_filename(ai_dir)
            filepath = os.path.join(ai_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(essay_text.strip())
                
            # Append to labels.csv
            rel_path = f"ai/{filename}"
            with open(labels_file, 'a', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([rel_path, 1, f"api_{args.provider}", "Generated via script"])
                
            print(f"Saved to {rel_path}")
            
        except Exception as e:
            print(f"Error generating essay {i+1}: {e}")

if __name__ == "__main__":
    main()
