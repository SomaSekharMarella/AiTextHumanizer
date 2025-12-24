# AI Text Humanizer Tool ✨

A powerful tool that transforms AI-generated or formal text into natural, human-like writing. This tool uses advanced language models (Flan-T5) combined with grammar checking and style adjustment to create text that sounds authentically human.

## Features

- 🤖 **AI-Powered Paraphrasing**: Uses Flan-T5 models for intelligent text rewriting
- 🎨 **Tone Adjustment**: Choose from casual, friendly, formal, or persuasive tones
- ✍️ **Grammar & Fluency**: Automatic grammar correction using LanguageTool
- 📝 **Style Enhancement**: Adds contractions, natural expressions, and human-like phrasing
- 🔄 **Batch Processing**: Process multiple texts at once
- 🌐 **Web Interface**: Easy-to-use Streamlit web UI
- 🚀 **Local Processing**: Runs entirely on your machine (no API keys needed)

## Architecture

```
[User Input Text]
       ↓
[Text Preprocessing] → Sentence split, tokenize, normalize
       ↓
[Paraphrasing Model] → Flan-T5 rewrites sentences naturally
       ↓
[Tone & Style Adjuster] → Add contractions, adjust formality
       ↓
[Grammar & Fluency Checker] → LanguageTool corrects mistakes
       ↓
[Output Text] → Humanized, natural text
```

## Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (optional, but recommended for faster processing)
- At least 8GB RAM (16GB recommended for larger models)

### Setup

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data** (if not automatically downloaded):
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('punkt_tab')
   ```

## Usage

### Web UI (Recommended)

Launch the Streamlit web interface:

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

**Features in the UI:**
- Select different Flan-T5 model sizes (Base, Large, XL)
- Choose tone (casual, friendly, formal, persuasive)
- Toggle grammar checking
- Batch processing mode
- Download humanized text

### Command Line

You can also use the humanizer programmatically:

```python
from humanizer import create_humanizer

# Initialize the humanizer
humanizer = create_humanizer(model_name="google/flan-t5-large")

# Humanize text
text = "The cat is on the mat. It is sunny today."
humanized = humanizer.humanize(text, tone="casual")

print(f"Original: {text}")
print(f"Humanized: {humanized}")
```

### Advanced Usage

```python
from humanizer import TextHumanizer

# Create humanizer with custom settings
humanizer = TextHumanizer(
    model_name="google/flan-t5-large",
    device="cuda"  # or "cpu"
)

# Humanize with specific tone
result = humanizer.humanize(
    text="Your text here",
    tone="friendly",  # Options: casual, friendly, formal, persuasive
    use_grammar_check=True
)

# Batch processing
texts = [
    "First paragraph to humanize.",
    "Second paragraph to humanize."
]
results = humanizer.humanize_batch(texts, tone="casual")
```

## Model Options

The tool supports different Flan-T5 model sizes:

- **Flan-T5 Base**: Fastest, good quality, ~250MB
- **Flan-T5 Large**: Recommended balance, ~900MB
- **Flan-T5 XL**: Best quality, slower, ~3GB

Models are automatically downloaded from Hugging Face on first use.

## How It Works

1. **Preprocessing**: Splits text into sentences and normalizes formatting
2. **Humanization**: Uses Flan-T5 to rewrite each sentence with natural, human-like phrasing
3. **Tone Adjustment**: Applies contractions, casual expressions, and style modifications
4. **Grammar Check**: Runs LanguageTool to correct grammar and improve fluency
5. **Post-processing**: Combines sentences and ensures proper formatting

## Example

**Input:**
```
The cat is on the mat. It is sunny today. The weather is very pleasant.
```

**Output (casual tone):**
```
The cat's just chilling on the mat. It's a sunny day! The weather's really nice.
```

## Troubleshooting

### Text Not Humanizing

If the text isn't being humanized properly:

1. **Run the test script:**
   ```bash
   python test_humanizer.py
   ```
   This will show debug output and help identify the issue.

2. **Check if rule-based fallback works:**
   - Even if the model fails, contractions and style changes should still apply
   - Try different tones (casual usually works best)

3. **Try a different model:**
   - Use Flan-T5 Base instead of Large
   - Sometimes smaller models work better for this task

4. **See TROUBLESHOOTING.md** for detailed diagnosis steps

### Model Loading Issues

If you encounter memory errors:
- Use `google/flan-t5-base` instead of `-large` or `-xl`
- Ensure you have enough RAM/VRAM
- Close other applications using GPU memory

### LanguageTool Issues

If LanguageTool fails to initialize:
- Install Java (required for LanguageTool)
- The tool will still work without grammar checking

### Slow Processing

- Use a smaller model (Base instead of Large/XL)
- Process shorter texts
- Use GPU if available (automatically detected)

### Model Limitations

**Important:** Flan-T5 is not specifically trained for paraphrasing. It's an instruction-following model, which means:
- It may not always paraphrase perfectly
- The tool uses a hybrid approach: model + rule-based fallback
- Even if the model struggles, contractions and style changes will still apply

## Technical Details

- **Framework**: Hugging Face Transformers
- **Primary Model**: Google Flan-T5 (instruction-tuned for paraphrasing)
- **Grammar Tool**: LanguageTool Python API
- **Text Processing**: NLTK for sentence tokenization
- **UI Framework**: Streamlit

## Research & Evaluation

This tool is designed for:
- Improving readability and naturalness of AI-generated text
- Converting formal text to casual/human style
- Enhancing text fluency and grammar
- Research on AI text detection and humanization

## License

This project is open source. The models used (Flan-T5) are available under Apache 2.0 license.

## Contributing

Contributions are welcome! Areas for improvement:
- Support for additional models (BART, LLaMA 2)
- Better tone detection and adjustment
- AI detector-aware humanization
- Performance optimizations

## Acknowledgments

- Google for Flan-T5 models
- Hugging Face for the Transformers library
- LanguageTool for grammar checking
- Streamlit for the web framework

---

**Note**: This tool is designed for legitimate use cases like improving text readability and style. Always use AI tools responsibly and ethically.

