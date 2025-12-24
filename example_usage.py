"""
Example usage of the AI Text Humanizer Tool
"""

from humanizer import create_humanizer

def main():
    print("=" * 60)
    print("AI Text Humanizer - Example Usage")
    print("=" * 60)
    
    # Initialize the humanizer
    print("\n[1/4] Initializing Text Humanizer...")
    print("(This may take a minute to download the model on first run)")
    humanizer = create_humanizer(model_name="google/flan-t5-large")
    print("✓ Humanizer ready!\n")
    
    # Example texts
    examples = [
        {
            "text": "The cat is on the mat. It is sunny today. The weather is very pleasant.",
            "tone": "casual",
            "description": "Simple casual example"
        },
        {
            "text": "I would like to inform you that the meeting has been scheduled for tomorrow. Please ensure that you are available at that time.",
            "tone": "friendly",
            "description": "Formal to friendly conversion"
        },
        {
            "text": "The implementation of this solution will result in significant improvements to the overall system performance.",
            "tone": "casual",
            "description": "Technical text humanization"
        }
    ]
    
    # Process each example
    for i, example in enumerate(examples, 1):
        print(f"\n[Example {i}] {example['description']}")
        print(f"Tone: {example['tone']}")
        print("-" * 60)
        print(f"Original:\n{example['text']}\n")
        
        humanized = humanizer.humanize(
            example['text'],
            tone=example['tone'],
            use_grammar_check=True
        )
        
        print(f"Humanized:\n{humanized}\n")
        print("=" * 60)
    
    # Batch processing example
    print("\n[Batch Processing Example]")
    print("-" * 60)
    batch_texts = [
        "The first paragraph needs to be humanized.",
        "The second paragraph also requires humanization.",
        "The third paragraph is the final one in this batch."
    ]
    
    print("Original texts:")
    for i, text in enumerate(batch_texts, 1):
        print(f"{i}. {text}")
    
    print("\nProcessing batch...")
    results = humanizer.humanize_batch(batch_texts, tone="casual")
    
    print("\nHumanized texts:")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result}")
    
    print("\n" + "=" * 60)
    print("Example usage complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

