"""
Test script to debug and verify the humanizer is working
"""

from humanizer import create_humanizer

def test_humanizer():
    print("=" * 70)
    print("AI Text Humanizer - Debug Test")
    print("=" * 70)
    
    # Initialize with debug mode
    print("\n[1] Initializing humanizer with debug mode...")
    humanizer = create_humanizer(model_name="google/flan-t5-large", debug=True)
    
    # Test cases
    test_cases = [
        {
            "text": "The cat is on the mat.",
            "tone": "casual",
            "expected_change": True
        },
        {
            "text": "It is sunny today. The weather is very pleasant.",
            "tone": "casual",
            "expected_change": True
        },
        {
            "text": "I would like to inform you that the meeting has been scheduled.",
            "tone": "friendly",
            "expected_change": True
        },
        {
            "text": "The implementation will result in improvements.",
            "tone": "casual",
            "expected_change": True
        }
    ]
    
    print("\n[2] Testing humanization...")
    print("-" * 70)
    
    for i, test in enumerate(test_cases, 1):
        print(f"\nTest Case {i}:")
        print(f"Tone: {test['tone']}")
        print(f"Original: {test['text']}")
        
        print("\nProcessing...")
        result = humanizer.humanize(test['text'], tone=test['tone'], use_grammar_check=False)
        
        print(f"\nResult: {result}")
        
        # Check if it changed
        changed = result.lower() != test['text'].lower()
        similarity = len(set(result.lower().split()) & set(test['text'].lower().split())) / max(len(result.split()), len(test['text'].split()), 1)
        
        print(f"\nChanged: {changed}")
        print(f"Similarity: {similarity:.2%}")
        
        if changed:
            print("✓ Text was humanized!")
        else:
            print("⚠ Text was not changed - this might indicate an issue")
        
        print("-" * 70)
    
    print("\n[3] Testing rule-based fallback...")
    print("-" * 70)
    
    # Test rule-based humanization directly
    test_sentence = "It is very important that you do not forget this."
    print(f"Original: {test_sentence}")
    
    rule_based = humanizer._rule_based_humanize(test_sentence, tone="casual")
    print(f"Rule-based: {rule_based}")
    
    if rule_based != test_sentence:
        print("✓ Rule-based humanization is working!")
    else:
        print("⚠ Rule-based humanization didn't change the text")
    
    print("\n" + "=" * 70)
    print("Test complete!")
    print("=" * 70)

if __name__ == "__main__":
    test_humanizer()

