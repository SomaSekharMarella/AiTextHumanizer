"""
Quick test to verify the humanizer always makes changes
"""

from humanizer import create_humanizer

print("=" * 60)
print("Quick Test - Verifying Humanizer Always Makes Changes")
print("=" * 60)

humanizer = create_humanizer(debug=True)

test_cases = [
    "The cat is on the mat.",
    "It is sunny today.",
    "The weather is very pleasant.",
    "I would like to inform you.",
    "The implementation will result in improvements."
]

print("\nTesting that ALL sentences get humanized...\n")

all_changed = True
for i, text in enumerate(test_cases, 1):
    print(f"\nTest {i}: {text}")
    result = humanizer.humanize(text, tone="casual", use_grammar_check=False)
    print(f"Result: {result}")
    
    changed = result.lower().strip() != text.lower().strip()
    if changed:
        print("✓ CHANGED")
    else:
        print("✗ NOT CHANGED - THIS IS A PROBLEM!")
        all_changed = False

print("\n" + "=" * 60)
if all_changed:
    print("✓ SUCCESS: All sentences were humanized!")
else:
    print("✗ FAILURE: Some sentences were not changed")
print("=" * 60)

