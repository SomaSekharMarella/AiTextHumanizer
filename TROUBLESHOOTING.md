# Troubleshooting Guide

## Issue: Text Not Humanizing

If the text is not being humanized properly, here are the fixes implemented and steps to diagnose:

### Fixes Applied

1. **Improved Prompt Engineering**
   - Added multiple prompt variations that work better with Flan-T5
   - Simplified prompts (Flan-T5 works better with shorter, direct instructions)
   - Added fallback prompts if first attempts fail

2. **Enhanced Rule-Based Fallback**
   - Comprehensive contraction mapping
   - Formal-to-casual word replacements
   - Natural expression substitutions
   - This ensures humanization even if the model fails

3. **Better Model Output Validation**
   - Checks if model output is meaningful
   - Measures similarity to detect if model just echoed input
   - Automatically falls back to rule-based if model output is poor

4. **Hybrid Approach**
   - Combines model output with rule-based enhancements
   - Applies style adjustments even when model works
   - Multiple layers of humanization

### How to Diagnose

1. **Run the test script:**
   ```bash
   python test_humanizer.py
   ```
   This will show you exactly what's happening at each step.

2. **Check Debug Output:**
   - The test script runs in debug mode
   - You'll see which prompts are tried
   - You'll see model outputs and similarity scores
   - You'll see when fallback is used

3. **Verify Model Loading:**
   - Check if model downloads successfully
   - Verify you have enough RAM/VRAM
   - Try a smaller model (Base instead of Large)

### Common Issues and Solutions

#### Issue: Model Returns Same Text

**Solution:**
- The rule-based fallback should handle this automatically
- Try different tones (casual works best)
- Use a smaller model (Base) which sometimes works better
- Check if contractions are being applied (they should be)

#### Issue: Model Not Loading

**Solutions:**
- Check internet connection (model downloads from Hugging Face)
- Try `google/flan-t5-base` (smaller, faster)
- Ensure you have enough disk space (~1GB for Base, ~3GB for Large)
- Check if transformers library is installed correctly

#### Issue: Slow Processing

**Solutions:**
- Use Flan-T5 Base instead of Large/XL
- Process shorter texts
- Disable grammar check temporarily
- Use GPU if available (automatically detected)

#### Issue: Poor Quality Output

**Solutions:**
- Try different tones
- The rule-based system should still apply contractions and style changes
- Consider that Flan-T5 may have limitations for paraphrasing
- For better results, consider using a model specifically fine-tuned for paraphrasing

### Testing the Fixes

Run this to verify everything works:

```python
from humanizer import create_humanizer

# Test with debug mode
humanizer = create_humanizer(debug=True)

text = "The cat is on the mat. It is sunny today."
result = humanizer.humanize(text, tone="casual")

print(f"Original: {text}")
print(f"Result: {result}")
print(f"Changed: {text != result}")
```

You should see:
- Model attempts with different prompts
- Rule-based fallback if needed
- Final output with contractions and style changes

### Expected Behavior

Even if the model doesn't paraphrase well, you should still see:
- Contractions applied ("it is" → "it's")
- Formal words replaced ("very" → "really" in casual tone)
- Style adjustments

If you see NO changes at all, there may be an issue with:
- Model not loading
- Text preprocessing failing
- Rule-based system not running

### Next Steps if Still Not Working

1. **Check the test output** - `python test_humanizer.py` will show you exactly where it's failing

2. **Try rule-based only:**
   ```python
   humanizer = create_humanizer()
   result = humanizer._rule_based_humanize("It is very important.", tone="casual")
   # Should output: "It's really important."
   ```

3. **Check model output directly:**
   ```python
   humanizer = create_humanizer(debug=True)
   result = humanizer.humanize_sentence("The cat is on the mat.", tone="casual")
   # Check debug output to see what model returns
   ```

4. **Consider alternative models:**
   - The code supports any Seq2Seq model from Hugging Face
   - You could try: `facebook/bart-large`, `t5-base`, etc.
   - Note: These may require different prompt formats

### Model Limitations

**Flan-T5 is not specifically trained for paraphrasing.** It's an instruction-following model, which means:
- It may not always paraphrase well
- It might echo the input sometimes
- Quality varies by prompt

**This is why we have:**
- Multiple prompt strategies
- Rule-based fallback system
- Style adjustments that always run

The combination ensures humanization happens even if the model struggles.

