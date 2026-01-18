# AI Text Humanizer - Debugging Guide for AI Assistant

## 🚨 CRITICAL PROBLEM

**Issue:** Despite implementing a sophisticated 5-stage academic pipeline, the tool still produces **98% similarity** between input and output text.

**Expected:** 20-40% similarity (structural changes, different word choices)

**Actual:** 98% similarity (essentially identical text)

---

## 📋 What This Application Does

This is an **AI Text Humanization Tool** that transforms AI-generated text into natural, human-like writing. The goal is to achieve low similarity (<50%) while preserving meaning, making the text pass AI detection tools like Turnitin.

**Success Criteria:**
- ✅ Preserve meaning (all facts/claims correct)
- ✅ Structural difference (different sentence/paragraph order)
- ✅ Low surface overlap (<50% word similarity)
- ✅ Natural flow (human-like, not AI-polished)
- ✅ Detector evasion (passes AI detection)

**Current Status:** ❌ FAILING - Getting 98% similarity instead of <50%

---

## 🏗️ Current Implementation: 5-Stage Academic Pipeline

We've implemented the academic pipeline exactly as described in research papers:

### Pipeline Architecture

```
Input Text
    ↓
[Stage 1: Semantic Decomposition]
    ↓ Extract ideas as bullet points (no original phrasing)
    ↓
[Stage 2: Idea Reorganization]
    ↓ Shuffle/reorder bullet points (change logical flow)
    ↓
[Stage 3: Text Regeneration]
    ↓ Write fresh text from outline ONLY (never sees original text!)
    ↓
[Stage 4: Human-Style Polishing]
    ↓ Add hedges, variety, imperfections, burstiness
    ↓
[Stage 5: Validation & Iteration]
    ↓ Check similarity, retry if >70%
    ↓
Output Text (Still 98% similar - PROBLEM!)
```

### Stage Details

#### Stage 1: Semantic Decomposition
**Purpose:** Extract core ideas without copying original phrasing

**Implementation:**
```python
extraction_prompt = """Read the following passage and extract its key points as bullet items in your own words. 

CRITICAL: Do NOT copy any full sentences from the original. Convert the ideas into abstract bullet points only.

Original passage:
{text}

Key ideas (as bullet points, in your own words):"""
```

**What happens:** GPT extracts ideas as bullet points (should work)

#### Stage 2: Idea Reorganization
**Purpose:** Shuffle and reorder ideas to change structure

**Implementation:**
```python
reorder_prompt = """Here are the main points from a text. Reorganize them into a logical but different order suitable for explaining the topic.

You can:
- Shuffle the order
- Merge some points together
- Split complex points
- Change the logical flow

Original points:
{ideas}

Reorganized points (same ideas, different order/structure):"""
```

**What happens:** GPT reorders bullet points (should work)

#### Stage 3: Text Regeneration
**Purpose:** Write fresh text from outline ONLY (crucial - never sees original!)

**Implementation:**
```python
regenerate_prompt = """Using the bullet points below, write a coherent {tone} paragraph that explains these ideas.

CRITICAL RULES:
- Use ONLY the bullet points below - do NOT refer to any original text
- Vary sentence lengths significantly (some very short, some very long)
- Use natural phrasing as a human expert would
- Include varied sentence beginnings
- Avoid AI template phrases

Bullet points to write about:
{reordered_ideas}

Paragraph (write fresh text based only on these points):"""
```

**Parameters:**
- Temperature: 0.9
- Max tokens: 600
- Frequency penalty: 0.3
- Presence penalty: 0.2

**What happens:** GPT should write fresh text, but may be copying structure from earlier stages

#### Stage 4: Human-Style Polishing
**Purpose:** Add final human touches (hedges, variety, imperfections)

**Implementation:**
```python
polish_prompt = """Refine this paragraph to sound more human and natural while keeping it {tone}:

- Add slight hedges and qualifiers ("might", "suggests", "appears to")
- Vary sentence starts even more
- Add small natural imperfections
- Ensure sentence length variety (burstiness)
- Use some purposeful mild redundancy

Current text:
{regenerated}

Polished version (more human-like, same meaning):"""
```

**What happens:** GPT polishes the already-written text (may not change much)

#### Stage 5: Validation & Iteration
**Purpose:** Check similarity and retry if too high

**Implementation:**
```python
def _calculate_similarity(self, text1: str, text2: str) -> float:
    """Calculate word-based similarity between two texts (0-1 scale)."""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    
    return intersection / union if union > 0 else 0.0  # Jaccard similarity
```

**Retry Logic:**
- If similarity > 70%, retry with stricter instructions
- Temperature increased to 0.95
- Higher frequency/presence penalties

**What happens:** Still getting 98% similarity even after retry

---

## 🔍 Debugging Analysis

### Why Stage 3 Might Be Failing

**Problem 1: Model Memory Between Stages**
- GPT might be remembering the original text from Stage 1
- Even though Stage 3 prompt says "don't use original", the model saw it earlier
- LLMs can retain context across conversations

**Problem 2: Bullet Points Too Similar to Original**
- If Stage 1 extracts ideas using similar phrasing to original
- Then Stage 3 uses those similar phrases
- Result: Output still similar to input

**Problem 3: Insufficient Variation Instructions**
- Temperature 0.9 might not be high enough
- Model might be too conservative
- Need more explicit "be different" instructions

**Problem 4: Similarity Calculation Method**
- Jaccard similarity might not be best metric
- Word overlap doesn't capture structural differences
- Might need semantic similarity check

**Problem 5: Validation Happens Too Late**
- We only check similarity at the end
- Each stage should validate its output
- Stage 3 output might already be too similar

---

## 💻 Code Structure

### Main Humanization Method

**File:** `humanizer.py`

**Method:** `_humanize_with_openai(text: str, tone: str) -> str`

**Lines:** 157-338 (approximately)

**Flow:**
1. Stage 1: Extract ideas (Lines ~175-195)
2. Stage 2: Reorder ideas (Lines ~197-220)
3. Stage 3: Regenerate text (Lines ~222-265)
4. Stage 4: Polish text (Lines ~267-300)
5. Stage 5: Validate & retry (Lines ~302-338)

### Similarity Calculation

**Method:** `_calculate_similarity(text1: str, text2: str) -> float`

**Implementation:** Jaccard similarity (word overlap)

**Formula:** `intersection(words1, words2) / union(words1, words2)`

**Potential Issues:**
- Doesn't account for word order
- Doesn't check semantic similarity
- Only checks word overlap, not structure

---

## 🧪 Test Case Example

**Input Text:**
```
"Our analysis of dataset X demonstrates a significant increase in Y. This suggests that the intervention had the intended effect. Therefore, future studies should consider Z."
```

**Expected Output (Good):**
```
"When we looked closely at dataset X, we saw that Y increased quite a bit – much more than expected. Interestingly, this rise implies the intervention worked as planned. Going forward, it would be worth examining Z in more detail."
```
**Similarity:** ~30-40% ✅

**Actual Output (Bad - What we're getting):**
```
"Our analysis of dataset X demonstrates a significant increase in Y. This suggests that the intervention had the intended effect. Therefore, future studies should consider Z."
```
**Similarity:** 98% ❌

---

## 🔧 What Has Been Tried

### ✅ Implemented
1. 5-stage academic pipeline (exactly as described in research)
2. Idea extraction (bullet points)
3. Idea reorganization (shuffling)
4. Text regeneration without original text
5. Human-style polishing
6. Similarity validation
7. Retry logic for high similarity

### ❌ Not Working
- Still getting 98% similarity
- Output is essentially identical to input
- Structure not changing significantly

### ⚠️ Suspected Issues
1. **Model Context Leakage:** GPT remembering original text from Stage 1 when doing Stage 3
2. **Bullet Points Too Similar:** Extracted ideas too close to original phrasing
3. **Temperature Too Low:** 0.9 might not create enough variation
4. **Validation Too Late:** Should check after each stage, not just at end
5. **Similarity Metric:** Jaccard might not be best for this use case

---

## 💡 Potential Solutions to Investigate

### Solution 1: Use Separate API Calls (No Context Sharing)
**Problem:** Stages might share context, model remembers original text

**Fix:** 
- Use completely separate OpenAI client instances
- Clear context between stages
- Or use different models for different stages

### Solution 2: Make Bullet Points More Abstract
**Problem:** Stage 1 extracts ideas too literally

**Fix:**
- Use stronger prompt: "Convert to abstract concepts, use completely different words"
- Forbid any overlap between bullet points and original
- Add validation: check if bullet points are too similar to original

### Solution 3: Higher Variation Parameters
**Problem:** Temperature 0.9 might not be high enough

**Fix:**
- Increase Stage 3 temperature to 1.0-1.2
- Increase frequency/presence penalties
- Add explicit "be creative, use different words" instruction

### Solution 4: Validation After Each Stage
**Problem:** We only check similarity at the end

**Fix:**
- After Stage 1: Check if bullet points differ from original
- After Stage 2: Verify reordering actually changed structure
- After Stage 3: Check similarity immediately, reject if >50%
- Reject and retry each stage independently

### Solution 5: Different Similarity Metric
**Problem:** Jaccard only checks word overlap

**Fix:**
- Use semantic embeddings (Sentence-BERT, OpenAI embeddings)
- Check sentence structure similarity
- Check paragraph organization similarity
- Use multiple metrics together

### Solution 6: Force Structural Changes Programmatically
**Problem:** Relying entirely on GPT to change structure

**Fix:**
- After Stage 3, programmatically check sentence order
- If sentences match original order, force reorder
- Split/merge sentences if structure too similar
- Add explicit restructuring step before Stage 4

### Solution 7: Few-Shot Examples
**Problem:** GPT doesn't have examples of good humanization

**Fix:**
- Provide examples in prompts showing:
  - Before: "Our analysis shows..."
  - After: "When we dug into the data..."
- Show examples with low similarity
- Demonstrate burstiness and varied structures

### Solution 8: Multiple Independent Rewrites, Then Select Best
**Problem:** Single attempt might not work

**Fix:**
- Generate 3-5 different versions in Stage 3
- Calculate similarity for each
- Select the one with lowest similarity
- If all >70%, try different approach

---

## 📊 Technical Details

### OpenAI API Calls

**Model Used:** GPT-3.5-turbo or GPT-4 (user selectable)

**Total API Calls Per Humanization:**
- Stage 1: 1 call (extraction)
- Stage 2: 1 call (reordering)
- Stage 3: 1 call (regeneration)
- Stage 4: 1 call (polishing)
- Stage 5: 0-1 calls (retry if needed)
- **Total: 4-5 calls per text**

**Cost:** ~$0.002-0.01 per text (depending on length)

### Token Usage

- Stage 1: ~100-200 tokens (extraction)
- Stage 2: ~100-200 tokens (reordering)
- Stage 3: ~200-600 tokens (regeneration - max 600)
- Stage 4: ~200-700 tokens (polishing - max 700)
- **Total: ~600-1700 tokens per humanization**

### Similarity Calculation

**Current Method:** Jaccard similarity (word overlap)

**Formula:**
```python
similarity = intersection(word_set_1, word_set_2) / union(word_set_1, word_set_2)
```

**Example:**
- Original: {"analysis", "shows", "increase", "Y"}
- Output: {"analysis", "demonstrates", "increase", "Y"}
- Intersection: {"analysis", "increase", "Y"} = 3
- Union: {"analysis", "shows", "increase", "Y", "demonstrates"} = 5
- Similarity: 3/5 = 60%

**Problem:** This doesn't capture structural similarity or semantic similarity.

---

## 🎯 Questions for AI Assistant

When analyzing this problem, please answer:

1. **Why is the 5-stage pipeline still producing 98% similarity despite isolating the original text?**

2. **Is there context leakage between OpenAI API calls? Can GPT "remember" the original text from Stage 1 when generating in Stage 3?**

3. **Should we use completely separate API sessions for each stage to prevent context sharing?**

4. **Is the similarity calculation method (Jaccard word overlap) appropriate for detecting structural changes?**

5. **How can we force GPT to extract more abstract ideas in Stage 1 (not just rephrase sentences)?**

6. **Should we validate and reject outputs after each stage, not just at the end?**

7. **What temperature and parameter settings would force maximum variation in Stage 3?**

8. **Would using few-shot examples help GPT understand what low-similarity humanization looks like?**

9. **Should we generate multiple candidate outputs and select the one with lowest similarity?**

10. **Is there a better similarity metric that captures both lexical AND structural differences?**

11. **Can we programmatically force structural changes (sentence reordering, merging, splitting) after Stage 3?**

12. **Would using embeddings (semantic similarity) give us better validation than word overlap?**

---

## 🔬 Debugging Instructions

### How to Test

1. **Run the application:**
   ```bash
   streamlit run app.py
   ```

2. **Enable debug mode** (if available) or check console output

3. **Test with simple text:**
   ```
   "Our analysis of dataset X demonstrates a significant increase in Y."
   ```

4. **Check outputs:**
   - What does Stage 1 extract? (bullet points)
   - How does Stage 2 reorder them?
   - What does Stage 3 generate?
   - What similarity is calculated?
   - Does Stage 5 retry trigger?

5. **Compare:**
   - Input vs Output word-by-word
   - Sentence structure
   - Paragraph organization

### Expected Behavior

- **Stage 1:** Should extract ideas without copying original sentences
- **Stage 2:** Should change order/structure of bullet points
- **Stage 3:** Should write fresh text that differs significantly from original
- **Stage 4:** Should add hedges/variety but not drastically change structure
- **Stage 5:** Should catch high similarity and retry

### Actual Behavior (Problem)

- **Stage 1:** May extract ideas too literally
- **Stage 2:** May not change structure enough
- **Stage 3:** **Writing text too similar to original (MAIN PROBLEM)**
- **Stage 4:** Polishing similar text doesn't help
- **Stage 5:** Catches high similarity but retry still fails

---

## 📁 Key Files

1. **`humanizer.py`** - Core implementation (831 lines)
   - `_humanize_with_openai()` - 5-stage pipeline (Lines ~157-338)
   - `_calculate_similarity()` - Similarity metric

2. **`app.py`** - Streamlit UI (260 lines)

3. **`requirements.txt`** - Dependencies

---

## 🎯 Success Criteria

The tool will be considered fixed when:

1. ✅ Similarity drops from 98% to <50% (ideally 20-40%)
2. ✅ Sentence structure visibly different from original
3. ✅ Word choices significantly different (not just synonyms)
4. ✅ Paragraph organization changed
5. ✅ Text still preserves original meaning
6. ✅ Passes AI detection tools

**Current Status:** ❌ All criteria failing - still at 98% similarity

---

## 🚀 Next Steps for AI Assistant

Please analyze this pipeline and suggest:

1. **Root cause analysis:** Why is Stage 3 producing similar text despite not seeing original?

2. **Specific fixes:** Concrete code changes or prompt modifications

3. **Better validation:** How to catch high similarity earlier and force retry

4. **Alternative approaches:** Different strategies if this pipeline fundamentally won't work

5. **Testing recommendations:** How to verify fixes work

---

**Last Updated:** After implementing 5-stage pipeline
**Status:** Pipeline implemented but still producing 98% similarity
**Priority:** CRITICAL - Core functionality broken
**Next Action:** AI analysis needed to identify root cause
