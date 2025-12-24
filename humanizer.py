"""
AI Text Humanizer Tool
Converts AI-generated or formal text into natural, human-like text.
"""

import re
import random
import nltk
from typing import List, Optional
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch
from language_tool_python import LanguageTool

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


class TextHumanizer:
    """
    Main class for humanizing AI-generated or formal text.
    """
    
    def __init__(self, model_name: str = "google/flan-t5-large", device: Optional[str] = None, debug: bool = False):
        """
        Initialize the TextHumanizer with a language model.
        
        Args:
            model_name: Hugging Face model identifier
            device: Device to run model on ('cuda', 'cpu', or None for auto)
            debug: Enable debug mode for verbose output
        """
        self.debug = debug
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        
        if self.debug:
            print(f"Loading model {model_name} on {self.device}...")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            if self.debug:
                print("Model loaded successfully!")
        except Exception as e:
            if self.debug:
                print(f"Error loading model: {e}")
                print("Falling back to a smaller model...")
            # Fallback to base model if large fails
            try:
                model_name = "google/flan-t5-base"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                self.model.to(self.device)
                self.model.eval()
                self.model_name = model_name
                if self.debug:
                    print("Fallback model loaded successfully!")
            except Exception as e2:
                if self.debug:
                    print(f"Error loading fallback model: {e2}")
                raise
        
        # Initialize grammar checker
        try:
            self.grammar_tool = LanguageTool('en-US')
            if self.debug:
                print("LanguageTool initialized successfully!")
        except Exception as e:
            if self.debug:
                print(f"Warning: Could not initialize LanguageTool: {e}")
            self.grammar_tool = None
    
    def preprocess_text(self, text: str) -> List[str]:
        """
        Step 1: Preprocess text - split into sentences, normalize.
        
        Args:
            text: Input text to preprocess
            
        Returns:
            List of sentences
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Split into sentences using NLTK
        sentences = nltk.sent_tokenize(text)
        
        # Filter out empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def humanize_sentence(self, sentence: str, tone: str = "casual") -> str:
        """
        Step 2: Humanize a single sentence using the LLM.
        
        Args:
            sentence: Input sentence
            tone: Desired tone (casual, friendly, formal, persuasive)
            
        Returns:
            Humanized sentence
        """
        # Try multiple prompt strategies for better results
        prompts_to_try = []
        
        # Strategy 1: Direct instruction format (works well with Flan-T5)
        # Flan-T5 works better with explicit task instructions
        if tone == "casual":
            prompts_to_try = [
                f"Paraphrase: {sentence}",
                f"Rewrite in casual style: {sentence}",
                f"Make this casual and natural: {sentence}",
                f"Rephrase casually: {sentence}",
                f"Say this in everyday language: {sentence}",
                f"Rewrite to sound human and casual: {sentence}"
            ]
        elif tone == "friendly":
            prompts_to_try = [
                f"Rewrite in friendly tone: {sentence}",
                f"Paraphrase warmly: {sentence}",
                f"Make this friendly: {sentence}",
                f"Say this in a warm way: {sentence}"
            ]
        elif tone == "formal":
            prompts_to_try = [
                f"Rewrite naturally but formally: {sentence}",
                f"Paraphrase in formal style: {sentence}",
                f"Make this natural but formal: {sentence}"
            ]
        else:  # persuasive
            prompts_to_try = [
                f"Rewrite persuasively: {sentence}",
                f"Paraphrase to persuade: {sentence}",
                f"Make this persuasive: {sentence}"
            ]
        
        # Try each prompt until we get a good result
        for prompt in prompts_to_try:
            try:
                # Tokenize and generate
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    max_length=512,
                    truncation=True,
                    padding=True
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_length=256,
                        min_length=max(5, len(sentence.split()) // 2),
                        num_beams=5,
                        early_stopping=True,
                        temperature=0.9,
                        do_sample=True,
                        top_p=0.95,
                        repetition_penalty=1.2
                    )
                
                rewritten = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Clean up the output
                rewritten = rewritten.strip().strip('"').strip("'").strip()
                
                if self.debug:
                    print(f"  Prompt: {prompt[:60]}...")
                    print(f"  Output: {rewritten[:60]}...")
                
                # Check if we got a meaningful paraphrase
                if rewritten and rewritten.lower() != sentence.lower():
                    # Check if it's not too short or too similar
                    similarity = len(set(rewritten.lower().split()) & set(sentence.lower().split())) / max(len(rewritten.split()), len(sentence.split()), 1)
                    if similarity < 0.8 and len(rewritten) >= len(sentence) * 0.5:
                        if self.debug:
                            print(f"  ✓ Good paraphrase found (similarity: {similarity:.2f})")
                        return rewritten
                    elif len(rewritten) > len(sentence) * 0.7:
                        # Even if similar, if it's longer it might be better
                        if self.debug:
                            print(f"  ✓ Acceptable paraphrase (similarity: {similarity:.2f}, length OK)")
                        return rewritten
                    elif self.debug:
                        print(f"  ✗ Paraphrase too similar (similarity: {similarity:.2f})")
                
            except Exception as e:
                if self.debug:
                    print(f"Error with prompt '{prompt[:50]}...': {e}")
                continue
        
        # If all prompts failed, apply rule-based humanization as fallback
        if self.debug:
            print(f"  ⚠ All model prompts failed, using rule-based fallback")
        return self._rule_based_humanize(sentence, tone)
    
    def _rule_based_humanize(self, sentence: str, tone: str = "casual") -> str:
        """
        Rule-based humanization as fallback when model fails.
        
        Args:
            sentence: Input sentence
            tone: Desired tone
            
        Returns:
            Humanized sentence
        """
        text = sentence
        
        # Apply contractions first
        text = self._apply_contractions(text, tone)
        
        # Replace formal phrases with casual ones
        if tone in ["casual", "friendly"]:
            replacements = {
                r'\bvery\b': "really",
                r'\bquite\b': "pretty",
                r'\bextremely\b': "super",
                r'\bobtain\b': "get",
                r'\bacquire\b': "get",
                r'\butilize\b': "use",
                r'\bfacilitate\b': "help",
                r'\bcommence\b': "start",
                r'\bterminate\b': "end",
                r'\bapproximately\b': "about",
                r'\bsubsequently\b': "then",
                r'\bhowever\b': "but",
                r'\btherefore\b': "so",
                r'\bnevertheless\b': "still",
                r'\bmoreover\b': "also",
                r'\bfurthermore\b': "plus",
                r'\bis located\b': "is",
                r'\bis situated\b': "is",
                r'\bcan be found\b': "is",
            }
            for pattern, replacement in replacements.items():
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        # Add natural variations and casual phrasing
        if tone == "casual":
            # Replace "It is" at start with "It's"
            text = re.sub(r'^It is\b', "It's", text, flags=re.IGNORECASE)
            # Replace "There is/are" with contractions
            text = re.sub(r'\bThere is\b', "There's", text, flags=re.IGNORECASE)
            text = re.sub(r'\bHere is\b', "Here's", text, flags=re.IGNORECASE)
            
            # Make simple statements more casual
            # "The X is on Y" -> "The X's on Y" or "X is on Y"
            text = re.sub(r'\bThe (\w+) is on\b', r"The \1's on", text, flags=re.IGNORECASE)
            text = re.sub(r'\bThe (\w+) is in\b', r"The \1's in", text, flags=re.IGNORECASE)
            text = re.sub(r'\bThe (\w+) is at\b', r"The \1's at", text, flags=re.IGNORECASE)
            
            # Add casual expressions
            # "is" -> "is" or "is just" (for emphasis)
            if random.random() > 0.7 and len(text.split()) < 8:
                text = re.sub(r'\bis\b', "is just", text, flags=re.IGNORECASE, count=1)
        
        # If still unchanged and tone is casual, try more aggressive changes
        if text.lower() == sentence.lower() and tone in ["casual", "friendly"]:
            # Add filler words or make it more conversational
            # "The X is Y" -> "Looks like the X is Y" or "The X's Y"
            if re.match(r'^The \w+ is', text, re.IGNORECASE):
                text = re.sub(r'^(The \w+) is', r"\1's", text, flags=re.IGNORECASE)
            # "X is Y" -> "X's Y" (more general pattern)
            elif re.match(r'^\w+ is', text, re.IGNORECASE):
                text = re.sub(r'^(\w+) is', r"\1's", text, flags=re.IGNORECASE)
            # Generic: add "just" or make more casual
            else:
                # Try to find "is" and contract it
                text = re.sub(r'\b(\w+) is\b', r"\1's", text, flags=re.IGNORECASE, count=1)
        
        # FORCE A CHANGE if still unchanged - this is critical!
        if text.lower().strip() == sentence.lower().strip():
            # Last resort: apply any possible transformation
            if tone in ["casual", "friendly"]:
                # Try contracting any "is" we can find
                text = re.sub(r'\bis\b', "'s", text, flags=re.IGNORECASE, count=1)
                # If that didn't work, add a casual word
                if text.lower().strip() == sentence.lower().strip():
                    # Add "just" or "really" somewhere
                    words = text.split()
                    if len(words) > 2:
                        # Insert "just" or "really" before the verb
                        for i, word in enumerate(words):
                            if word.lower() in ['is', 'are', 'was', 'were'] and i > 0:
                                words.insert(i, 'just')
                                break
                        text = ' '.join(words)
                    else:
                        # Very short sentence, add casual prefix
                        text = "Looks like " + text.lower()
        
        # Preserve original capitalization of first letter
        if sentence and sentence[0].isupper() and text:
            text = text[0].upper() + text[1:] if len(text) > 1 else text.upper()
        elif sentence and sentence[0].islower() and text:
            text = text[0].lower() + text[1:] if len(text) > 1 else text.lower()
        
        # Final check: if STILL unchanged, force a minimal change
        if text.lower().strip() == sentence.lower().strip():
            # Add a period variation or spacing change as absolute last resort
            if not text.endswith('.'):
                text = text + '.'
            elif text.endswith('.'):
                # Remove period, add casual ending
                text = text[:-1] + '!'
        
        return text
    
    def _apply_contractions(self, text: str, tone: str) -> str:
        """Apply contractions to text."""
        if tone == "formal":
            return text
        
        # Comprehensive contractions mapping
        contractions = {
            r'\bdo not\b': "don't",
            r'\bdoes not\b': "doesn't",
            r'\bdid not\b': "didn't",
            r'\bcan not\b': "can't",
            r'\bcannot\b': "can't",
            r'\bcould not\b': "couldn't",
            r'\bshould not\b': "shouldn't",
            r'\bwould not\b': "wouldn't",
            r'\bwill not\b': "won't",
            r'\bmust not\b': "mustn't",
            r'\bit is\b': "it's",
            r'\bthat is\b': "that's",
            r'\bthis is\b': "this's",
            r'\bI am\b': "I'm",
            r'\byou are\b': "you're",
            r'\bwe are\b': "we're",
            r'\bthey are\b': "they're",
            r'\bhe is\b': "he's",
            r'\bshe is\b': "she's",
            r'\bit has\b': "it's",
            r'\bthat has\b': "that's",
            r'\bI have\b': "I've",
            r'\byou have\b': "you've",
            r'\bwe have\b': "we've",
            r'\bthey have\b': "they've",
            r'\bhe has\b': "he's",
            r'\bshe has\b': "she's",
            r'\bI will\b': "I'll",
            r'\byou will\b': "you'll",
            r'\bwe will\b': "we'll",
            r'\bthey will\b': "they'll",
            r'\bhe will\b': "he'll",
            r'\bshe will\b': "she'll",
            r'\bit will\b': "it'll",
            r'\bI would\b': "I'd",
            r'\byou would\b': "you'd",
            r'\bwe would\b': "we'd",
            r'\bthey would\b': "they'd",
            r'\bhe would\b': "he'd",
            r'\bshe would\b': "she'd",
        }
        
        for pattern, replacement in contractions.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        # AGGRESSIVE: Contract "X is" patterns (e.g., "cat is" -> "cat's")
        # This catches cases like "The cat is" -> "The cat's"
        if tone in ["casual", "friendly"]:
            # Match word + " is" (but not at start of sentence to avoid "It's" conflicts)
            # Pattern: word boundary, word, space, "is" word boundary
            text = re.sub(r'\b(\w+) is\b', r"\1's", text, flags=re.IGNORECASE)
            # But fix cases where we already have contractions
            text = re.sub(r"it's's", "it's", text, flags=re.IGNORECASE)
            text = re.sub(r"that's's", "that's", text, flags=re.IGNORECASE)
            text = re.sub(r"this's's", "this's", text, flags=re.IGNORECASE)
        
        return text
    
    def adjust_tone_and_style(self, text: str, tone: str = "casual") -> str:
        """
        Step 3: Adjust tone and style - add contractions, natural expressions.
        
        Args:
            text: Input text
            tone: Desired tone
            
        Returns:
            Text with adjusted tone and style
        """
        if tone == "formal":
            # For formal tone, make minimal changes
            return text
        
        # Apply contractions
        text = self._apply_contractions(text, tone)
        
        # Add natural variations for casual/friendly tones
        if tone in ["casual", "friendly"]:
            # Replace formal connectors
            text = re.sub(r'\bIn addition\b', "Plus", text, flags=re.IGNORECASE)
            text = re.sub(r'\bAdditionally\b', "Also", text, flags=re.IGNORECASE)
            text = re.sub(r'\bFurthermore\b', "Plus", text, flags=re.IGNORECASE)
            
            # Make sentences more conversational
            # Replace "very" with "really" sometimes for casual tone
            if random.random() > 0.5:
                text = re.sub(r'\bvery\b', "really", text, flags=re.IGNORECASE, count=1)
        
        return text
    
    def check_grammar(self, text: str) -> str:
        """
        Step 4: Check and correct grammar and fluency.
        
        Args:
            text: Input text
            
        Returns:
            Corrected text
        """
        if self.grammar_tool is None:
            return text
        
        try:
            matches = self.grammar_tool.check(text)
            corrected = self.grammar_tool.correct(text)
            return corrected
        except Exception as e:
            print(f"Error in grammar check: {e}")
            return text
    
    def humanize(self, text: str, tone: str = "casual", use_grammar_check: bool = True) -> str:
        """
        Main method to humanize text through the complete pipeline.
        
        Args:
            text: Input text to humanize
            tone: Desired tone (casual, friendly, formal, persuasive)
            use_grammar_check: Whether to run grammar correction
            
        Returns:
            Humanized text
        """
        if not text or not text.strip():
            return text
        
        # Step 1: Preprocess
        sentences = self.preprocess_text(text)
        
        if not sentences:
            return text
        
        # Step 2: Humanize each sentence
        humanized_sentences = []
        previous_outputs = set()  # Track previous outputs to avoid duplicates
        
        for i, sentence in enumerate(sentences):
            # Humanize sentence
            humanized = self.humanize_sentence(sentence, tone)
            
            # Check if this output is a duplicate of a previous sentence's output
            if humanized.lower() in previous_outputs and humanized.lower() != sentence.lower():
                if self.debug:
                    print(f"  ⚠ Duplicate output detected, using rule-based instead")
                # Use rule-based instead of duplicate
                humanized = self._rule_based_humanize(sentence, tone)
            
            # If model didn't change much, apply rule-based enhancements
            similarity = len(set(humanized.lower().split()) & set(sentence.lower().split())) / max(len(humanized.split()), len(sentence.split()), 1)
            if humanized.lower() == sentence.lower() or similarity > 0.85:
                if self.debug:
                    print(f"  Model output too similar (similarity: {similarity:.2f}), applying rule-based enhancement")
                # Apply more aggressive rule-based humanization
                rule_based = self._rule_based_humanize(sentence, tone)
                
                # CRITICAL: Always use rule-based if model did nothing
                if humanized.lower() == sentence.lower():
                    # Model did nothing, MUST use rule-based
                    humanized = rule_based
                    if self.debug and humanized.lower() == sentence.lower():
                        print(f"  ⚠ Rule-based also returned same text, forcing change...")
                elif similarity > 0.9:
                    # Model barely changed it, prefer rule-based
                    humanized = rule_based
                else:
                    # Model did something, but enhance it with rules
                    enhanced = self.adjust_tone_and_style(humanized, tone)
                    # Use whichever is more different from original
                    enhanced_sim = len(set(enhanced.lower().split()) & set(sentence.lower().split())) / max(len(enhanced.split()), len(sentence.split()), 1)
                    if enhanced_sim < similarity:
                        humanized = enhanced
                    else:
                        humanized = rule_based if rule_based.lower() != sentence.lower() else enhanced
            
            # FINAL CHECK: If humanized is still the same as original, force a change
            if humanized.lower().strip() == sentence.lower().strip():
                if self.debug:
                    print(f"  ⚠⚠ FORCING change - output still matches input!")
                # Apply aggressive rule-based transformation
                humanized = self._rule_based_humanize(sentence, tone)
                # If STILL the same, apply style adjustments
                if humanized.lower().strip() == sentence.lower().strip():
                    humanized = self.adjust_tone_and_style(sentence, tone)
                # If STILL the same, make a minimal forced change
                if humanized.lower().strip() == sentence.lower().strip():
                    # Last resort: add a casual word or change punctuation
                    if tone in ["casual", "friendly"]:
                        words = sentence.split()
                        if len(words) > 1:
                            # Insert "just" or "really"
                            for i, word in enumerate(words):
                                if word.lower() in ['is', 'are', 'was', 'were', 'will', 'can']:
                                    words.insert(i + 1, 'just')
                                    break
                            humanized = ' '.join(words)
                        else:
                            humanized = sentence + "!" if not sentence.endswith('!') else sentence[:-1] + "."
            
            # Track this output
            previous_outputs.add(humanized.lower())
            humanized_sentences.append(humanized)
        
        # Combine sentences with proper spacing
        combined_text = " ".join(humanized_sentences)
        
        # Step 3: Adjust tone and style (post-processing)
        combined_text = self.adjust_tone_and_style(combined_text, tone)
        
        # Step 4: Grammar check
        if use_grammar_check:
            combined_text = self.check_grammar(combined_text)
        
        # Step 5: Post-process - ensure proper spacing and punctuation
        combined_text = re.sub(r'\s+', ' ', combined_text)
        combined_text = combined_text.strip()
        
        return combined_text
    
    def humanize_batch(self, texts: List[str], tone: str = "casual", use_grammar_check: bool = True) -> List[str]:
        """
        Humanize multiple texts in batch.
        
        Args:
            texts: List of input texts
            tone: Desired tone
            use_grammar_check: Whether to run grammar correction
            
        Returns:
            List of humanized texts
        """
        return [self.humanize(text, tone, use_grammar_check) for text in texts]


def create_humanizer(model_name: str = "google/flan-t5-large", debug: bool = False) -> TextHumanizer:
    """
    Factory function to create a TextHumanizer instance.
    
    Args:
        model_name: Hugging Face model identifier
        debug: Enable debug mode for verbose output
        
    Returns:
        TextHumanizer instance
    """
    return TextHumanizer(model_name=model_name, debug=debug)


if __name__ == "__main__":
    # Example usage
    print("Initializing Text Humanizer...")
    humanizer = create_humanizer()
    
    test_text = "The cat is on the mat. It is sunny today. The weather is very pleasant."
    print(f"\nOriginal text:\n{test_text}\n")
    
    humanized = humanizer.humanize(test_text, tone="casual")
    print(f"Humanized text:\n{humanized}\n")

