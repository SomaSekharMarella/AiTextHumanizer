"""
AI Text Humanizer Tool
Converts AI-generated or formal text into natural, human-like text.
"""

import re
import random
import os
import nltk
from typing import List, Optional
from language_tool_python import LanguageTool

# Try to import OpenAI (optional but recommended)
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# Try to import Hugging Face models (fallback)
try:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import torch
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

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
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: Optional[str] = None, device: Optional[str] = None, debug: bool = False):
        """
        Initialize the TextHumanizer with a language model.
        
        Args:
            model_name: Model identifier ("gpt-3.5-turbo", "gpt-4", "google/flan-t5-large", etc.)
            api_key: OpenAI API key (if using OpenAI models). Can also be set via OPENAI_API_KEY env var.
            device: Device to run model on ('cuda', 'cpu', or None for auto) - only for HF models
            debug: Enable debug mode for verbose output
        """
        self.debug = debug
        self.model_name = model_name
        self.use_openai = model_name.startswith("gpt") or model_name in ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo", "gpt-4-turbo-preview"]
        
        # Initialize OpenAI client if using OpenAI models
        if self.use_openai and OPENAI_AVAILABLE:
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                if self.debug:
                    print("Warning: No OpenAI API key found. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
                # Fall back to Hugging Face
                self.use_openai = False
            else:
                self.client = OpenAI(api_key=self.api_key)
                if self.debug:
                    print(f"Using OpenAI model: {model_name}")
                self.tokenizer = None
                self.model = None
                self.device = None
        else:
            # Use Hugging Face models
            if not HF_AVAILABLE:
                raise ImportError("Neither OpenAI nor Hugging Face libraries are available. Install 'openai' or 'transformers'.")
            
            self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
            if self.debug:
                print(f"Loading Hugging Face model {model_name} on {self.device}...")
            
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
    
    def humanize_sentence(self, text: str, tone: str = "casual") -> str:
        """
        Humanize text chunk (can be sentence or paragraph) using the LLM.
        
        Args:
            text: Input text chunk (sentence or paragraph)
            tone: Desired tone (casual, friendly, formal, persuasive)
            
        Returns:
            Humanized text
        """
        # Use OpenAI if available, otherwise use Hugging Face
        if self.use_openai and OPENAI_AVAILABLE:
            return self._humanize_with_openai(text, tone)
        else:
            return self._humanize_with_hf(text, tone)
    
    def _generate_author_persona(self) -> dict:
        """Generate a random author persona (Stage 0)."""
        personas = [
            {
                "confidence": "cautious",
                "rhythm": "mixed",
                "stance": "explanatory",
                "structure": "inductive",
                "description": "cautious researcher who builds arguments carefully, using hedges and qualifiers"
            },
            {
                "confidence": "assertive",
                "rhythm": "short-heavy",
                "stance": "critical",
                "structure": "deductive",
                "description": "assertive researcher who makes direct claims and uses shorter, punchier sentences"
            },
            {
                "confidence": "exploratory",
                "rhythm": "long-heavy",
                "stance": "reflective",
                "structure": "inductive",
                "description": "exploratory researcher who uses longer sentences with reflective observations and implications"
            },
            {
                "confidence": "cautious",
                "rhythm": "mixed",
                "stance": "explanatory",
                "structure": "deductive",
                "description": "careful researcher who presents evidence first, then draws conclusions with appropriate caution"
            }
        ]
        return random.choice(personas)
    
    def _extract_claim_graph(self, text: str) -> str:
        """Extract argument structure as claim graph, not sentence list."""
        prompt = f"""Analyze this passage and extract its ARGUMENT STRUCTURE as a claim graph, not bullet points.

For each main claim, identify:
- Claim: What is being stated
- Evidence: What supports it
- Interpretation: How it's explained
- Limitation: Any caveats or uncertainties
- Implication: What this means going forward

Do NOT copy sentences. Express as abstract argument components.

Original passage:
{text}

Claim graph (argument structure only, no sentence copying):"""
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "You extract argument structure as abstract claim graphs, never copying original wording."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.8,
            max_tokens=400
        )
        return response.choices[0].message.content.strip()
    
    def _randomize_argument_path(self, claim_graph: str, persona: dict) -> str:
        """Randomize argument presentation path based on persona."""
        structure_types = [
            "Evidence → Claim → Interpretation → Implication",
            "Question → Evidence → Claim → Limitation",
            "Observation → Claim → Evidence → Interpretation",
            "Claim → Evidence → Doubt → Refined Claim",
            "Implication → Evidence → Claim → Limitation"
        ]
        
        chosen_path = random.choice(structure_types)
        
        prompt = f"""Reorganize this argument structure to follow a DIFFERENT argument path.

The argument graph contains: claims, evidence, interpretations, limitations, implications.

Reorganize it to follow this path: {chosen_path}

Original argument graph:
{claim_graph}

Reorganized argument (same components, different narrative flow):"""
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "You reorganize arguments into different narrative paths without losing content."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.8,
            max_tokens=500
        )
        return response.choices[0].message.content.strip()
    
    def _calculate_structural_entropy(self, text1: str, text2: str) -> dict:
        """Calculate structural differences (sentence count, length, transitions)."""
        import statistics
        
        def analyze_structure(text):
            sentences = nltk.sent_tokenize(text)
            lengths = [len(s.split()) for s in sentences]
            return {
                "sentence_count": len(sentences),
                "avg_length": statistics.mean(lengths) if lengths else 0,
                "std_dev": statistics.stdev(lengths) if len(lengths) > 1 else 0,
                "min_length": min(lengths) if lengths else 0,
                "max_length": max(lengths) if lengths else 0
            }
        
        s1 = analyze_structure(text1)
        s2 = analyze_structure(text2)
        
        return {
            "sentence_count_diff": abs(s1["sentence_count"] - s2["sentence_count"]) / max(s1["sentence_count"], 1),
            "avg_length_diff": abs(s1["avg_length"] - s2["avg_length"]) / max(s1["avg_length"], 1),
            "std_dev_diff": abs(s1["std_dev"] - s2["std_dev"]) / max(s1["std_dev"], 0.01),
            "structures_different": (
                s1["sentence_count"] != s2["sentence_count"] or
                abs(s1["avg_length"] - s2["avg_length"]) > 2 or
                s1["std_dev"] != s2["std_dev"]
            )
        }
    
    def _humanize_with_openai(self, text: str, tone: str) -> str:
        """
        Re-author arguments using authorship modeling:
        0. Author Persona Injection (define writer fingerprint)
        1. Claim Graph Extraction (argument structure, not sentences)
        2. Argument Path Randomization (different narrative flow)
        3. Re-author as Persona (write as that researcher, not neutral AI)
        4. Perspective Transformation (add different worldview)
        5. Semantic Drift Injection (add new logically consistent sentences)
        6. Structural Entropy Validation (check structural differences)
        """
        tone_descriptions = {
            "casual": "casual and conversational",
            "friendly": "friendly and warm",
            "formal": "formal but natural, academic tone",
            "persuasive": "persuasive and compelling"
        }
        tone_desc = tone_descriptions.get(tone, "natural and human-like")
        
        try:
            # STAGE 0: Author Persona Injection - Define authorship fingerprint
            if self.debug:
                print(f"  [Stage 0] Generating author persona...")
            
            persona = self._generate_author_persona()
            
            if self.debug:
                print(f"  [Stage 0] Persona: {persona['description']}")
            
            # STAGE 1: Claim Graph Extraction - Extract argument structure (not sentences)
            if self.debug:
                print(f"  [Stage 1] Extracting claim graph...")
            
            claim_graph = self._extract_claim_graph(text)
            
            if self.debug:
                print(f"  [Stage 1] Claim graph extracted: {claim_graph[:100]}...")
            
            # STAGE 2: Argument Path Randomization - Change narrative flow
            if self.debug:
                print(f"  [Stage 2] Randomizing argument path...")
            
            reorganized_graph = self._randomize_argument_path(claim_graph, persona)
            
            if self.debug:
                print(f"  [Stage 2] Argument path changed: {reorganized_graph[:100]}...")
            
            # STAGE 3: Re-author as Persona - Write as that researcher, not neutral AI
            if self.debug:
                print(f"  [Stage 3] Re-authoring as persona...")
            
            reauthor_prompt = f"""You are a {persona['description']}.

Using the argument structure below, write a {tone_desc} academic paragraph AS THIS RESEARCHER WOULD WRITE IT.

CRITICAL: You are not rewriting text. You are RE-EXPRESSING ARGUMENTS as a different author would.

WRITING BEHAVIOR:
- Confidence level: {persona['confidence']} (use appropriate hedges/assertions)
- Sentence rhythm: {persona['rhythm']} (vary lengths accordingly)
- Stance: {persona['stance']} (take this perspective)
- Structure: {persona['structure']} (present in this style)

DO NOT copy any original sentences. Write as if you independently arrived at these ideas.

Argument structure to write about:
{reorganized_graph}

Paragraph (written as this researcher would express it):"""
            
            reauthor_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": f"You are a {persona['description']}. You write in your characteristic style."},
                    {"role": "user", "content": reauthor_prompt}
                ],
                temperature=0.95,  # High for personality variation
                max_tokens=700,
                frequency_penalty=0.4,
                presence_penalty=0.3
            )
            
            reauthored = reauthor_response.choices[0].message.content.strip()
            
            if self.debug:
                print(f"  [Stage 3] Re-authored text: {reauthored[:100]}...")
            
            # STAGE 4: Perspective Transformation - Add worldview shift
            if self.debug:
                print(f"  [Stage 4] Applying perspective transformation...")
            
            perspective_prompt = f"""Transform this text to reflect a slightly different research perspective while keeping the same core argument.

Add perspective shifts:
- If original is confident: add cautious qualifiers OR vice versa
- If original is general: add specific context OR vice versa
- Add a research perspective that provides a different lens on the same idea

Current text:
{reauthored}

Transformed (same argument, different perspective/worldview):"""
            
            perspective_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You transform text to show different research perspectives while preserving core arguments."},
                    {"role": "user", "content": perspective_prompt}
                ],
                temperature=0.9,
                max_tokens=800
            )
            
            transformed = perspective_response.choices[0].message.content.strip()
            
            if self.debug:
                print(f"  [Stage 4] Perspective transformed: {transformed[:100]}...")
            
            # STAGE 5: Semantic Drift Injection - Add logically consistent new sentences
            if self.debug:
                print(f"  [Stage 5] Injecting semantic drift...")
            
            drift_prompt = f"""Add 1-2 sentences to this text that provide:
- Short clarifications
- Small re-interpretations from a different angle
- Side remarks or observations

These should be logically consistent with the argument but add new content that didn't exist before.

Current text:
{transformed}

Text with semantic drift (add 1-2 new sentences that are consistent but add perspective):"""
            
            drift_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You add small, logically consistent clarifications and perspectives that weren't in the original."},
                    {"role": "user", "content": drift_prompt}
                ],
                temperature=0.85,
                max_tokens=900
            )
            
            final_text = drift_response.choices[0].message.content.strip()
            
            # Clean up output
            final_text = final_text.strip().strip('"').strip("'").strip()
            if ":" in final_text and final_text.split(":")[0].lower() in ["text", "output", "result", "version"]:
                final_text = ":".join(final_text.split(":")[1:]).strip()
            
            if self.debug:
                print(f"  [Stage 5] Final with drift: {final_text[:100]}...")
            
            # STAGE 6: Structural Entropy Validation - Check structural differences, not word similarity
            if self.debug:
                print(f"  [Stage 6] Validating structural entropy...")
            
            word_similarity = self._calculate_similarity(text, final_text)
            structural_diff = self._calculate_structural_entropy(text, final_text)
            
            if self.debug:
                print(f"  [Stage 6] Word similarity: {word_similarity:.1%}")
                print(f"  [Stage 6] Structural diff: {structural_diff}")
            
            # Reject if structure hasn't changed significantly
            if not structural_diff["structures_different"] or word_similarity > 0.65:
                if self.debug:
                    print(f"  [Stage 6] Structure too similar, forcing re-authoring with different persona...")
                
                # Force different persona and retry
                persona = self._generate_author_persona()  # Different persona
                
                retry_prompt = f"""You are a {persona['description']}.

The following text needs to be completely RE-EXPRESSED as you would write it. Change:
- Sentence structure completely
- Argument presentation order
- Confidence level and hedging
- Sentence rhythm and length patterns

Original text (for reference only - do not copy):
{text}

Your re-expression (written in your characteristic style, structurally different):"""
                
                retry_response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": f"You are a {persona['description']} who writes differently than other researchers."},
                        {"role": "user", "content": retry_prompt}
                    ],
                    temperature=1.0,  # Maximum variation
                    max_tokens=800,
                    frequency_penalty=0.6,
                    presence_penalty=0.5
                )
                
                final_text = retry_response.choices[0].message.content.strip()
                word_similarity = self._calculate_similarity(text, final_text)
                structural_diff = self._calculate_structural_entropy(text, final_text)
                
                if self.debug:
                    print(f"  [Stage 6 Retry] Word similarity: {word_similarity:.1%}")
                    print(f"  [Stage 6 Retry] Structural diff: {structural_diff}")
            
            return final_text if final_text else text
            
        except Exception as e:
            if self.debug:
                print(f"  OpenAI API error: {e}")
            return self._rule_based_humanize(text, tone)
            if self.debug:
                print(f"  [Stage 1] Extracting ideas...")
            
            extraction_prompt = f"""Read the following passage and extract its key points as bullet items in your own words. 

CRITICAL: Do NOT copy any full sentences from the original. Convert the ideas into abstract bullet points only.

Original passage:
{text}

Key ideas (as bullet points, in your own words):"""
            
            extraction_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert at extracting core ideas from text without copying wording."},
                    {"role": "user", "content": extraction_prompt}
                ],
                temperature=0.7,
                max_tokens=300
            )
            
            ideas = extraction_response.choices[0].message.content.strip()
            
            if self.debug:
                print(f"  [Stage 1] Ideas extracted: {ideas[:80]}...")
            
            # STAGE 2: Idea Reorganization - Shuffle and reorder ideas
            if self.debug:
                print(f"  [Stage 2] Reorganizing ideas...")
            
            reorder_prompt = f"""Here are the main points from a text. Reorganize them into a logical but different order suitable for explaining the topic.

You can:
- Shuffle the order
- Merge some points together
- Split complex points
- Change the logical flow

Original points:
{ideas}

Reorganized points (same ideas, different order/structure):"""
            
            reorder_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You reorganize ideas into fresh logical flows without losing content."},
                    {"role": "user", "content": reorder_prompt}
                ],
                temperature=0.8,
                max_tokens=400
            )
            
            reordered_ideas = reorder_response.choices[0].message.content.strip()
            
            if self.debug:
                print(f"  [Stage 2] Ideas reorganized: {reordered_ideas[:80]}...")
            
            # STAGE 3: Text Regeneration - Write fresh text from outline ONLY
            # CRUCIALLY: Do NOT include original text in this prompt
            if self.debug:
                print(f"  [Stage 3] Regenerating text from ideas...")
            
            regenerate_prompt = f"""Using the bullet points below, write a coherent {tone_desc} paragraph that explains these ideas.

CRITICAL RULES:
- Use ONLY the bullet points below - do NOT refer to any original text
- Vary sentence lengths significantly (some very short, some very long) - create burstiness
- Use natural phrasing as a human expert would
- Include varied sentence beginnings (pronouns, conjunctions like "But", "However", adverbs like "Interestingly")
- Avoid AI template phrases like "Moreover", "In conclusion", "the aforementioned"
- Mix simple and complex vocabulary
- Use some hedging where appropriate ("suggests", "appears to", "may indicate")

Bullet points to write about:
{reordered_ideas}

Paragraph (write fresh text based only on these points):"""
            
            regenerate_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You write fresh, human-like prose from bullet points without copying original text."},
                    {"role": "user", "content": regenerate_prompt}
                ],
                temperature=0.9,  # Higher for more variation
                max_tokens=600,
                frequency_penalty=0.3,
                presence_penalty=0.2
            )
            
            regenerated = regenerate_response.choices[0].message.content.strip()
            
            if self.debug:
                print(f"  [Stage 3] Text regenerated: {regenerated[:80]}...")
            
            # STAGE 4: Human-Style Polishing - Add final human touches
            if self.debug:
                print(f"  [Stage 4] Polishing with human style...")
            
            polish_prompt = f"""Refine this paragraph to sound more human and natural while keeping it {tone_desc}:

- Add slight hedges and qualifiers ("might", "suggests", "appears to", "in most cases")
- Vary sentence starts even more (use "The", "But", "Interestingly", "Although", etc.)
- Add small natural imperfections or asides if appropriate
- Ensure sentence length variety (burstiness)
- Use some purposeful mild redundancy for emphasis
- Break any overly long sentences
- Make it sound like one human author's voice, not AI-generated

Current text:
{regenerated}

Polished version (more human-like, same meaning):"""
            
            polish_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You polish text to sound more human with natural imperfections and variety."},
                    {"role": "user", "content": polish_prompt}
                ],
                temperature=0.8,
                max_tokens=700
            )
            
            polished = polish_response.choices[0].message.content.strip()
            
            # Clean up output
            polished = polished.strip().strip('"').strip("'").strip()
            if ":" in polished and polished.split(":")[0].lower() in ["polished", "refined", "output", "result", "version"]:
                polished = ":".join(polished.split(":")[1:]).strip()
            
            if self.debug:
                print(f"  [Stage 4] Polished output: {polished[:80]}...")
            
            # STAGE 5: Validation - Check similarity
            similarity = self._calculate_similarity(text, polished)
            
            if self.debug:
                print(f"  [Stage 5] Similarity check: {similarity:.1%}")
            
            # If similarity is still too high (>70%), try one more regeneration with stricter instructions
            if similarity > 0.70:
                if self.debug:
                    print(f"  [Stage 5] Similarity too high ({similarity:.1%}), retrying with stricter instructions...")
                
                # Retry with more aggressive restructuring
                retry_prompt = f"""The following text needs to be completely rewritten with a DIFFERENT structure. 

Original text to avoid copying:
{text}

Rewrite it with:
- Completely different sentence order
- Different paragraph breaks
- Varied sentence lengths (very short and very long)
- Different word choices throughout
- Natural human phrasing with imperfections

Rewritten (must be structurally different, similarity should be <50%):"""
                
                retry_response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You completely restructure text to reduce similarity while preserving meaning."},
                        {"role": "user", "content": retry_prompt}
                    ],
                    temperature=0.95,  # Very high for maximum variation
                    max_tokens=700,
                    frequency_penalty=0.5,
                    presence_penalty=0.4
                )
                
                polished = retry_response.choices[0].message.content.strip()
                similarity = self._calculate_similarity(text, polished)
                
                if self.debug:
                    print(f"  [Stage 5 Retry] New similarity: {similarity:.1%}")
            
            return polished if polished else text
            
        except Exception as e:
            if self.debug:
                print(f"  OpenAI API error: {e}")
            # Fall through to rule-based
            return self._rule_based_humanize(text, tone)
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate word-based similarity between two texts (0-1 scale)."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        # Jaccard similarity
        return intersection / union if union > 0 else 0.0
    
    def _humanize_with_hf(self, text: str, tone: str) -> str:
        """Humanize using Hugging Face models."""
        if not HF_AVAILABLE or self.model is None:
            return self._rule_based_humanize(text, tone)
        
        # Try multiple prompt strategies for better results
        prompts_to_try = []
        
        # Strategy 1: Direct instruction format (works well with Flan-T5)
        if tone == "casual":
            prompts_to_try = [
                f"Paraphrase: {text}",
                f"Rewrite in casual style: {text}",
                f"Make this casual and natural: {text}",
                f"Rephrase casually: {text}",
                f"Say this in everyday language: {text}",
                f"Rewrite to sound human and casual: {text}"
            ]
        elif tone == "friendly":
            prompts_to_try = [
                f"Rewrite in friendly tone: {text}",
                f"Paraphrase warmly: {text}",
                f"Make this friendly: {text}",
                f"Say this in a warm way: {text}"
            ]
        elif tone == "formal":
            prompts_to_try = [
                f"Rewrite naturally but formally: {text}",
                f"Paraphrase in formal style: {text}",
                f"Make this natural but formal: {text}"
            ]
        else:  # persuasive
            prompts_to_try = [
                f"Rewrite persuasively: {text}",
                f"Paraphrase to persuade: {text}",
                f"Make this persuasive: {text}"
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
                        min_length=max(5, len(text.split()) // 2),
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
                
                # Check if we got a meaningful paraphrase (use 'text' instead of 'sentence')
                if rewritten and rewritten.lower() != text.lower():
                    # Check if it's not too short or too similar
                    similarity = len(set(rewritten.lower().split()) & set(text.lower().split())) / max(len(rewritten.split()), len(text.split()), 1)
                    if similarity < 0.8 and len(rewritten) >= len(text) * 0.5:
                        if self.debug:
                            print(f"  ✓ Good paraphrase found (similarity: {similarity:.2f})")
                        return rewritten
                    elif len(rewritten) > len(text) * 0.7:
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
        return self._rule_based_humanize(text, tone)
    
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
    
    def _split_into_idea_chunks(self, text: str) -> List[str]:
        """
        Split text into idea units (paragraphs or semantic chunks), not just sentences.
        This allows for paragraph-level structural rewriting.
        """
        # First, try splitting by double newlines (paragraphs)
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        if len(paragraphs) > 1:
            return paragraphs
        
        # If no paragraphs, split by sentences but group into chunks
        # Group 2-4 sentences together for better structural rewriting
        sentences = nltk.sent_tokenize(text)
        chunks = []
        chunk_size = random.randint(2, 4) if len(sentences) > 4 else len(sentences)
        
        for i in range(0, len(sentences), chunk_size):
            chunk = ' '.join(sentences[i:i+chunk_size])
            if chunk.strip():
                chunks.append(chunk.strip())
        
        return chunks if chunks else [text]
    
    def humanize(self, text: str, tone: str = "casual", use_grammar_check: bool = True) -> str:
        """
        Main method to humanize text through the complete pipeline.
        Uses paragraph/idea-level processing for structural rewriting.
        
        Args:
            text: Input text to humanize
            tone: Desired tone (casual, friendly, formal, persuasive)
            use_grammar_check: Whether to run grammar correction
            
        Returns:
            Humanized text
        """
        if not text or not text.strip():
            return text
        
        # Step 1: Split into idea chunks (paragraphs or semantic groups)
        # This allows for structural rewriting at chunk level
        chunks = self._split_into_idea_chunks(text)
        
        if not chunks:
            return text
        
        # Step 2: Humanize each chunk (not sentence-by-sentence!)
        # OpenAI models work much better with chunks/paragraphs
        humanized_chunks = []
        
        for chunk in chunks:
            # Humanize the entire chunk (allows structural changes within chunk)
            if self.use_openai and OPENAI_AVAILABLE:
                # Use advanced OpenAI humanization (processes entire chunk)
                humanized = self._humanize_with_openai(chunk, tone)
            else:
                # For HF models, still process chunk but may fall back to sentence-level
                humanized = self.humanize_sentence(chunk, tone)
            
            # Fallback if model didn't work
            if not humanized or humanized.strip() == chunk.strip():
                # Apply rule-based as last resort
                humanized = self._rule_based_humanize(chunk, tone)
            
            humanized_chunks.append(humanized)
        
        # Step 3: Combine chunks with natural spacing
        combined_text = ' '.join(humanized_chunks)
        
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


def create_humanizer(model_name: str = "gpt-3.5-turbo", api_key: Optional[str] = None, debug: bool = False) -> TextHumanizer:
    """
    Factory function to create a TextHumanizer instance.
    
    Args:
        model_name: Model identifier (OpenAI: "gpt-3.5-turbo", "gpt-4", etc. or Hugging Face: "google/flan-t5-large")
        api_key: OpenAI API key (if using OpenAI models). Can also be set via OPENAI_API_KEY env var.
        debug: Enable debug mode for verbose output
        
    Returns:
        TextHumanizer instance
    """
    return TextHumanizer(model_name=model_name, api_key=api_key, debug=debug)


if __name__ == "__main__":
    # Example usage
    print("Initializing Text Humanizer...")
    humanizer = create_humanizer()
    
    test_text = "The cat is on the mat. It is sunny today. The weather is very pleasant."
    print(f"\nOriginal text:\n{test_text}\n")
    
    humanized = humanizer.humanize(test_text, tone="casual")
    print(f"Humanized text:\n{humanized}\n")

