"""
Streamlit Web UI for AI Text Humanizer Tool
"""

import streamlit as st
import time
from humanizer import create_humanizer

# Page configuration
st.set_page_config(
    page_title="AI Text Humanizer",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #1565a0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'humanizer' not in st.session_state:
    st.session_state.humanizer = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

# Header
st.markdown('<h1 class="main-header">✨ AI Text Humanizer</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Transform AI-generated or formal text into natural, human-like writing</p>', unsafe_allow_html=True)

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")
    
    # API Key input (for OpenAI models)
    openai_api_key = st.text_input(
        "OpenAI API Key (for GPT models)",
        type="password",
        help="Get your API key from https://platform.openai.com/api-keys. Leave empty to use Hugging Face models.",
        placeholder="sk-..."
    )
    
    if openai_api_key:
        st.session_state.openai_api_key = openai_api_key
    
    # Model selection
    model_options = {
        "GPT-3.5 Turbo (Recommended - Best Quality)": "gpt-3.5-turbo",
        "GPT-4 (Best Quality, Slower)": "gpt-4",
        "GPT-4 Turbo": "gpt-4-turbo-preview",
        "Flan-T5 Large (Free, Local)": "google/flan-t5-large",
        "Flan-T5 Base (Free, Faster)": "google/flan-t5-base",
    }
    
    selected_model = st.selectbox(
        "Select Model",
        options=list(model_options.keys()),
        index=0,
        help="GPT models provide best quality. Flan-T5 is free but requires local download."
    )
    
    # Tone selection
    tone = st.selectbox(
        "Tone",
        options=["casual", "friendly", "formal", "persuasive"],
        index=0,
        help="Select the desired tone for the humanized text"
    )
    
    # Grammar check toggle
    use_grammar_check = st.checkbox(
        "Enable Grammar Check",
        value=True,
        help="Use LanguageTool for grammar and fluency correction"
    )
    
    # Batch processing toggle
    batch_mode = st.checkbox(
        "Batch Processing Mode",
        value=False,
        help="Process multiple texts separated by '---'"
    )
    
    st.markdown("---")
    st.markdown("### 📊 About")
    st.markdown("""
    This tool uses advanced language models to:
    - Rewrite text in a natural, human-like style
    - Adjust tone and formality
    - Add contractions and natural expressions
    - Correct grammar and improve fluency
    """)
    
    st.markdown("### 🔧 Technical Details")
    st.markdown("""
    - **Models**: GPT-3.5/4 (OpenAI) or Flan-T5 (Hugging Face)
    - **Grammar**: LanguageTool
    - **Quality**: GPT models provide best results
    """)

# Main content area
col1, col2 = st.columns(2)

with col1:
    st.header("📝 Input Text")
    input_text = st.text_area(
        "Enter text to humanize",
        height=300,
        placeholder="Paste your AI-generated or formal text here...\n\nExample: The cat is on the mat. It is sunny today.",
        help="Enter the text you want to humanize. Use '---' to separate multiple texts in batch mode."
    )
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        humanize_button = st.button("🚀 Humanize", type="primary", use_container_width=True)
    with col_btn2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        input_text = ""
        st.rerun()

with col2:
    st.header("✨ Humanized Text")
    
    if humanize_button:
        if not input_text or not input_text.strip():
            st.warning("⚠️ Please enter some text to humanize.")
        else:
            # Load model if not already loaded or if model changed
            current_model_name = model_options[selected_model]
            model_changed = (st.session_state.get('current_model') != current_model_name)
            api_key_changed = (st.session_state.get('openai_api_key') != openai_api_key)
            
            if not st.session_state.model_loaded or st.session_state.humanizer is None or model_changed or api_key_changed:
                # Check if OpenAI model needs API key
                if current_model_name.startswith("gpt") and not openai_api_key:
                    st.error("❌ OpenAI API key required for GPT models!")
                    st.info("💡 Enter your OpenAI API key above, or select a Hugging Face model (free, local).")
                    st.stop()
                
                with st.spinner("🔄 Loading model (this may take a minute on first run for local models)..."):
                    try:
                        api_key_to_use = openai_api_key if current_model_name.startswith("gpt") else None
                        st.session_state.humanizer = create_humanizer(
                            model_name=current_model_name, 
                            api_key=api_key_to_use,
                            debug=False
                        )
                        st.session_state.model_loaded = True
                        st.session_state.current_model = current_model_name
                        st.session_state.openai_api_key = openai_api_key
                        st.success("✅ Model loaded successfully!")
                    except Exception as e:
                        st.error(f"❌ Error loading model: {e}")
                        if current_model_name.startswith("gpt"):
                            st.error("💡 Check your OpenAI API key and make sure it's valid.")
                        else:
                            st.error("💡 Try selecting a smaller model (Base) or check your internet connection.")
                        st.stop()
            
            # Process text
            with st.spinner("🔄 Humanizing text..."):
                try:
                    if batch_mode and "---" in input_text:
                        # Batch processing
                        texts = [t.strip() for t in input_text.split("---") if t.strip()]
                        if texts:
                            results = st.session_state.humanizer.humanize_batch(
                                texts, 
                                tone=tone, 
                                use_grammar_check=use_grammar_check
                            )
                            output_text = "\n\n---\n\n".join(results)
                        else:
                            output_text = ""
                    else:
                        # Single text processing
                        output_text = st.session_state.humanizer.humanize(
                            input_text, 
                            tone=tone, 
                            use_grammar_check=use_grammar_check
                        )
                        
                        # Show warning if text wasn't changed much
                        if output_text.lower().strip() == input_text.lower().strip():
                            st.warning("⚠️ The text wasn't changed. This might indicate the model needs better prompting or a different approach.")
                        else:
                            # Calculate similarity
                            original_words = set(input_text.lower().split())
                            output_words = set(output_text.lower().split())
                            similarity = len(original_words & output_words) / max(len(original_words), len(output_words), 1)
                            if similarity > 0.9:
                                st.info(f"ℹ️ Text was modified but remains very similar (similarity: {similarity:.0%}). Try a different tone or model.")
                    
                    st.text_area(
                        "Humanized output",
                        value=output_text,
                        height=300,
                        key="output",
                        help="The humanized version of your text"
                    )
                    
                    # Add copy button
                    if output_text:
                        st.download_button(
                            "📥 Download as .txt",
                            output_text,
                            file_name="humanized_text.txt",
                            mime="text/plain"
                        )
                    
                except Exception as e:
                    st.error(f"❌ Error processing text: {e}")
                    st.exception(e)
    
    else:
        st.text_area(
            "Humanized output",
            value="",
            height=300,
            key="output_placeholder",
            disabled=True,
            help="Click 'Humanize' to see the result here"
        )

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; padding: 1rem;'>"
    "Built with ❤️ using Streamlit, Hugging Face Transformers, and LanguageTool"
    "</div>",
    unsafe_allow_html=True
)

