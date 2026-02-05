"""
Streamlit UI for AI Learning Pipeline

Orchestrates the full workflow: transcription, summarization, mind mapping,
flashcard generation, deep dive research, and interactive RAG chat.
"""

import streamlit as st
import os
import json
import gc
import torch
from pathlib import Path
from typing import Optional, Dict, Any

# Import existing modules
from video_to_audio import mp4_to_mp3
from transcription import transcribe_audio
import yt_transcribe
from doc_ingest import extract_document_text, save_to_summary
import summary as summary_module
import mm
import flashcards as flashcards_module
import deepdive
from chat import RAGChatSystem
from memory_utils import clear_gpu_cache, log_gpu_memory


# Page configuration
st.set_page_config(
    page_title="AI Learning Pipeline",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


def initialize_session_state():
    """Initialize session state variables."""
    if 'transcript' not in st.session_state:
        st.session_state.transcript = None
    if 'summary' not in st.session_state:
        st.session_state.summary = None
    if 'mindmap' not in st.session_state:
        st.session_state.mindmap = None
    if 'flashcards' not in st.session_state:
        st.session_state.flashcards = None
    if 'deepdive' not in st.session_state:
        st.session_state.deepdive = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'chat_system' not in st.session_state:
        st.session_state.chat_system = None
    if 'processing_complete' not in st.session_state:
        st.session_state.processing_complete = False
    if 'current_step' not in st.session_state:
        st.session_state.current_step = 0


def detect_input_type(file_path: str, url: Optional[str] = None) -> str:
    """
    Detect input type based on file extension or URL.
    
    Returns:
        'video', 'audio', 'document', or 'youtube'
    """
    if url:
        return 'youtube'
    
    ext = Path(file_path).suffix.lower()
    
    if ext in ['.mp4', '.avi', '.mov', '.mkv', '.mpeg', '.mpg', '.m4v']:
        return 'video'
    elif ext in ['.mp3', '.wav', '.m4a', '.flac', '.ogg', '.aac']:
        return 'audio'
    elif ext in ['.pdf', '.docx', '.txt']:
        return 'document'
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def process_transcription(input_path: str, input_type: str, youtube_url: Optional[str] = None) -> str:
    """
    Step 1: Generate transcription based on input type.
    
    Returns:
        Path to transcript.txt
    """
    with st.status("Step 1: Transcription", expanded=True) as status:
        try:
            if input_type == 'youtube':
                st.write("Downloading YouTube audio and transcribing...")
                transcriber = yt_transcribe.YouTubeTranscriber()
                result = transcriber.transcribe_youtube_video(youtube_url)
                
                if result:
                    st.success("YouTube transcription complete")
                    status.update(label="Step 1: Transcription - Complete", state="complete")
                    return "transcript.txt"
                else:
                    raise Exception("YouTube transcription failed")
            
            elif input_type == 'video':
                st.write("Extracting audio from video...")
                audio_path = mp4_to_mp3(input_path)
                st.write(f"Audio extracted: {audio_path}")
                
                st.write("Transcribing audio...")
                transcript_text = transcribe_audio(audio_path)
                
                # Save transcript
                with open("transcript.txt", "w", encoding="utf-8") as f:
                    f.write(transcript_text)
                
                st.success("Video transcription complete")
                status.update(label="Step 1: Transcription - Complete", state="complete")
                return "transcript.txt"
            
            elif input_type == 'audio':
                st.write("Transcribing audio...")
                transcript_text = transcribe_audio(input_path)
                
                # Save transcript
                with open("transcript.txt", "w", encoding="utf-8") as f:
                    f.write(transcript_text)
                
                st.success("Audio transcription complete")
                status.update(label="Step 1: Transcription - Complete", state="complete")
                return "transcript.txt"
            
            elif input_type == 'document':
                st.write("Extracting text from document...")
                text = extract_document_text(input_path)
                save_to_summary(text, "transcript.txt")
                st.success("Document text extracted")
                status.update(label="Step 1: Text Extraction - Complete", state="complete")
                return "transcript.txt"
            
        except Exception as e:
            st.error(f"Transcription failed: {str(e)}")
            status.update(label="Step 1: Transcription - Failed", state="error")
            raise


def process_summary() -> str:
    """
    Step 2: Generate summary from transcript.
    
    Returns:
        Summary text
    """
    with st.status("Step 2: Summary Generation", expanded=True) as status:
        try:
            st.write("Reading transcript...")
            with open("transcript.txt", "r", encoding="utf-8") as f:
                transcript = f.read()
            
            st.write("Generating summary...")
            
            # Initialize model
            model, tokenizer, device = summary_module.initialize_model()
            
            # Generate summary
            summary_text = summary_module.generate_summary(
                transcript, model, tokenizer, device
            )
            
            # Unload model to free GPU memory
            st.write("Freeing GPU memory...")
            summary_module.unload_model()
            clear_gpu_cache()
            log_gpu_memory()
            
            # Save summary
            summary_module.save_summary(summary_text)
            
            st.success("Summary generated")
            status.update(label="Step 2: Summary - Complete", state="complete")
            return summary_text
            
        except Exception as e:
            st.error(f"Summary generation failed: {str(e)}")
            status.update(label="Step 2: Summary - Failed", state="error")
            # Ensure cleanup on error
            try:
                summary_module.unload_model()
                clear_gpu_cache()
            except:
                pass
            raise


def process_mindmap() -> Dict[str, Any]:
    """
    Step 3: Generate mind map from summary.
    
    Returns:
        Mind map dictionary
    """
    with st.status("Step 3: Mind Map Generation", expanded=True) as status:
        try:
            st.write("Reading summary...")
            summary_text = summary_module.read_summary()
            
            st.write("Generating mind map...")
            
            # Initialize model
            model, tokenizer, device = mm.initialize_model()
            
            # Generate mind map
            mindmap = mm.generate_mindmap(summary_text, model, tokenizer, device)
            
            # Enforce word limits on node names
            mindmap = mm.enforce_word_limits(mindmap)
            
            # Unload model to free GPU memory
            st.write("Freeing GPU memory...")
            mm.unload_model()
            clear_gpu_cache()
            
            # Validate
            mm.validate_mindmap(mindmap)
            
            # Save
            mm.save_mindmap(mindmap)
            
            st.success("Mind map generated")
            status.update(label="Step 3: Mind Map - Complete", state="complete")
            return mindmap
            
        except Exception as e:
            st.error(f"Mind map generation failed: {str(e)}")
            status.update(label="Step 3: Mind Map - Failed", state="error")
            # Ensure cleanup on error
            try:
                mm.unload_model()
                clear_gpu_cache()
            except:
                pass
            raise


def process_flashcards() -> list:
    """
    Step 4: Generate flashcards from summary.
    
    Returns:
        List of flashcard dictionaries
    """
    with st.status("Step 4: Flashcard Generation", expanded=True) as status:
        try:
            st.write("Reading summary...")
            summary_text = flashcards_module.read_summary()
            
            st.write("Generating flashcards...")
            
            # Initialize model
            model, tokenizer, device = flashcards_module.initialize_model()
            
            # Generate flashcards
            cards = flashcards_module.generate_flashcards(
                summary_text, model, tokenizer, device
            )
            
            # Unload model to free GPU memory
            st.write("Freeing GPU memory...")
            flashcards_module.unload_model()
            clear_gpu_cache()
            
            # Validate
            flashcards_module.validate_flashcards(cards)
            
            # Save
            flashcards_module.save_flashcards(cards)
            
            st.success(f"Generated {len(cards)} flashcards")
            status.update(label="Step 4: Flashcards - Complete", state="complete")
            return cards
            
        except Exception as e:
            st.error(f"Flashcard generation failed: {str(e)}")
            status.update(label="Step 4: Flashcards - Failed", state="error")
            # Ensure cleanup on error
            try:
                flashcards_module.unload_model()
                clear_gpu_cache()
            except:
                pass
            raise


def process_deepdive(topic: str) -> Dict[str, Any]:
    """
    Step 5: Run deep dive research on topic.
    
    Returns:
        Deep dive results dictionary
    """
    with st.status("Step 5: Deep Dive Research", expanded=True) as status:
        try:
            st.write(f"Researching topic: {topic}")
            
            # Get API credentials from environment or user input
            api_key = os.getenv("GOOGLE_API_KEY")
            cse_id = os.getenv("GOOGLE_CSE_ID")
            
            if not api_key or not cse_id:
                st.warning("Google API credentials not found. Deep dive skipped.")
                st.info("Set GOOGLE_API_KEY and GOOGLE_CSE_ID environment variables to enable.")
                status.update(label="Step 5: Deep Dive - Skipped", state="complete")
                return {"topic": topic, "queries": [], "note": "API credentials not configured"}
            
            st.write("Running multi-query search...")
            results = deepdive.run_deep_dive(topic, api_key, cse_id)
            
            st.write("Saving results...")
            deepdive.save_results(results)
            
            total_results = sum(len(q.get('results', [])) for q in results.get('queries', []))
            st.success(f"Deep dive complete: {total_results} results")
            status.update(label="Step 5: Deep Dive - Complete", state="complete")
            return results
            
        except Exception as e:
            st.error(f"Deep dive failed: {str(e)}")
            status.update(label="Step 5: Deep Dive - Failed", state="error")
            # Don't raise - deep dive is optional
            return {"topic": topic, "queries": [], "error": str(e)}


def initialize_chat_system():
    """
    Step 6: Initialize RAG chat system.
    """
    if st.session_state.chat_system is None:
        with st.spinner("Initializing chat system..."):
            try:
                chat_system = RAGChatSystem()
                chat_system.initialize()
                st.session_state.chat_system = chat_system
                st.success("Chat system ready")
            except Exception as e:
                st.error(f"Failed to initialize chat system: {str(e)}")
                raise


def render_chat_interface():
    """
    Render interactive chat interface.
    """
    st.header("Interactive Chat")
    
    if st.session_state.chat_system is None:
        initialize_chat_system()
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about the content"):
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.write(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    chat_system = st.session_state.chat_system
                    context = chat_system.retrieve_context(prompt)
                    answer = chat_system.generate_answer(prompt, context)
                    st.write(answer)
                    
                    # Add to history
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                    
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": error_msg})


def render_sidebar():
    """Render sidebar with input controls."""
    st.sidebar.title("AI Learning Pipeline")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Input Source")
    
    # Input type selector
    input_mode = st.sidebar.radio(
        "Choose input type:",
        ["File Upload", "YouTube URL"],
        key="input_mode"
    )
    
    uploaded_file = None
    youtube_url = None
    
    if input_mode == "File Upload":
        uploaded_file = st.sidebar.file_uploader(
            "Upload file",
            type=['mp4', 'avi', 'mov', 'mkv', 'mpeg', 'mpg', 'm4v', 'mp3', 'wav', 'm4a', 'flac', 'pdf', 'docx', 'txt'],
            help="Supported: video, audio, or document files (max 500MB)"
        )
        
        # Show file info if uploaded
        if uploaded_file:
            file_size_mb = uploaded_file.size / (1024 * 1024)
            st.sidebar.info(f"File: {uploaded_file.name}\nSize: {file_size_mb:.2f} MB")
    else:
        youtube_url = st.sidebar.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=..."
        )
    
    st.sidebar.markdown("---")
    
    # Processing button
    start_button = st.sidebar.button(
        "Start Processing",
        type="primary",
        disabled=not (uploaded_file or youtube_url),
        use_container_width=True
    )
    
    # Status indicators
    if st.session_state.processing_complete:
        st.sidebar.success("Processing complete!")
    
    return uploaded_file, youtube_url, start_button


def render_transcript_preview():
    """Render transcript preview."""
    if st.session_state.transcript:
        with st.expander("View Transcript", expanded=False):
            st.text_area(
                "Transcript",
                value=st.session_state.transcript,
                height=200,
                disabled=True,
                label_visibility="collapsed"
            )


def render_summary_preview():
    """Render summary preview."""
    if st.session_state.summary:
        with st.expander("View Summary", expanded=True):
            st.write(st.session_state.summary)


def render_mindmap_preview():
    """Render mind map JSON preview."""
    if st.session_state.mindmap:
        with st.expander("View Mind Map JSON", expanded=False):
            st.json(st.session_state.mindmap)


def render_flashcards_interactive():
    """Render interactive flashcards."""
    if st.session_state.flashcards:
        st.subheader("Flashcards")
        
        for idx, card in enumerate(st.session_state.flashcards):
            with st.expander(f"Card {idx + 1}: {card['question'][:50]}..."):
                st.write("**Question:**")
                st.write(card['question'])
                st.write("**Answer:**")
                st.write(card['answer'])


def render_deepdive_results():
    """Render deep dive research results."""
    if st.session_state.deepdive:
        st.subheader("Deep Dive Research")
        
        results = st.session_state.deepdive
        
        if 'note' in results or 'error' in results:
            st.info(results.get('note') or results.get('error'))
            return
        
        topic = results.get('topic', 'Unknown')
        st.write(f"**Topic:** {topic}")
        
        queries = results.get('queries', [])
        
        for query_data in queries:
            query = query_data.get('query', '')
            query_results = query_data.get('results', [])
            
            with st.expander(f"{query} ({len(query_results)} results)", expanded=False):
                for result in query_results[:5]:  # Show top 5 per query
                    st.markdown(f"**[{result['title']}]({result['link']})**")
                    st.write(result['snippet'])
                    st.caption(f"Source: {result['source']}")
                    st.markdown("---")


def main():
    """Main application entry point."""
    
    initialize_session_state()
    
    # Sidebar
    uploaded_file, youtube_url, start_button = render_sidebar()
    
    # Main content
    st.title("AI Learning Pipeline")
    
    if start_button:
        # Reset state for new processing
        st.session_state.processing_complete = False
        st.session_state.transcript = None
        st.session_state.summary = None
        st.session_state.mindmap = None
        st.session_state.flashcards = None
        st.session_state.deepdive = None
        st.session_state.chat_history = []
        st.session_state.chat_system = None
        
        try:
            # Save uploaded file temporarily
            input_path = None
            input_type = None
            
            if uploaded_file:
                # Validate file size (max 500MB)
                file_size_mb = uploaded_file.size / (1024 * 1024)
                if file_size_mb > 500:
                    st.error(f"File too large: {file_size_mb:.2f} MB. Maximum size is 500 MB.")
                    return
                
                # Save file with safe filename
                safe_filename = uploaded_file.name.replace(" ", "_")
                input_path = f"temp_{safe_filename}"
                
                with st.spinner(f"Uploading {uploaded_file.name} ({file_size_mb:.2f} MB)..."):
                    with open(input_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                
                st.success("File uploaded successfully!")
                input_type = detect_input_type(input_path)
                
            elif youtube_url:
                input_type = 'youtube'
            
            # Step 1: Transcription
            transcript_path = process_transcription(input_path, input_type, youtube_url)
            with open(transcript_path, "r", encoding="utf-8") as f:
                st.session_state.transcript = f.read()
            
            # Step 2: Summary
            st.session_state.summary = process_summary()
            
            # Step 3: Mind Map
            st.session_state.mindmap = process_mindmap()
            
            # Step 4: Flashcards
            st.session_state.flashcards = process_flashcards()
            
            # Step 5: Deep Dive (extract topic from summary)
            topic = st.session_state.summary.split('\n')[0][:50]  # First line as topic
            st.session_state.deepdive = process_deepdive(topic)
            
            # Cleanup temp file
            if input_path and os.path.exists(input_path):
                os.remove(input_path)
            
            st.session_state.processing_complete = True
            st.success("All processing steps complete!")
            
        except Exception as e:
            st.error(f"Processing failed: {str(e)}")
            if input_path and os.path.exists(input_path):
                os.remove(input_path)
    
    # Display results if processing is complete
    if st.session_state.processing_complete:
        st.markdown("---")
        
        # Create tabs for different views
        tabs = st.tabs(["Transcript", "Summary", "Mind Map", "Flashcards", "Deep Dive", "Chat"])
        
        with tabs[0]:
            render_transcript_preview()
        
        with tabs[1]:
            render_summary_preview()
        
        with tabs[2]:
            render_mindmap_preview()
        
        with tabs[3]:
            render_flashcards_interactive()
        
        with tabs[4]:
            render_deepdive_results()
        
        with tabs[5]:
            render_chat_interface()


if __name__ == "__main__":
    main()
