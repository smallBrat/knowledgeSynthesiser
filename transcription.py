import os
import torch
from faster_whisper import WhisperModel
from video_to_audio import mp4_to_mp3


def format_timestamp(seconds: float) -> str:
    """
    Convert seconds to HH:MM:SS format.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted timestamp string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def transcribe_audio(audio_file: str = "audio.wav") -> str:
    """
    Transcribe audio using Whisper Large v3 Turbo via faster-whisper.
    
    Args:
        audio_file: Path to the audio file to transcribe
        
    Returns:
        The complete transcript text
    """
    # Determine device and compute type
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    # Load model with minimal logging
    model = WhisperModel(
        "large-v3-turbo",
        device=device,
        compute_type=compute_type
    )
    
    # Transcribe audio
    segments, info = model.transcribe(audio_file, beam_size=5)
    
    # Merge all segments into final transcript
    transcript = " ".join([segment.text.strip() for segment in segments])
    
    return transcript


def transcribe_audio_with_timestamps(audio_file: str = "audio.wav", output_file: str = "transcript.txt") -> str:
    """
    Transcribe audio with timestamps and save to file.
    
    Args:
        audio_file: Path to the audio file to transcribe
        output_file: Path to save the transcript with timestamps
        
    Returns:
        The complete transcript text (without timestamps)
    """
    # Determine device and compute type
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    # Load model with minimal logging
    model = WhisperModel(
        "large-v3-turbo",
        device=device,
        compute_type=compute_type
    )
    
    # Transcribe audio
    segments, info = model.transcribe(audio_file, beam_size=5)
    
    # Write timestamped transcript to file
    with open(output_file, "w", encoding="utf-8") as f:
        for segment in segments:
            start_time = format_timestamp(segment.start)
            end_time = format_timestamp(segment.end)
            text = segment.text.strip()
            f.write(f"[{start_time} → {end_time}] {text}\n")
    
    # Merge all segments into final transcript
    transcript = " ".join([segment.text.strip() for segment in segments])
    
    return transcript


if __name__ == "__main__":
    audio_file = "lectures.mp3"

    if os.path.exists(audio_file):
        print(f"Transcribing audio from {audio_file}...")
        transcript = transcribe_audio_with_timestamps(audio_file, "transcript.txt")
        print(f"Transcript saved to transcript.txt")
    else:
        print(f"Audio file '{audio_file}' not found.")
        print("Please ensure lectures.mp3 exists in the current directory.")
