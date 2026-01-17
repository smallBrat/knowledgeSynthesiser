import os
import sys
import torch
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple
from faster_whisper import WhisperModel
import logging
import yt_dlp

# Suppress verbose logging from libraries
logging.getLogger('faster_whisper').setLevel(logging.ERROR)
logging.getLogger('yt_dlp').setLevel(logging.ERROR)


class YouTubeTranscriber:
    """YouTube video transcription pipeline using Whisper and captions fallback."""
    
    def __init__(self):
        """Initialize the transcriber with Whisper model."""
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_type = "float16" if self.device == "cuda" else "int8"
        self.use_captions = False  # Track if captions were used
        
        print(f"Using device: {self.device}")
        print(f"Compute type: {self.compute_type}")
        print("Loading Whisper model (large-v3-turbo)...")
        
        try:
            self.model = WhisperModel(
                "large-v3-turbo",
                device=self.device,
                compute_type=self.compute_type
            )
            print("Model loaded successfully.\n")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            raise
    
    def _is_headless_environment(self) -> bool:
        """
        Detect if running in a headless/container environment.
        
        Returns:
            True if likely in headless environment
        """
        # Check common environment indicators
        headless_indicators = [
            'CI',  # CI/CD pipelines
            'CONTAINER',
            'DOCKER',
            'KUBERNETES',
            'OPENSHIFT',
            'NOMAD',
            'HEROKU',
            'LAMBDA',
            'COLAB',
        ]
        
        for var in headless_indicators:
            if var in os.environ:
                return True
        
        # Check if DISPLAY is set (Unix/Linux)
        if 'DISPLAY' not in os.environ and sys.platform != 'win32':
            return True
        
        return False
    
    def _get_base_ydl_opts(self) -> dict:
        output_path = "audio_downloads"
        os.makedirs(output_path, exist_ok=True)

        return {
            # Output
            'outtmpl': os.path.join(output_path, '%(id)s.%(ext)s'),

            # Auth
            'cookiefile': 'cookies.txt',

            # 🔥 FORCE ANDROID CLIENT (THIS FIXES 403)
            'extractor_args': {
                'youtube': {
                    'player_client': ['android'],
                    'player_skip': ['webpage'],
                }
            },

            # Format
            'format': 'bestaudio/best',

            # Network hardening
            'retries': 10,
            'fragment_retries': 10,
            'concurrent_fragment_downloads': 1,

            # Headers
            'http_headers': {
                'User-Agent':
                    'com.google.android.youtube/18.11.34 (Linux; U; Android 13)',
                'Accept-Language': 'en-US,en;q=0.9',
            },

            # FFmpeg
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
                'preferredquality': '192',
            }],

            # Stability
            'quiet': True,
            'no_warnings': True,
            'nocheckcertificate': True,
        }
    
    def _validate_cookies_file(self) -> bool:
        """
        Validate that cookies.txt file exists and is readable.
        
        Returns:
            True if cookies.txt is valid, False otherwise
        """
        if not os.path.exists('cookies.txt'):
            print("\nERROR: cookies.txt not found in script directory")
            print("This file is required for YouTube authentication.")
            print("\nTo export cookies:")
            print("  1. Install 'Get cookies.txt LOCALLY' browser extension")
            print("  2. Go to https://www.youtube.com (stay logged in)")
            print("  3. Click extension icon to export cookies")
            print("  4. Save as cookies.txt in the script directory")
            return False
        
        # Check file is readable
        try:
            with open('cookies.txt', 'r') as f:
                first_line = f.readline().strip()
                # Netscape format should start with # or contain domain
                if not first_line:
                    print("ERROR: cookies.txt is empty")
                    return False
        except Exception as e:
            print(f"ERROR: Cannot read cookies.txt: {str(e)}")
            return False
        
        return True
    
    def _parse_caption_json(self, caption_data: dict, duration: float) -> List[dict]:
        """
        Parse YouTube caption JSON into segment format.
        
        Args:
            caption_data: JSON caption data
            duration: Video duration for inferring timestamps
        
        Returns:
            List of segments with text and timestamps
        """
        segments = []
        
        try:
            events = caption_data.get('events', [])
            
            for event in events:
                if 'tStartMs' not in event:
                    continue
                
                start_ms = int(event.get('tStartMs', 0))
                start_sec = start_ms / 1000.0
                
                # Duration of caption (default 5 seconds if not specified)
                dur_ms = int(event.get('dDurationMs', 5000))
                end_sec = (start_ms + dur_ms) / 1000.0
                
                # Cap end time to video duration
                if duration and end_sec > duration:
                    end_sec = duration
                
                # Extract text
                text_parts = []
                for seg in event.get('segs', []):
                    if 'utf8' in seg:
                        text_parts.append(seg['utf8'])
                
                text = ''.join(text_parts).strip()
                
                if not text:
                    continue
                
                # Create segment object compatible with Whisper format
                segment = type('Segment', (), {
                    'start': start_sec,
                    'end': end_sec,
                    'text': text,
                    'id': len(segments)
                })()
                
                segments.append(segment)
        
        except Exception as e:
            print(f"Error parsing captions: {str(e)}")
        
        return segments
    
    def _download_youtube_content(self, url: str) -> Optional[str]:
        """
        Download YouTube audio using cookies.txt authentication.
        
        Always uses cookies for bot detection avoidance.
        
        Args:
            url: YouTube video URL
        
        Returns:
            Path to downloaded audio file, or None if failed
        """
        # Validate cookies file exists
        if not self._validate_cookies_file():
            return None
        
        print("Downloading YouTube audio using cookies...")
        
        try:
            yt_dlp_opts = self._get_base_ydl_opts()
            
            with yt_dlp.YoutubeDL(yt_dlp_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                audio_path = os.path.join("audio_downloads", f"{info['id']}.wav")
            
            if os.path.exists(audio_path):
                print(f"Downloaded: {audio_path}")
                return audio_path
            else:
                print("ERROR: Download completed but audio file not found")
                return None
        
        except Exception as e:
            error_msg = str(e).lower()
            
            if "cookies" in error_msg or "auth" in error_msg or "sign in" in error_msg:
                print("\nERROR: Authentication failed with cookies.txt")
                print("The cookies file may be expired or invalid.")
                print("\nTo fix:")
                print("  1. Go to https://www.youtube.com in your browser")
                print("  2. Log in to your account")
                print("  3. Re-export cookies using the extension")
                print("  4. Replace cookies.txt with the new file")
                return None
            else:
                print(f"\nERROR: Download failed: {str(e)}")
                return None
    
    def _is_valid_youtube_url(self, url: str) -> bool:
        """
        Validate YouTube URL format.
        
        Args:
            url: URL to validate
        
        Returns:
            True if valid YouTube URL, False otherwise
        """
        youtube_domains = ['youtube.com', 'youtu.be', 'youtube-nocookie.com']
        return any(domain in url.lower() for domain in youtube_domains)
    
    def _convert_to_whisper_format(self, audio_path: str) -> str:
        """
        Convert audio to Whisper-compatible format (mono, 16 kHz, WAV).
        
        Args:
            audio_path: Path to input audio file
        
        Returns:
            Path to converted audio file
        """
        import librosa
        import soundfile as sf
        
        print("Converting audio to Whisper format (mono, 16 kHz)...")
        
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)
            
            # Output path
            output_path = audio_path.rsplit('.', 1)[0] + '_whisper.wav'
            
            # Save converted audio
            sf.write(output_path, audio, 16000)
            
            print(f"Converted: {output_path}")
            
            # Remove original if different
            if output_path != audio_path and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except:
                    pass
            
            return output_path
        
        except Exception as e:
            raise RuntimeError(f"Audio conversion failed: {str(e)}")
    
    def transcribe_audio(self, audio_path: str) -> List[dict]:
        """
        Transcribe audio using Whisper model.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            List of transcription segments with timestamps
        """
        print("Transcribing audio...")
        
        try:
            # Transcribe with no_grad for efficiency
            with torch.no_grad():
                segments, info = self.model.transcribe(
                    audio_path,
                    beam_size=5,
                    language=None  # Auto-detect language
                )
                
                # Convert generator to list to capture all segments
                segments_list = list(segments)
            
            print(f"Transcribed {len(segments_list)} segments")
            print(f"Detected language: {info.language}")
            
            return segments_list
        
        except Exception as e:
            raise RuntimeError(f"Transcription failed: {str(e)}")
    
    def format_timestamp(self, seconds: float) -> str:
        """
        Format seconds to HH:MM:SS format.
        
        Args:
            seconds: Time in seconds
        
        Returns:
            Formatted timestamp string
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    
    def save_transcript(self, segments: List[dict], output_file: str = "transcript.txt", source: str = "whisper") -> None:
        """
        Save transcript with timestamps to file.
        
        Args:
            segments: List of transcription segments
            output_file: Output filename
            source: Source of transcript (whisper)
        """
        print(f"Saving transcript to {output_file}...")
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                # Write source info as comment
                f.write("Using Whisper transcription (audio download)\n\n")
                
                for segment in segments:
                    # Skip very short or empty segments
                    text = segment.text.strip()
                    if len(text) < 2:
                        continue
                    
                    # Format timestamps
                    start = self.format_timestamp(segment.start)
                    end = self.format_timestamp(segment.end)
                    
                    # Write line in format: [HH:MM:SS → HH:MM:SS] Text
                    line = f"[{start} → {end}] {text}"
                    f.write(line + '\n')
            
            print(f"Transcript saved: {output_file}\n")
        
        except Exception as e:
            raise RuntimeError(f"Failed to save transcript: {str(e)}")
    
    def transcribe_youtube_video(self, url: str) -> None:
        """
        Complete pipeline: download audio, transcribe with Whisper, save transcript.
        
        Args:
            url: YouTube video URL
        """
        audio_path = None
        
        try:
            # Validate URL
            if not self._is_valid_youtube_url(url):
                raise ValueError("Invalid YouTube URL")
            
            # Download audio (enforces authentication requirements)
            audio_path = self._download_youtube_content(url)
            
            if not audio_path:
                raise RuntimeError("Could not download YouTube audio. See instructions above.")
            
            # Convert to Whisper format
            converted_audio = self._convert_to_whisper_format(audio_path)
            
            # Transcribe
            segments = self.transcribe_audio(converted_audio)
            
            # Save transcript
            self.save_transcript(segments)
            
            # Cleanup
            if os.path.exists(converted_audio):
                try:
                    os.remove(converted_audio)
                except:
                    pass
        
        except ValueError as e:
            print(f"Input error: {str(e)}")
        except RuntimeError as e:
            print(f"Runtime error: {str(e)}")
        except KeyboardInterrupt:
            print("\nTranscription cancelled.")
        except Exception as e:
            print(f"Unexpected error: {str(e)}")
        finally:
            # Cleanup any remaining temporary files
            if audio_path and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except:
                    pass
    
    def save_transcript(self, segments: List[dict], output_file: str = "transcript.txt") -> None:
        """
        Save transcript with timestamps to file.
        
        Args:
            segments: List of transcription segments
            output_file: Output filename
        """
        print(f"Saving transcript to {output_file}...")
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                for segment in segments:
                    # Skip very short or empty segments
                    text = segment.text.strip()
                    if len(text) < 2:
                        continue
                    
                    # Format timestamps
                    start = self.format_timestamp(segment.start)
                    end = self.format_timestamp(segment.end)
                    
                    # Write line in format: [HH:MM:SS → HH:MM:SS] Text
                    line = f"[{start} → {end}] {text}"
                    f.write(line + '\n')
            
            print(f"Transcript saved: {output_file}\n")
        
        except Exception as e:
            raise RuntimeError(f"Failed to save transcript: {str(e)}")


def main():
    """Main entry point for the YouTube transcriber."""
    print("YouTube Transcription Pipeline")
    print("=" * 50)
    print("This tool transcribes YouTube videos using Whisper.\n")
    
    try:
        # Initialize transcriber
        transcriber = YouTubeTranscriber()
        
        # Get URL from user
        url = input("Enter YouTube URL: ").strip()
        
        if not url:
            print("No URL provided.")
            return
        
        # Transcribe
        transcriber.transcribe_youtube_video(url)
        
        print("Done!")
    
    except KeyboardInterrupt:
        print("\nExiting...")
        sys.exit(0)
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
