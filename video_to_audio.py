from moviepy import VideoFileClip
import os


def mp4_to_mp3(video_path: str, mp3_path: str = None) -> str:
    """
    Convert an MP4 video file to MP3 audio.

    Args:
        video_path: Path to the input MP4 file
        mp3_path: Output MP3 path (optional)

    Returns:
        Path to the generated MP3 file
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if mp3_path is None:
        base_name = os.path.splitext(video_path)[0]
        mp3_path = f"{base_name}.mp3"

    video = VideoFileClip(video_path)

    if video.audio is None:
        video.close()
        raise ValueError("The provided video has no audio track")

    # Save audio at 44.1kHz for broad compatibility
    video.audio.write_audiofile(
        mp3_path,
        codec="libmp3lame",
        fps=44100,
        logger=None,
    )

    video.close()
    return mp3_path


if __name__ == "__main__":
    video_file = "lectures.mp4"
    output_audio = mp4_to_mp3(video_file)
    print(f"MP3 saved at: {output_audio}")
