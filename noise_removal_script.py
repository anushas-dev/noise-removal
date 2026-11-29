import subprocess
import tempfile
from pathlib import Path

import soundfile as sf
from speechbrain.inference.enhancement import SpectralMaskEnhancement
from speechbrain.inference.separation import SepformerSeparation


DOWNLOADS_FOLDER = Path.home() / "Downloads"
INPUT_VIDEO = DOWNLOADS_FOLDER / "input.mp4"
SEPARATION_SAMPLE_RATE = 8000
ENHANCEMENT_SAMPLE_RATE = 16000


def mux_audio_into_video(input_video, input_audio, output_video):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_video),
            "-i",
            str(input_audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-af",
            "loudnorm=I=-16:LRA=11:TP=-1.5",
            "-shortest",
            str(output_video),
        ],
        check=True,
    )


def main():
    if not INPUT_VIDEO.is_file():
        raise FileNotFoundError(f"Input video was not found: {INPUT_VIDEO}")

    separator = SepformerSeparation.from_hparams(
        source="speechbrain/sepformer-wsj02mix",
        savedir="pretrained_models/sepformer",
    )
    enhancer = SpectralMaskEnhancement.from_hparams(
        source="speechbrain/metricgan-plus-voicebank",
        savedir="pretrained_models/metricgan-plus-voicebank",
    )

    with tempfile.TemporaryDirectory(prefix="noise_removal_") as temp_dir:
        temp_dir_path = Path(temp_dir)
        raw_audio = temp_dir_path / "input_mono_8k.wav"

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(INPUT_VIDEO),
                "-map",
                "0:a:0",
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(SEPARATION_SAMPLE_RATE),
                "-ac",
                "1",
                str(raw_audio),
            ],
            check=True,
        )

        separated_sources = separator.separate_file(path=str(raw_audio))[0]

        for speaker_index in range(2):
            speaker_number = speaker_index + 1
            separated_audio_8k = temp_dir_path / f"speaker_{speaker_number}_8k.wav"
            separated_audio_16k = temp_dir_path / f"speaker_{speaker_number}_16k.wav"
            enhanced_audio_temp = temp_dir_path / f"speaker_{speaker_number}_enhanced.wav"

            source = separated_sources[:, speaker_index].detach().cpu().numpy()
            sf.write(str(separated_audio_8k), source, SEPARATION_SAMPLE_RATE)

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(separated_audio_8k),
                    "-ar",
                    str(ENHANCEMENT_SAMPLE_RATE),
                    "-ac",
                    "1",
                    str(separated_audio_16k),
                ],
                check=True,
            )

            enhanced_audio = enhancer.enhance_file(
                str(separated_audio_16k),
                output_filename=str(enhanced_audio_temp),
            )
            waveform = enhanced_audio.detach().cpu().squeeze().numpy()
            peak = abs(waveform).max()
            if peak > 0:
                waveform = waveform * (0.99 / peak)

            speaker_audio = DOWNLOADS_FOLDER / f"{INPUT_VIDEO.stem}_speaker_{speaker_number}_clean.wav"
            speaker_video = DOWNLOADS_FOLDER / f"{INPUT_VIDEO.stem}_speaker_{speaker_number}_preview.mp4"
            sf.write(str(speaker_audio), waveform, ENHANCEMENT_SAMPLE_RATE)
            mux_audio_into_video(INPUT_VIDEO, speaker_audio, speaker_video)

            print(f"Speaker {speaker_number} audio: {speaker_audio}")
            print(f"Speaker {speaker_number} video preview: {speaker_video}")


if __name__ == "__main__":
    main()
