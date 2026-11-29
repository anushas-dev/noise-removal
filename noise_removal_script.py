import subprocess
import torchaudio
from speechbrain.inference.separation import SepformerSeparation as separator

input_video = "input.mp4"
raw_audio = "temp_raw_8k.wav"

# 1. Extract mono audio at 8kHz (required by this SepFormer model)
subprocess.run([
    "ffmpeg", "-y", "-i", input_video, "-vn",
    "-acodec", "pcm_s16le", "-ar", "8000", "-ac", "1", raw_audio
], check=True)

# 2. Separate the two voices
model = separator.from_hparams(
    source="speechbrain/sepformer-wsj02mix",
    savedir="pretrained_models/sepformer"
)
est_sources = model.separate_file(path=raw_audio)

# 3. Save both speakers separately
torchaudio.save("speaker_1.wav", est_sources[:, :, 0].detach().cpu(), 8000)
torchaudio.save("speaker_2.wav", est_sources[:, :, 1].detach().cpu(), 8000)

print("Listen to speaker_1.wav and speaker_2.wav to see which one is you.")
