import numpy as np
import librosa

def load_wav(path):
    audio, sr = librosa.load(path, sr=None)
    return audio, sr

def detect_sentence_boundaries(audio, sr, min_silence=0.12, silence_threshold=0.04):
    """
    Detect sentence boundaries using silence gaps between spoken segments.
    
    min_silence: minimum seconds of silence to be considered a sentence break
    silence_threshold: amplitude threshold under which is considered silence
    """

    # Compute short-time energy (audio activity)
    frame_length = int(0.03 * sr)
    hop_length = int(0.015 * sr)

    energy = np.array([
        np.sum(np.abs(audio[i:i+frame_length]**2))
        for i in range(0, len(audio) - frame_length, hop_length)
    ])

    # Normalize energy
    energy = energy / np.max(energy + 1e-9)

    silence_frames = energy < silence_threshold

    boundaries = []
    start = 0
    frame_time = hop_length / sr

    silence_counter = 0

    for i, silent in enumerate(silence_frames):
        if silent:
            silence_counter += 1
        else:
            # If we had a long enough silence → it's a boundary
            if silence_counter * frame_time >= min_silence:
                end = i * frame_time
                boundaries.append((start, end))
                start = end
            silence_counter = 0

    # Final sentence
    boundaries.append((start, len(audio)/sr))

    return boundaries

def match_sentences_to_boundaries(sentences, boundaries):
    """
    If sentences count != boundaries count,
    we distribute timings proportionally.
    """
    if len(sentences) == len(boundaries):
        # Perfect alignment
        return [
            (start, end, sentences[i])
            for i, (start, end) in enumerate(boundaries)
        ]

    # fallback — proportional mapping
    total = boundaries[-1][1]
    chunk = total / len(sentences)

    out = []
    t = 0
    for s in sentences:
        out.append((t, t + chunk, s))
        t += chunk

    return out
