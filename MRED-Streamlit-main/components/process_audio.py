import time
import audresample
import numpy as np


def process_audio_chunk(chunk, sample_rate, audio_model):

    if len(chunk.shape) == 2 and chunk.shape[1] > 1:
        chunk = np.mean(chunk, axis=1)

    
    if sample_rate != 16000:
        chunk = audresample.resample(chunk, sample_rate, 16000)

    pred = audio_model(chunk, 16000)


    arousal = 6 * pred['logits'][0][0] - 3
    dominance = 6 * pred['logits'][0][1] - 3
    valence = 6 * pred['logits'][0][2] - 3

    emotion_scores = {
        "arousal": arousal,
        "dominance": dominance,
        "valence": valence
    }


    return emotion_scores
