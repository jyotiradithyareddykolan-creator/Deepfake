"""Audio representations: hand-crafted spectral statistics (baseline) and frozen wav2vec2 embeddings."""

from __future__ import annotations

import numpy as np
import torch

SR = 16_000
TRIM_TOP_DB = 35.0


def trim_silence(y: np.ndarray, top_db: float = TRIM_TOP_DB) -> np.ndarray:
    """Strip leading/trailing silence.

    ASVspoof 2019 LA has a known shortcut: the duration of leading/trailing silence alone separates bonafide
    from spoofed speech (Mueller et al., 2021, "Speech is Silver, Silence is Golden"). Trimming in both
    training and inference prevents the classifier from learning that artifact of the dataset.
    """
    import librosa

    if len(y) == 0:
        return y
    trimmed, _ = librosa.effects.trim(y, top_db=top_db, frame_length=512, hop_length=128)
    return trimmed if len(trimmed) >= SR // 4 else y


def center_crop(y: np.ndarray, seconds: float, sr: int = SR) -> np.ndarray:
    n = int(seconds * sr)
    if len(y) <= n:
        return y
    start = (len(y) - n) // 2
    return y[start: start + n]


def spectral_stats(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Classical feature vector: MFCC(+delta) and spectral descriptors, summarised by mean and std over time.

    Unlike the legacy prototype (mean of 40 MFCCs only), this keeps temporal variability (std, deltas) and
    high-frequency descriptors (rolloff, flatness, contrast) where vocoder artifacts typically appear.
    """
    import librosa

    if len(y) < sr // 4:
        y = np.pad(y, (0, sr // 4 - len(y)))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=30, n_fft=512, hop_length=160, n_mels=64)
    d1 = librosa.feature.delta(mfcc)
    spec = np.abs(librosa.stft(y, n_fft=512, hop_length=160)) ** 2
    feats = [
        mfcc, d1,
        librosa.feature.spectral_centroid(S=spec, sr=sr),
        librosa.feature.spectral_bandwidth(S=spec, sr=sr),
        librosa.feature.spectral_rolloff(S=spec, sr=sr, roll_percent=0.95),
        librosa.feature.spectral_flatness(S=spec),
        librosa.feature.spectral_contrast(S=spec, sr=sr, n_bands=6, fmin=100.0),
        librosa.feature.zero_crossing_rate(y, frame_length=512, hop_length=160),
    ]
    m = np.concatenate(feats, axis=0)
    return np.concatenate([m.mean(axis=1), m.std(axis=1)]).astype(np.float32)


class Wav2Vec2Embedder:
    """Frozen self-supervised wav2vec2 encoder; returns time-mean-pooled hidden states for every layer."""

    def __init__(self, model_name: str = "facebook/wav2vec2-base") -> None:
        from transformers import Wav2Vec2Model

        self.name = model_name
        self.model = Wav2Vec2Model.from_pretrained(model_name).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.num_layers = int(self.model.config.num_hidden_layers) + 1  # + CNN/projection output
        self.dim = int(self.model.config.hidden_size)

    @staticmethod
    def _normalise(y: np.ndarray) -> np.ndarray:
        # Matches Wav2Vec2FeatureExtractor(do_normalize=True): zero-mean, unit-variance per utterance.
        return ((y - y.mean()) / np.sqrt(y.var() + 1e-7)).astype(np.float32)

    @torch.inference_mode()
    def all_layers(self, waves: list[np.ndarray]) -> np.ndarray:
        """-> (N, num_layers, dim). Waves in a batch are zero-padded; pooling masks the padding."""
        lengths = [len(w) for w in waves]
        max_len = max(lengths)
        batch = np.zeros((len(waves), max_len), np.float32)
        for i, w in enumerate(waves):
            batch[i, : len(w)] = self._normalise(w)
        out = self.model(torch.from_numpy(batch), output_hidden_states=True)
        hidden = torch.stack(out.hidden_states, dim=1)  # (N, L, T, D)
        t = hidden.shape[2]
        frame_len = self.model._get_feat_extract_output_lengths(torch.tensor(lengths))
        mask = (torch.arange(t)[None, :] < frame_len[:, None]).float()  # (N, T)
        pooled = (hidden * mask[:, None, :, None]).sum(2) / mask.sum(1)[:, None, None].clamp(min=1)
        return pooled.numpy()

    def layer(self, waves: list[np.ndarray], layer: int) -> np.ndarray:
        return self.all_layers(waves)[:, layer, :]
