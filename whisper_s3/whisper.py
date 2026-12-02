"""Whisper 인코더를 wav2vec 자리에 꽂는 래퍼 (3단계 오디오 인코더, 고정).

    AUDIO_ENCODER: 'whisper'        openai/whisper-medium.en, 1024차원. 30초로 0 패딩 (Whisper 원래 방식)
    AUDIO_ENCODER: 'whisper_crop'   같은 모델, 패딩 없이 실제 길이만 (위치 임베딩 앞부분만 씀). 7배 가량 빠르다

입출력은 Wav2Vec2Model 래퍼와 같다:  (B, n_samples) 16 kHz 파형 -> (B, n_samples // 320, 1024)  [50 Hz]
3단계는 4초(64,000 샘플) 창 단위로 부르므로 출력은 200 프레임이다. 디코더 cross-attention 은
오디오 위치를 모션 길이에 맞춰 늘려 쓰므로 (transformer.py: linspace) 프레임 수가 조금 달라도 된다.

log-mel 은 transformers WhisperFeatureExtractor 의 torch 경로와 같은 계산이다
(hann 400, hop 160, |STFT|^2 의 마지막 칸 버림, mel 필터, log10, 최대-8 클립, (x+4)/4).
첫 호출 때 feature extractor(numpy)와 비교해 한 번 확인하고 차이를 찍는다.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

N_FFT, HOP, SR, N_SAMPLES = 400, 160, 16000, 480000          # 30초
WHISPER_NAME = "openai/whisper-medium.en"


class WhisperEncoderWrapper(nn.Module):
    def __init__(self, name=WHISPER_NAME, crop=False):
        super().__init__()
        from transformers import WhisperFeatureExtractor, WhisperModel

        self.fe = WhisperFeatureExtractor.from_pretrained(name)
        self.encoder = WhisperModel.from_pretrained(name).get_encoder()
        self.crop = crop
        self.register_buffer("mel_filters", torch.tensor(self.fe.mel_filters, dtype=torch.float32), persistent=False)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.hidden_size = self.encoder.config.d_model
        self._checked = False

    def log_mel(self, audio):
        """(B, n) -> (B, 80, n // 160)  crop 이 아니면 n = 480000 으로 패딩"""
        stft = torch.stft(audio, N_FFT, HOP, window=self.window, return_complex=True)
        mag = stft[..., :-1].abs() ** 2
        mel = self.mel_filters.T @ mag
        log = torch.clamp(mel, min=1e-10).log10()
        log = torch.maximum(log, log.amax(dim=(-2, -1), keepdim=True) - 8.0)
        return (log + 4.0) / 4.0

    def _check(self, audio):
        """첫 호출: 우리 log-mel 과 HF feature extractor 의 차이 (30초 패딩 기준)."""
        import numpy as np

        x = audio[:1].float().cpu().numpy()
        ref = self.fe(x, sampling_rate=SR, return_tensors="np").input_features[0]
        ours = self.log_mel(F.pad(audio[:1].float(), (0, N_SAMPLES - audio.shape[-1])))[0].cpu().numpy()
        d = float(np.abs(ref - ours).max())
        print(f"[whisper] log-mel 차이 (HF 대비) 최대 {d:.2e}, 입력 rms {float(audio.float().pow(2).mean().sqrt()):.4f}"
              f", crop={self.crop}", flush=True)
        assert d < 1e-3, "log-mel 이 HF feature extractor 와 다르다"
        self._checked = True

    def run_encoder(self, feats):
        """WhisperEncoder.forward 와 같은 계산. 길이 검사(3000 고정)만 빼서 crop 을 허용한다."""
        enc = self.encoder
        x = F.gelu(enc.conv1(feats))
        x = F.gelu(enc.conv2(x)).permute(0, 2, 1)
        x = x + enc.embed_positions.weight[: x.shape[1]]
        for layer in enc.layers:
            x = layer(x, None, layer_head_mask=None)[0]
        return enc.layer_norm(x)

    @torch.no_grad()
    def forward(self, audio, ori_sample_rate=16000):
        if ori_sample_rate != SR:
            audio = torchaudio.functional.resample(audio, orig_freq=ori_sample_rate, new_freq=SR)
        n = audio.shape[-1]
        assert n <= N_SAMPLES, f"Whisper 는 30초까지: {n} 샘플"
        if not self._checked:
            self._check(audio)
        n_out = n // 320
        x = audio.float()
        if self.crop:
            pad = (-n) % 320                                       # 길이를 2 x hop 배수로
            x = F.pad(x, (0, pad))
        else:
            x = F.pad(x, (0, N_SAMPLES - n))
        feats = self.log_mel(x).to(self.encoder.conv1.weight.dtype)
        h = self.run_encoder(feats)
        return h[:, :n_out].float()


def whisper_encoder(name, crop=False):
    return WhisperEncoderWrapper(WHISPER_NAME if name in ("whisper", "whisper_crop") else name, crop=crop)
