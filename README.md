# UniLS 오디오 인코더를 wav2vec 2.0 → Whisper 로

UniLS 3단계 (오디오 → 모션) 의 오디오 인코더를 `facebook/wav2vec2-xls-r-300m` 에서
`openai/whisper-medium.en` 인코더로 바꾸는 패치. [unils-fullbody](https://github.com/ys1039/unils-fullbody) 위에서 동작한다.

> `whisper.py` 는 단독으로 쓸 수 있는 래퍼다 (wav2vec 래퍼와 같은 입출력).
> `patch_whisper.py` 가 고치는 3단계 모델 코드 (`unils_audiogen`) 는 UniLS 원본에서 갈라져 나온 코드라 이 저장소에 없다.

## 왜

UniLS 가 쓰는 wav2vec 2.0 마지막 층은 소리 단위 정보 위주라, 말의 뜻이 몸짓에 반영되기 어렵다는 가설.
받아쓰기로 학습한 Whisper 인코더가 말의 뜻을 더 담는지, 그게 몸짓에 반영되는지를 보려는 실험.

## 무엇을 바꾸나

- `whisper_s3/whisper.py` Whisper 인코더 래퍼. wav2vec 래퍼와 입출력이 같다: (B, 샘플) 16 kHz → (B, 샘플/320, 1024) 50 Hz
  - `whisper` (기본): 4초 창을 30초로 0 패딩 (Whisper 원래 방식) 후 앞 200 프레임만 사용
  - `whisper_crop`: 패딩 없이 실제 길이만 (약 7배 빠르지만 학습 때 못 본 짧은 입력)
  - log-mel 은 HF `WhisperFeatureExtractor` 와 같은 계산이고, 첫 호출 때 차이를 확인한다 (< 1e-3)
- `whisper_s3/patch_whisper.py` UniLS 3단계 모델에 `AUDIO_ENCODER: whisper` 선택지를 더하고 설정 파일을 만든다
  (wav2vec 경로는 글자 그대로 둔다. 미리보기 후 `--apply`)
- `whisper_s3/train_multi.sbatch` GPU 4장 학습 예시. `train.py` 가 GPU 수에 맞춰 반복 수·학습률을 바꾸므로 비교는 같은 GPU 수끼리

## 쓰는 법

```bash
cd UniLS            # unils-fullbody 패치가 적용된 UniLS
python /path/to/whisper_s3/patch_whisper.py           # 미리보기
python /path/to/whisper_s3/patch_whisper.py --apply
sbatch whisper_s3/train_multi.sbatch unils_agp258_A_c96s5_nos_s3only_whisper
```

## 라이선스

라이선스를 따로 부여하지 않는다 (모든 권리 보유). 모델 가중치·데이터는 각 원 출처의 라이선스를 따른다.
