#!/usr/bin/env python
"""Whisper 오디오 인코더 선택지를 UniLS_v6 에 더한다 (기존 wav2vec 경로는 그대로).

    cd /path/to/UniLS
    python /path/to/unils_body/whisper_s3/patch_whisper.py          # 미리보기 (아무것도 안 씀)
    python /path/to/unils_body/whisper_s3/patch_whisper.py --apply

하는 일
  1. core/models/modules/whisper.py  새 파일 (whisper_s3/whisper.py 복사)
  2. core/models/modules/__init__.py  import 한 줄 추가
  3. core/models/unils_audiogen/models.py
       AUDIO_DIMS 에 whisper / whisper_crop (1024) 추가
       _build_audio_encoder 에 whisper 분기 추가 (wav2vec / mimi 분기는 글자 그대로)
  4. configs/unils_agp258_A_c96s5_nos_s3only_{whisper,whisper_crop,g4}.yaml
       nos_s3only 를 복사해 MODEL.NAME 과 AUDIO_ENCODER 만 바꾼다.
       g4 = wav2vec 그대로, 이름만 다르다 (GPU 4개 학습 조건의 wav2vec 기준선)
고치는 파일은 <파일>.bak_whisper 로 먼저 복사한다. 각 치환은 정확히 한 곳에 맞아야 하고,
아니면 아무것도 쓰지 않고 멈춘다. 이미 적용됐으면 건너뛴다.
"""
import argparse
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "configs/unils_agp258_A_c96s5_nos_s3only.yaml"


def sub1(text, old, new, what):
    n = text.count(old)
    if n != 1:
        sys.exit(f"[중단] {what}: 기준 문자열이 {n}곳에 있다 (1곳이어야 함)\n  {old!r}")
    return text.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if not os.path.isdir("core/models/unils_audiogen"):
        sys.exit("UniLS_v6 루트에서 실행할 것")
    writes = {}

    # 1
    src = open(os.path.join(HERE, "whisper.py"), encoding="utf-8").read()
    writes["core/models/modules/whisper.py"] = src

    # 2
    p = "core/models/modules/__init__.py"
    t = open(p, encoding="utf-8").read()
    if "WhisperEncoderWrapper" not in t:
        t = sub1(t, "from .wav2vec import Wav2Vec2Model\n",
                 "from .wav2vec import Wav2Vec2Model\nfrom .whisper import WhisperEncoderWrapper, whisper_encoder\n",
                 "__init__ import")
        writes[p] = t

    # 3
    p = "core/models/unils_audiogen/models.py"
    t = open(p, encoding="utf-8").read()
    if '"whisper"' not in t:
        t = sub1(t, 'AUDIO_DIMS = {"wav2vec": 1024, "mimi": 512}',
                 'AUDIO_DIMS = {"wav2vec": 1024, "mimi": 512, "whisper": 1024, "whisper_crop": 1024}',
                 "AUDIO_DIMS")
        t = sub1(t, '        if self._audio_encoder_name == "wav2vec":\n'
                    '            encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")\n',
                 '        if self._audio_encoder_name.startswith("whisper"):\n'
                 '            # [whisper] whisper_s3/patch_whisper.py 가 더했다\n'
                 '            from core.models.modules import whisper_encoder\n'
                 '            encoder = whisper_encoder(self._audio_encoder_name,\n'
                 '                                      crop=self._audio_encoder_name == "whisper_crop")\n'
                 '        elif self._audio_encoder_name == "wav2vec":\n'
                 '            encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")\n',
                 "_build_audio_encoder")
        writes[p] = t

    # 4
    base = open(BASE, encoding="utf-8").read()
    for tag, enc in (("whisper", "whisper"), ("whisper_crop", "whisper_crop"), ("g4", "wav2vec")):
        t = sub1(base, "  NAME: 'UniLSAgp258Ac96s5_nos_s3only'\n",
                 f"  NAME: 'UniLSAgp258Ac96s5_nos_s3only_{tag}'\n", f"{tag} NAME")
        t = sub1(t, "  AUDIO_ENCODER: 'wav2vec'\n", f"  AUDIO_ENCODER: '{enc}'\n", f"{tag} AUDIO_ENCODER")
        t = (f"# [whisper_s3] nos_s3only 를 복사해 MODEL.NAME 과 AUDIO_ENCODER={enc} 만 바꿨다 (patch_whisper.py).\n"
             f"# 여러 GPU 로 돌리면 train.py 가 ITER/LR 을 GPU 수로 보정한다 -> 비교는 같은 GPU 수끼리.\n" + t)
        writes[f"configs/unils_agp258_A_c96s5_nos_s3only_{tag}.yaml"] = t

    for p, t in writes.items():
        old = open(p, encoding="utf-8").read() if os.path.exists(p) else None
        if old == t:
            print(f"  같음      {p}")
            continue
        print(f"  {'고침' if old is not None else '새 파일'}  {p}")
        if a.apply:
            if old is not None and not os.path.exists(p + ".bak_whisper"):
                shutil.copy2(p, p + ".bak_whisper")
            with open(p, "w", encoding="utf-8", newline=chr(10)) as fh:
                fh.write(t)
    print("적용함" if a.apply else "미리보기만 했다. --apply 로 쓴다")
    if a.apply:
        os.system("diff core/models/unils_audiogen/models.py.bak_whisper core/models/unils_audiogen/models.py")


if __name__ == "__main__":
    main()
