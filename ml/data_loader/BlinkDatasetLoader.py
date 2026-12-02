# -*- coding: utf-8 -*-
"""DatasetLoader + p(t)(_label_blink) 페어 로드.  (egoPPG-BlinkMoE 36f722f 기반)
  {P}_input_et{k}.npy  →  {P}_label_blink{k}.npy   (같은 k = 같은 프레임)
반환: (data_out, labels_out, blink, filename, chunk_id)

blink_shuffle=True (통제 실험): 각 청크에 같은 split의 '다른 청크' p(t)를 준다.
  고정된 무작위 순환 순열(Sattolo)이라 자기 자신은 절대 안 걸린다.
  p(t)의 분포·시간 구조·블링크 빈도는 그대로이고 영상과의 대응만 끊긴다.
  batch 안에서 섞는 방식(torch.roll)과 달리 test(batch 1)에도 똑같이 적용된다.
"""
import zlib

import numpy as np
import torch
from ml.data_loader.DatasetLoader import DatasetLoader


def sattolo_derangement(n, seed):
    rng = np.random.default_rng(seed)
    perm = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        perm[i], perm[j] = perm[j], perm[i]
    return perm


class BlinkDatasetLoader(DatasetLoader):
    def __init__(self, *args, blink_shuffle=False, shuffle_seed=1234, **kwargs):
        self.blink_shuffle = blink_shuffle
        self.shuffle_seed = shuffle_seed
        super().__init__(*args, **kwargs)

    def load_preprocessed_data(self):
        super().load_preprocessed_data()
        first = self.input_signals[0]                      # 보통 'et'
        self.blink_list = [p.replace(f"input_{first}", "label_blink") for p in self.inputs_list[0]]
        n = len(self.blink_list)
        if self.blink_shuffle and n > 1:
            seed = [self.shuffle_seed, zlib.crc32(self.dataset_name.encode())]
            self.blink_source = sattolo_derangement(n, seed)
        else:
            self.blink_source = np.arange(n)

    def __getitem__(self, index):
        data_out, labels_out, filename, chunk_id = super().__getitem__(index)
        blink = np.float32(np.load(self.blink_list[self.blink_source[index]]))   # (T,) in [0,1]
        return data_out, labels_out, torch.from_numpy(blink), filename, chunk_id
