# BlinkBEAT — BEAT + BlinkMoE

**질문:** egoPPG-BlinkMoE의 blink-gated expert를 BEAT(bottleneck DW-TCN + MPPL)에 붙이면 BEAT보다 HR 추정이 좋아지는가?

이 저장소는 BEAT 코드를 **한 줄도 수정하지 않고** 의존성으로 고정(`juhapark-26.github.io@80ecc20`, `code/beat`, 소스 SHA-256 검사)한 뒤, 그 위에 BlinkMoE를 결합합니다.

```
shared   MITA cross_attention + ConvBlock1-7 + SpatialAttentionGate1-4        (BEAT와 동일)
expert×2 ConvBlock8 → ConvBlock9 → BEAT DW-TCN(위치별) → upsample → upsample2   (BlinkMoE 분기점 ConvBlock8)
gate     g(t) = BlinkGate(p(t))   hidden 16, layers 3, shallow head            (BlinkMoE 기본값 그대로)
fusion   f = (1-g)·f_normal + g·f_blink   (full T=128)
head     poolspa + ConvBlock10
loss     L_wave + 0.1·L_spec + λ(step)·L_MPPL                                   (BEAT 그대로)
```

파라미터: BEAT 12,095,698 → BlinkBEAT 12,370,723 (**+275,025, +2.27%**: expert tail 254,720 + adapter 18,560 + gate 1,745).

## 공정성: 테스트로 확인된 것

| 항목 | 확인 방법 |
|---|---|
| BlinkBEAT의 두 expert는 초기화 시 BEAT와 **bit-identical** | BEAT 공식 `build_fresh_paper_model` 결과를 복사, SHA-256 비교 (매 run마다 fail-closed) |
| 초기화 시 BlinkBEAT 출력 = BEAT 출력 (모든 p(t)에 대해) | `tests/test_model.py` |
| 이 저장소의 학습 루프로 학습한 BEAT = BEAT 공식 루프 결과 (**bitwise**) | `tests/test_loop_fidelity.py` (MPPL 활성 상태 1 epoch, 모든 가중치·loss 일치) |
| window 단위 HR 기록의 MAE = BEAT 공식 집계 MAE | `tests/test_evaluation.py` + 매 run 런타임 assert |
| 같은 (seed, fold)이면 split·데이터 순서·augmentation·초기화가 BEAT와 짝을 이룸 | 같은 loader/seed 경로 사용 (fidelity 테스트로 간접 확인) |

따라서 `beat_reference`(이 루프로 학습한 BEAT)와 `blinkbeat`의 차이는 **MoE/게이팅에서만** 나옵니다.

## 설치

```bash
# 1) BEAT (pinned)
git clone https://github.com/juhapark-26/juhapark-26.github.io.git
git -C juhapark-26.github.io checkout 80ecc20
pip install -e juhapark-26.github.io/code/beat      # BEAT README의 torch 설치 절차를 먼저 따를 것

# 2) egoPPG (pinned, BEAT가 PulseFormer와 공식 evaluator를 여기서 읽음)
git clone https://github.com/eth-siplab/egoPPG.git third_party/egoPPG
git -C third_party/egoPPG checkout 5bb8437a13bfa4ee8ced89126dec66db4c40f4c0

# 3) 이 패키지
pip install -e blinkbeat

export BEAT_EGOPPG_ROOT=$PWD/third_party/egoPPG
export BEAT_DATA_ROOT=/path/to/CL128_Down1_W128_H48_LabelDiffStandardized_VideoTypeDiffStandardized
# 선택: export BLINKBEAT_OUTPUT_ROOT=/path/to/outputs   (기본: blinkbeat/outputs)
```

ImageNet ResNet18 캐시는 BEAT README 3단계와 동일하게 미리 받아 둡니다.

## 데이터: blink p(t) 청크

egoPPG-BlinkMoE의 `blink/` 파이프라인(1–4단계)을 실행해 `BEAT_DATA_ROOT`에 `{P}_label_blink{k}.npy`를 만듭니다. `build_label_blink.py`의 `SAVE`가 바로 이 디렉터리입니다. 로더는 모든 split의 blink 파일 존재, 길이 128, 값 범위 [0,1]을 검사하고 하나라도 어긋나면 중단합니다.

## 실행

```bash
cd blinkbeat
# 1 run
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/blinkbeat.yaml --seed 0 --fold 0 --device cuda:0

# 전체 비교 실험: 3 config × 3 seed × 5 fold = 45 run (완료 run은 skip, 중단된 run은 자동 resume)
GPU=0 SEEDS="0 1 2" CONFIGS="beat_reference blinkbeat blinkbeat_shuffled" bash scripts/run_sweep.sh
# GPU가 여러 개면 CONFIGS나 SEEDS를 나눠 GPU별로 하나씩 실행

# 판정
python scripts/compare.py --root outputs --baseline beat_reference \
    --candidates blinkbeat blinkbeat_shuffled --json outputs/compare.json
```

| config | 역할 |
|---|---|
| `beat_reference` | BEAT 최종 모델 (`beat.yaml`과 loss/학습/평가 동일). **baseline** |
| `blinkbeat` | 제안: BEAT + BlinkMoE, expert별 DW-TCN |
| `blinkbeat_shuffled` | **핵심 대조군**: 파라미터 수 동일, p(t)를 다른 clip의 것으로 교체 (train/valid/test 모두) |
| `blinkbeat_shared_adapter` | ablation: 두 expert가 DW-TCN 하나를 공유 (+256,465) |
| `blinkbeat_direct_gate` | ablation: g = p (gate encoder 없음) |
| `blinkbeat_residual_gate` | ablation: g = σ(logit p + net(p)), 초기 g = p |

`--seed`는 `experiment.seed`와 `initialization.seed`를 함께 바꿉니다. BEAT 프로토콜상 **seed가 train/valid 참가자 split도 바꾸므로**, 비교는 항상 같은 (seed, fold) 쌍끼리만 합니다(`compare.py`가 자동 처리).

### BEAT 공식 launcher로 이미 학습한 체크포인트가 있다면

```bash
python scripts/evaluate.py --config configs/beat_reference.yaml --fold 0 --seed 0 \
    --checkpoint /path/to/beat/outputs/.../fold_0/best_model_weights.pt --output-name beat_official
python scripts/compare.py --baseline beat_official --candidates blinkbeat
```

## 출력 (`outputs/<name>/seed_<s>/fold_<f>/`)

- `metrics.json`: BEAT 공식 지표(HR MAE/RMSE/MAPE/Pearson, waveform), blink 사분위별 MAE, 초기화·파라미터·shape audit
- `per_window.csv`: 60초 test window별 GT/예측 HR, |오차|, blink 비율, gate 평균, corr(g, p)
- `train_log.jsonl`: epoch별 loss 구성요소, MPPL 가중치, **gate 평균/표준편차/corr(g,p), expert 발산율(%)**
- `test_traces.npz`: 참가자별 예측·GT·p(t)·g(t) (그림용). **egoPPG-DB 파생 데이터이므로 데이터 이용 약관 범위 밖으로 공유 금지**
- `best_model_weights.pt`: BEAT `scripts/evaluate.py`와 같은 state dict 형식

## 판정 기준 (실험 전에 고정할 것을 권장)

"BEAT보다 좋다"고 주장하려면 아래를 **모두** 만족해야 합니다.

1. 3 seed 평균의 5-fold 평균 HR MAE가 `beat_reference`보다 낮음
2. 15개 (seed, fold) 쌍의 ΔMAE에 대해 paired Wilcoxon p < 0.05
3. window 단위 ΔMAE의 참가자 cluster-bootstrap 95% CI가 0을 포함하지 않음
4. **`blinkbeat_shuffled`에서는 이득이 사라지거나 유의하게 줄어듦**. 줄지 않으면 이득은 blink 정보가 아니라 용량(+2.27%)이나 앙상블 효과
5. (기전 근거) 이득이 blink 상위 사분위(Q4) window에 집중되고, 학습 후 corr(g, p) > 0

## 주의 사항

- **gate는 학습 초기에 gradient를 받지 못함**: 두 expert가 동일하게 초기화되어 ∂L/∂g = 0입니다(테스트로 확인). expert가 (1−g), g로 스케일된 gradient 차이만으로 갈라진 뒤에야 gate가 학습됩니다. `train_log.jsonl`의 `expert_divergence_percent`와 `train_gate_blink_corr`를 반드시 확인하세요. 발산율이 계속 ~0%면 사실상 단일 네트워크입니다.
- **BlinkMoE 원 코드의 blink-shuffle 대조군 결함**: `torch.roll(b, 1, dims=0)`는 test batch size가 1이라 test에서 아무 효과가 없었습니다(학습은 shuffled, 평가는 real p). 여기서는 데이터셋 단위 고정 derangement로 모든 split에 일관되게 적용합니다.
- validation 선택은 BEAT와 같이 waveform MSE만 사용합니다. test 지표로 config를 고르지 마세요.
- `fixed` gate(g=0.5)는 용량 대조군이 아닙니다. 동일 초기화와 동일 gradient 때문에 BEAT와 사실상 같아집니다. 용량 대조군은 `blinkbeat_shuffled`입니다.
- BEAT 소스 라이선스는 아직 정해지지 않았습니다(BEAT `LICENSE.md`). 이 패키지는 BEAT 소스를 포함하지 않지만, 공개 전에는 BEAT 저자 확인이 필요합니다.

## 테스트 (CPU, 데이터·GPU 불필요)

```bash
export BEAT_EGOPPG_ROOT=/path/to/egoPPG BLINKBEAT_BEAT_ROOT=/path/to/juhapark-26.github.io/code/beat
PYTHONPATH=src:tests python -m unittest discover -s tests -v          # 14 tests, ~2분
BLINKBEAT_SLOW_TESTS=1 PYTHONPATH=src:tests python -m unittest test_end_to_end -v   # +4분: train→evaluate→compare
```
