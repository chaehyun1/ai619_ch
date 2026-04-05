# spleen_segmentation

Spleen CT Segmentation 모델의 테스트 환경.

| 모델 | 모달리티 | 아키텍처 | 데이터셋 |
|------|---------|---------|---------|
| Spleen Seg | 3D CT | UNet (MONAI Bundle) | MSD Task09 Spleen |

## 1. 환경 설정 (Anaconda)

```bash
conda create -n AI619 python=3.11 -y
conda activate AI619

# PyTorch 설치 (CUDA 12.4)
pip install torch==2.4.0+cu124 torchvision==0.19.0+cu124 --index-url https://download.pytorch.org/whl/cu124

# 나머지 의존성
pip install -r requirements.txt
```

## 2. 데이터셋 및 모델 다운로드

```bash
conda activate AI619

# 전체 다운로드 (MONAI 번들 + MSD 데이터셋)
python setup_bundles.py

# 개별 다운로드
python setup_bundles.py --bundles-only      # MONAI 번들(모델 가중치)만
python setup_bundles.py --datasets-only     # MSD 데이터셋만 (Spleen)
```

다운로드 후 디렉토리 구조:

```
spleen_segmentation/
├── bundles/
│   └── spleen_ct_segmentation/
└── data/
    └── msd/
        └── Task09_Spleen/
```

## 3. 모델 실행

```bash
# GPU 실행 (기본)
python run.py tool=spleen_seg device=gpu

# CPU 실행
python run.py tool=spleen_seg device=cpu

# 특정 CT 볼륨 지정
python run.py tool=spleen_seg paths.input_image=./data/msd/Task09_Spleen/imagesTr/spleen_2.nii.gz
```

## 4. 출력

결과는 `results/spleen_seg/{timestamp}/`에 저장됩니다:

| 출력 파일 | 설명 |
|----------|------|
| `*_spleen_seg.nii.gz` | 세그멘테이션 마스크 (0=배경, 1=비장) |
| `visualization.png` | 시각화 결과 |

## 프로젝트 구조

```
spleen_segmentation/
├── configs/
│   ├── config.yaml
│   ├── tool/
│   │   └── spleen_seg.yaml
│   ├── device/
│   │   ├── cpu.yaml
│   │   └── gpu.yaml
│   └── paths/
│       └── default.yaml
├── tools/
│   └── spleen_seg/
│       └── infer.py
├── run.py
├── setup_bundles.py
├── visualize.py
└── requirements.txt
```
