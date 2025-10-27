# High-Resolution Light Field Processing System

MLA(Micro Lens Array) 기반 Light Field 카메라를 위한 고해상도 이미지 처리 시스템입니다.

## 주요 기능

이 시스템은 MLA 원본 영상으로부터 다음을 생성합니다:

1. **고해상도 재초점 영상** - 다양한 깊이에서 초점이 맞춰진 영상 스택
2. **다시점 영상** - 최대 21×21 시점의 영상 생성
3. **고해상도 Depth Map** - Multi-view fusion 기반 고품질 깊이 맵
4. **Color Map & 3D Point Cloud** - PLY 형식의 3D 포인트 클라우드

## 시스템 구조

```
Light Field System
├── Figure_2.py                  # MLA 분할 및 캘리브레이션
├── subaperture_extractor.py    # 서브애퍼처 영상 추출
├── epi_generator.py            # EPI(Epipolar Plane Image) 생성
├── disparity_estimator.py      # Disparity 추정
├── depth_reconstructor.py      # Depth 재구성
├── multiview_depth_refiner.py  # 고해상도 Depth 정제
├── refocus_engine.py           # 재초점 엔진
├── view_synthesizer.py         # Novel View 합성
├── color_mapper.py             # 컬러 매핑 & Point Cloud 생성
├── utils_image_processing.py   # 이미지 처리 유틸리티
└── master_pipeline.py          # 통합 파이프라인
```

## 설치

### 요구사항
- Python 3.8 이상
- 약 100 MB 디스크 공간
- 2 GB 메모리

### 의존성 설치
```bash
pip install -r requirements.txt
```

필요한 패키지:
- numpy >= 1.19.0
- opencv-python >= 4.5.0
- matplotlib >= 3.3.0
- scipy >= 1.5.0
- pillow >= 8.0.0
- pyyaml >= 5.3.0
- scikit-image >= 0.18.0
- tqdm >= 4.50.0

## 사용법

### 빠른 시작

```bash
python run_pipeline_simple.py
```

가장 간단하게 전체 파이프라인을 실행합니다. 설정은 `run_pipeline_simple.py` 파일에서 수정할 수 있습니다.

### 고급 사용법

```python
from master_pipeline import LightFieldMasterPipeline

# 설정
config = {
    'light_field_path': './EIA.bmp',
    'white_path': './white.bmp',
    'output_dir': 'output',

    # 고품질 설정
    'num_refocus_depths': 15,
    'novel_view_resolution': (21, 21),
    'target_size': (280, 352),

    # 고급 Depth 정제
    'depth_refine_method': 'multiview_fusion',
    'depth_post_process': True,

    # 출력 옵션
    'create_all_in_focus': True,
    'create_refocus_animation': True,
    'create_view_animation': True,
    'create_point_cloud': True,
}

# 파이프라인 실행
pipeline = LightFieldMasterPipeline(config)
results = pipeline.run()
```

### 처리 단계

파이프라인은 다음 9단계로 구성됩니다:

1. **MLA 분할** - 마이크로렌즈 감지 및 요소영상 추출
2. **서브애퍼처 추출** - 다시점 영상 생성 (최대 80×80)
3. **EPI 생성** - 수평/수직 Epipolar Plane Images
4. **Disparity 추정** - EPI 기반 disparity 및 신뢰도 계산
5. **기본 Depth 재구성** - Disparity를 깊이로 변환
6. **고해상도 Depth 정제** - Multi-view fusion 기반 고품질화
7. **재초점** - All-in-focus 및 재초점 애니메이션
8. **Novel View 합성** - 21×21 고밀도 시점 영상
9. **Color Mapping** - 3D Point Cloud (PLY) 생성

## 출력 결과

모든 결과는 `output_dir`에 저장됩니다:

```
output/
├── step1_mla/                      # MLA 분할 결과
├── step2_subapertures/             # 서브애퍼처 그리드
├── step3_epis/                     # EPI 샘플
├── step4_disparity/                # Disparity 맵
├── step5_depth_basic/              # 기본 Depth 맵
├── step6_depth_hires/              # 고해상도 Depth 맵 ⭐
├── step7_refocusing/               # 재초점 영상
│   ├── all_in_focus.png           # All-in-focus 영상
│   ├── refocus_animation.gif      # 재초점 애니메이션
│   └── stack/                     # 개별 재초점 영상
├── step8_novel_views/              # Novel view 합성
│   ├── view_grid.png              # 시점 그리드
│   └── view_animation_*.gif       # 시점 애니메이션
├── step9_color_mapping/            # 컬러 & 3D
│   ├── color_map.png              # 컬러 맵
│   └── point_cloud.ply            # 3D Point Cloud ⭐
└── SUMMARY.txt                     # 처리 요약
```

### PLY 파일 보기

3D Point Cloud는 다음 프로그램으로 볼 수 있습니다:
- [MeshLab](https://www.meshlab.net/)
- [CloudCompare](https://www.cloudcompare.org/)
- [Blender](https://www.blender.org/)

## 시스템 검증

시스템의 모든 모듈을 검증하려면:

```bash
python validate_system.py
```

이 스크립트는 다음을 검증합니다:
- ✅ 모듈 임포트 및 초기화
- ✅ 입력 파일 존재 및 형식
- ✅ 데이터 무결성 (shape, dtype, 범위)
- ✅ 수치 안정성 (NaN/Inf 체크)
- ✅ 전체 파이프라인 통합

검증 결과는 [VALIDATION_REPORT.md](VALIDATION_REPORT.md)를 참조하세요.

**최근 검증 결과**:
- ✅ 41/41 테스트 통과 (100%)
- ⏱️ 파이프라인 실행 시간: 2.4초
- 📊 Disparity 신뢰도: 87.6%

## 성능

### 처리 시간 (테스트 설정)
- MLA 분할: < 0.5초
- 서브애퍼처 추출: < 1.0초
- EPI 생성: < 0.2초
- Disparity 추정: < 0.5초
- Depth 재구성: < 0.2초
- **전체**: 약 2.4초

*고품질 설정 (21×21 시점, 280×352 해상도)에서는 처리 시간이 증가할 수 있습니다.

### 메모리 사용
- 서브애퍼처 (40×40): 약 3 MB
- 서브애퍼처 (80×80, 고해상도): 약 50 MB
- 전체 중간 결과: < 200 MB

## 카메라 파라미터

기본 파라미터는 `master_pipeline.py`의 `_get_default_config()`에 정의되어 있습니다:

```python
'camera_params': {
    'focal_length': 50.0,        # mm - 메인 렌즈 초점거리
    'mla_pitch': 0.45,           # mm - MLA 피치
    'magnification': 3.323,      # M = a/b - 배율
    'baseline': 0.45,            # mm - 기준선
    'min_depth': 500.0,          # mm - 최소 측정 깊이 (0.5m)
    'max_depth': 20000.0,        # mm - 최대 측정 깊이 (20m)
    'f_number': 5.1,             # F-number
}
```

카메라 사양에 맞게 수정하세요.

## 설정 옵션

### 서브애퍼처 설정
```python
'subaperture_resolution': (80, 80),      # 서브애퍼처 그리드 크기
'enable_upsampling': True,               # 고해상도 업샘플링
'subaperture_target_size': (280, 352),   # 업샘플링 목표 크기
```

### Depth 설정
```python
'depth_refine_method': 'multiview_fusion',  # bilateral, guided, multiview_fusion
'depth_post_process': True,                  # 후처리 활성화
'disparity_sigma': 1.5,                      # Disparity 추정 sigma
'disparity_confidence_threshold': 0.3,       # 신뢰도 임계값
```

### 출력 설정
```python
'num_refocus_depths': 15,                    # 재초점 깊이 레벨
'novel_view_resolution': (21, 21),           # Novel view 해상도
'create_all_in_focus': True,                 # All-in-focus 생성
'create_refocus_animation': True,            # 재초점 GIF
'create_view_animation': True,               # 시점 GIF
'create_point_cloud': True,                  # PLY 파일 생성
```

## 문제 해결

### 임포트 에러
```bash
ModuleNotFoundError: No module named 'xxx'
```
→ `pip install -r requirements.txt` 실행

### 메모리 부족
→ 설정에서 해상도 낮추기:
```python
'subaperture_resolution': (40, 40),
'enable_upsampling': False,
```

### 처리 시간이 너무 오래 걸림
→ 빠른 테스트 설정 사용:
```python
'num_refocus_depths': 5,
'novel_view_resolution': (11, 11),
'create_all_in_focus': False,
'create_refocus_animation': False,
'create_view_animation': False,
```

## 개발 팀

- **Dr. Angle**: SW 개발
- **Dr. Jason**: 연구 방법론
- **Dr. Praha**: 학술 논문 (필요시)

## 라이선스

이 프로젝트는 연구 및 개발 목적으로 제공됩니다.

## 참고자료

Light Field 기술에 대한 자세한 내용:
- Plenoptic Camera 개론
- Multi-view Geometry
- Depth from Defocus

---

**버전**: 1.0
**최종 업데이트**: 2025-10-27
**상태**: ✅ 검증 완료 (41/41 테스트 통과)
