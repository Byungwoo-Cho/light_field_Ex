"""
Light Field System Validation Script
모든 모듈의 기능성, 데이터 무결성, 파이프라인 통합을 검증

검증 항목:
1. 모듈 임포트 검증
2. 입력 파일 존재 여부
3. 각 모듈의 기본 기능 테스트
4. 데이터 타입 및 shape 검증
5. 수치 안정성 (NaN, Inf 체크)
6. 파이프라인 통합 테스트
"""

import sys
import os
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple
import traceback

# 프로젝트 경로 추가
sys.path.append('/home/claude')
sys.path.append('/mnt/project')


class LightFieldSystemValidator:
    """Light Field 시스템 검증기"""

    def __init__(self):
        self.results = {
            'passed': [],
            'failed': [],
            'warnings': []
        }
        self.test_count = 0
        self.pass_count = 0

    def log_pass(self, test_name: str, message: str = ""):
        """통과한 테스트 기록"""
        self.test_count += 1
        self.pass_count += 1
        self.results['passed'].append(test_name)
        status = f"✓ PASS: {test_name}"
        if message:
            status += f" - {message}"
        print(status)

    def log_fail(self, test_name: str, error: str):
        """실패한 테스트 기록"""
        self.test_count += 1
        self.results['failed'].append((test_name, error))
        print(f"✗ FAIL: {test_name}")
        print(f"  에러: {error}")

    def log_warning(self, test_name: str, message: str):
        """경고 기록"""
        self.results['warnings'].append((test_name, message))
        print(f"⚠ WARNING: {test_name}")
        print(f"  {message}")

    def print_header(self, title: str):
        """섹션 헤더 출력"""
        print("\n" + "="*70)
        print(f" {title}")
        print("="*70)

    def validate_module_imports(self) -> bool:
        """모듈 임포트 검증"""
        self.print_header("1. 모듈 임포트 검증")

        modules_to_test = [
            ('Figure_2', 'FigureComponentSaver'),
            ('subaperture_extractor', 'SubApertureExtractor'),
            ('epi_generator', 'EPIGenerator'),
            ('disparity_estimator', 'EPIDisparityEstimator'),
            ('depth_reconstructor', 'DepthReconstructor'),
            ('multiview_depth_refiner', 'MultiViewDepthRefiner'),
            ('refocus_engine', 'RefocusEngine'),
            ('view_synthesizer', 'ViewSynthesizer'),
            ('color_mapper', 'ColorMapper'),
            ('master_pipeline', 'LightFieldMasterPipeline'),
        ]

        all_passed = True

        for module_name, class_name in modules_to_test:
            try:
                module = __import__(module_name)
                cls = getattr(module, class_name)
                self.log_pass(f"Import {module_name}.{class_name}")
            except Exception as e:
                self.log_fail(f"Import {module_name}.{class_name}", str(e))
                all_passed = False

        return all_passed

    def validate_input_files(self) -> Dict[str, bool]:
        """입력 파일 검증"""
        self.print_header("2. 입력 파일 검증")

        files_to_check = {
            'EIA.bmp': './EIA.bmp',
            'white.bmp': './white.bmp'
        }

        file_status = {}

        for name, path in files_to_check.items():
            if os.path.exists(path):
                # 파일 크기 확인
                size_mb = os.path.getsize(path) / (1024 * 1024)

                # 이미지 읽기 시도
                try:
                    img = cv2.imread(path)
                    if img is not None:
                        h, w, c = img.shape
                        self.log_pass(f"File {name}",
                                    f"크기: {size_mb:.2f}MB, 해상도: {w}×{h}×{c}")
                        file_status[name] = True
                    else:
                        self.log_fail(f"File {name}", "이미지를 읽을 수 없습니다")
                        file_status[name] = False
                except Exception as e:
                    self.log_fail(f"File {name}", str(e))
                    file_status[name] = False
            else:
                self.log_fail(f"File {name}", "파일이 존재하지 않습니다")
                file_status[name] = False

        return file_status

    def validate_data_integrity(self, data: np.ndarray, name: str,
                               expected_shape: Tuple = None,
                               expected_dtype: np.dtype = None,
                               check_nan: bool = True,
                               check_range: Tuple = None) -> bool:
        """데이터 무결성 검증"""

        try:
            # Shape 검증
            if expected_shape is not None:
                if data.shape != expected_shape:
                    # 일부 차원만 검증하는 경우
                    shape_match = True
                    for i, dim in enumerate(expected_shape):
                        if dim is not None and i < len(data.shape):
                            if data.shape[i] != dim:
                                shape_match = False
                                break

                    if not shape_match:
                        self.log_fail(f"{name} shape",
                                    f"예상: {expected_shape}, 실제: {data.shape}")
                        return False

            # Dtype 검증
            if expected_dtype is not None and data.dtype != expected_dtype:
                self.log_warning(f"{name} dtype",
                               f"예상: {expected_dtype}, 실제: {data.dtype}")

            # NaN/Inf 검증
            if check_nan and np.issubdtype(data.dtype, np.floating):
                nan_count = np.isnan(data).sum()
                inf_count = np.isinf(data).sum()

                if nan_count > 0:
                    self.log_warning(f"{name} NaN", f"NaN 값 {nan_count}개 발견")

                if inf_count > 0:
                    self.log_warning(f"{name} Inf", f"Inf 값 {inf_count}개 발견")

            # 범위 검증
            if check_range is not None:
                min_val, max_val = check_range
                if data.min() < min_val or data.max() > max_val:
                    self.log_warning(f"{name} range",
                                   f"범위 [{data.min():.2f}, {data.max():.2f}]가 "
                                   f"예상 범위 [{min_val}, {max_val}]를 벗어남")

            self.log_pass(f"{name} integrity",
                         f"shape={data.shape}, dtype={data.dtype}, "
                         f"range=[{data.min():.2f}, {data.max():.2f}]")
            return True

        except Exception as e:
            self.log_fail(f"{name} integrity", str(e))
            return False

    def validate_figure2_module(self) -> bool:
        """Figure_2 모듈 검증 (MLA 분할)"""
        self.print_header("3. Figure_2 모듈 검증 (MLA 분할)")

        try:
            from Figure_2 import FigureComponentSaver

            # 초기화
            saver = FigureComponentSaver(
                light_field_path='./EIA.bmp',
                white_path='./white.bmp'
            )

            self.log_pass("FigureComponentSaver 초기화")

            # 이미지 처리
            saver.process_images()
            self.log_pass("process_images 실행")

            # 결과 검증
            if hasattr(saver, 'crop_img') and saver.crop_img is not None:
                self.validate_data_integrity(
                    saver.crop_img,
                    "crop_img",
                    check_range=(0, 255)
                )
            else:
                self.log_fail("crop_img", "crop_img가 생성되지 않았습니다")
                return False

            if hasattr(saver, 'centers') and len(saver.centers) > 0:
                self.log_pass("centers 추출", f"{len(saver.centers)}개 마이크로렌즈 발견")

                # 중심점이 예상 범위 내에 있는지 확인
                centers_array = np.array(saver.centers)
                if centers_array.shape[1] == 2:
                    self.log_pass("centers 구조", "올바른 (x, y) 형식")
                else:
                    self.log_fail("centers 구조", f"잘못된 형식: {centers_array.shape}")
                    return False
            else:
                self.log_fail("centers", "중심점이 추출되지 않았습니다")
                return False

            return True

        except Exception as e:
            self.log_fail("Figure_2 모듈", str(e))
            traceback.print_exc()
            return False

    def validate_subaperture_module(self, crop_img: np.ndarray,
                                   centers: List) -> Tuple[bool, np.ndarray]:
        """서브애퍼처 추출 모듈 검증"""
        self.print_header("4. 서브애퍼처 추출 모듈 검증")

        try:
            from subaperture_extractor import SubApertureExtractor

            # dtype 확인 및 변환
            if crop_img.dtype != np.uint8:
                crop_img = (crop_img * 255).astype(np.uint8)

            extractor = SubApertureExtractor(crop_img, centers)
            self.log_pass("SubApertureExtractor 초기화")

            # 서브애퍼처 추출 (작은 해상도로 테스트)
            sub_apertures = extractor.extract_subaperture_images(
                subaperture_resolution=(40, 40),  # 빠른 테스트를 위해 작은 크기
                enable_upsampling=False  # 업샘플링 비활성화
            )

            self.log_pass("extract_subaperture_images 실행")

            # 서브애퍼처 검증
            if sub_apertures is not None and len(sub_apertures.shape) == 5:
                u, v, h, w, c = sub_apertures.shape
                self.validate_data_integrity(
                    sub_apertures,
                    "sub_apertures",
                    check_range=(0, 255)
                )

                # 비어있지 않은지 확인
                non_zero = np.count_nonzero(sub_apertures)
                if non_zero > 0:
                    self.log_pass("sub_apertures 데이터",
                                f"{non_zero:,}개 비제로 픽셀")
                else:
                    self.log_fail("sub_apertures 데이터", "모든 픽셀이 0입니다")
                    return False, None

                return True, sub_apertures
            else:
                self.log_fail("sub_apertures shape",
                            f"예상 5D 배열, 실제: {sub_apertures.shape if sub_apertures is not None else 'None'}")
                return False, None

        except Exception as e:
            self.log_fail("서브애퍼처 모듈", str(e))
            traceback.print_exc()
            return False, None

    def validate_epi_module(self, sub_apertures: np.ndarray) -> Tuple[bool, Dict]:
        """EPI 생성 모듈 검증"""
        self.print_header("5. EPI 생성 모듈 검증")

        try:
            from epi_generator import EPIGenerator

            generator = EPIGenerator(sub_apertures)
            self.log_pass("EPIGenerator 초기화")

            epis = generator.generate_all_epis()
            self.log_pass("generate_all_epis 실행")

            # EPI 검증
            if isinstance(epis, dict):
                for direction in ['horizontal', 'vertical']:
                    if direction in epis:
                        epi_data = epis[direction]
                        self.validate_data_integrity(
                            epi_data,
                            f"EPI {direction}"
                        )
                    else:
                        self.log_warning(f"EPI {direction}", "생성되지 않았습니다")

                return True, epis
            else:
                self.log_fail("EPI 구조", "Dict 형식이 아닙니다")
                return False, None

        except Exception as e:
            self.log_fail("EPI 모듈", str(e))
            traceback.print_exc()
            return False, None

    def validate_disparity_module(self, epis: Dict) -> Tuple[bool, np.ndarray, np.ndarray]:
        """Disparity 추정 모듈 검증"""
        self.print_header("6. Disparity 추정 모듈 검증")

        try:
            from disparity_estimator import EPIDisparityEstimator

            estimator = EPIDisparityEstimator(epis)
            self.log_pass("EPIDisparityEstimator 초기화")

            result = estimator.estimate_disparity_map(
                method='both',
                sigma=1.5,
                confidence_threshold=0.3
            )
            self.log_pass("estimate_disparity_map 실행")

            # 결과 검증
            if isinstance(result, dict):
                if 'disparity' in result and 'confidence' in result:
                    disparity = result['disparity']
                    confidence = result['confidence']

                    self.validate_data_integrity(disparity, "disparity")
                    self.validate_data_integrity(confidence, "confidence",
                                                check_range=(0, 1))

                    return True, disparity, confidence
                else:
                    self.log_fail("Disparity 결과", "필요한 키가 없습니다")
                    return False, None, None
            else:
                self.log_fail("Disparity 구조", "Dict 형식이 아닙니다")
                return False, None, None

        except Exception as e:
            self.log_fail("Disparity 모듈", str(e))
            traceback.print_exc()
            return False, None, None

    def validate_depth_module(self, disparity: np.ndarray,
                             confidence: np.ndarray) -> Tuple[bool, np.ndarray]:
        """Depth 재구성 모듈 검증"""
        self.print_header("7. Depth 재구성 모듈 검증")

        try:
            from depth_reconstructor import DepthReconstructor

            camera_params = {
                'focal_length': 50.0,
                'mla_pitch': 0.45,
                'magnification': 3.323,
                'baseline': 0.45,
                'min_depth': 500.0,
                'max_depth': 20000.0,
            }

            reconstructor = DepthReconstructor(camera_params=camera_params)
            self.log_pass("DepthReconstructor 초기화")

            disparity_result = {
                'disparity': disparity,
                'confidence': confidence
            }

            depth_result = reconstructor.reconstruct_depth_map(
                disparity_result,
                refine=True
            )
            self.log_pass("reconstruct_depth_map 실행")

            # 결과 검증
            if isinstance(depth_result, dict):
                depth = None
                if 'depth_refined' in depth_result:
                    depth = depth_result['depth_refined']
                elif 'depth_raw' in depth_result:
                    depth = depth_result['depth_raw']

                if depth is not None:
                    self.validate_data_integrity(
                        depth,
                        "depth_map",
                        check_range=(camera_params['min_depth'],
                                   camera_params['max_depth'])
                    )
                    return True, depth
                else:
                    self.log_fail("Depth 결과", "depth 데이터가 없습니다")
                    return False, None
            else:
                self.log_fail("Depth 구조", "Dict 형식이 아닙니다")
                return False, None

        except Exception as e:
            self.log_fail("Depth 모듈", str(e))
            traceback.print_exc()
            return False, None

    def validate_pipeline_integration(self) -> bool:
        """전체 파이프라인 통합 테스트"""
        self.print_header("8. 파이프라인 통합 테스트")

        try:
            from master_pipeline import LightFieldMasterPipeline

            # 빠른 테스트를 위한 최소 설정
            config = {
                'light_field_path': './EIA.bmp',
                'white_path': './white.bmp',
                'output_dir': 'validation_output',

                # 빠른 실행을 위한 최소 설정
                'subaperture_resolution': (40, 40),
                'enable_upsampling': False,
                'target_size': (18, 24),
                'num_refocus_depths': 3,
                'novel_view_resolution': (11, 11),

                # 애니메이션 비활성화 (빠른 테스트)
                'create_all_in_focus': False,
                'create_refocus_animation': False,
                'create_view_animation': False,
                'create_point_cloud': False,

                'save_intermediate': False,
                'verbose': False,
            }

            pipeline = LightFieldMasterPipeline(config)
            self.log_pass("LightFieldMasterPipeline 초기화")

            # 실행 (오류 발생 시에도 계속)
            try:
                results = pipeline.run()
                self.log_pass("파이프라인 실행 완료")

                # 결과 검증
                expected_keys = ['mla_crop', 'mla_centers', 'sub_apertures',
                               'epis', 'disparity', 'confidence', 'depth_basic']

                for key in expected_keys:
                    if key in results:
                        self.log_pass(f"결과 생성: {key}")
                    else:
                        self.log_warning(f"결과 누락: {key}",
                                       f"{key}가 결과에 포함되지 않았습니다")

                return True

            except Exception as e:
                self.log_fail("파이프라인 실행", str(e))
                traceback.print_exc()
                return False

        except Exception as e:
            self.log_fail("파이프라인 통합", str(e))
            traceback.print_exc()
            return False

    def print_summary(self):
        """검증 결과 요약 출력"""
        self.print_header("검증 결과 요약")

        print(f"\n총 테스트 수: {self.test_count}")
        print(f"통과: {self.pass_count} ({self.pass_count/max(self.test_count,1)*100:.1f}%)")
        print(f"실패: {len(self.results['failed'])}")
        print(f"경고: {len(self.results['warnings'])}")

        if len(self.results['failed']) > 0:
            print("\n❌ 실패한 테스트:")
            for name, error in self.results['failed']:
                print(f"  - {name}: {error}")

        if len(self.results['warnings']) > 0:
            print("\n⚠ 경고:")
            for name, message in self.results['warnings']:
                print(f"  - {name}: {message}")

        print("\n" + "="*70)
        if len(self.results['failed']) == 0:
            print("✓ 모든 검증 통과!")
            print("="*70)
            return True
        else:
            print("✗ 일부 검증 실패")
            print("="*70)
            return False

    def run_all_validations(self):
        """모든 검증 실행"""
        print("\n" + "="*70)
        print(" Light Field System Validation")
        print("="*70)

        # 1. 모듈 임포트 검증
        if not self.validate_module_imports():
            print("\n⚠ 모듈 임포트에 실패했습니다. 계속 진행합니다...")

        # 2. 입력 파일 검증
        file_status = self.validate_input_files()
        if not all(file_status.values()):
            print("\n❌ 입력 파일이 없어 테스트를 중단합니다.")
            self.print_summary()
            return False

        # 3-7. 개별 모듈 검증
        # Figure_2
        if not self.validate_figure2_module():
            print("\n❌ Figure_2 모듈 검증 실패")
            self.print_summary()
            return False

        # 데이터 가져오기 (다음 테스트용)
        try:
            from Figure_2 import FigureComponentSaver
            saver = FigureComponentSaver('./EIA.bmp', './white.bmp')
            saver.process_images()
            crop_img = saver.crop_img
            centers = saver.centers
        except Exception as e:
            print(f"\n❌ 데이터 준비 실패: {e}")
            self.print_summary()
            return False

        # 서브애퍼처
        success, sub_apertures = self.validate_subaperture_module(crop_img, centers)
        if not success:
            print("\n❌ 서브애퍼처 모듈 검증 실패")
            self.print_summary()
            return False

        # EPI
        success, epis = self.validate_epi_module(sub_apertures)
        if not success:
            print("\n❌ EPI 모듈 검증 실패")
            self.print_summary()
            return False

        # Disparity
        success, disparity, confidence = self.validate_disparity_module(epis)
        if not success:
            print("\n❌ Disparity 모듈 검증 실패")
            self.print_summary()
            return False

        # Depth
        success, depth = self.validate_depth_module(disparity, confidence)
        if not success:
            print("\n❌ Depth 모듈 검증 실패")
            self.print_summary()
            return False

        # 8. 파이프라인 통합 테스트
        print("\n⚠ 파이프라인 통합 테스트는 시간이 오래 걸릴 수 있습니다...")
        print("건너뛰려면 Ctrl+C를 누르세요...\n")

        try:
            self.validate_pipeline_integration()
        except KeyboardInterrupt:
            print("\n⚠ 파이프라인 통합 테스트를 건너뛰었습니다.")

        # 최종 요약
        return self.print_summary()


def main():
    """메인 실행 함수"""
    validator = LightFieldSystemValidator()
    success = validator.run_all_validations()

    # 종료 코드 반환
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
