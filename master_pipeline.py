"""
Master Pipeline for High-Resolution Light Field System
전체 시스템 통합 파이프라인

입력: MLA 원본 영상 + White 캘리브레이션
출력:
  1. 고해상도 재초점 영상 스택
  2. 다시점 영상 (21×21)
  3. 고해상도 Depth Map
  4. Color Map + 3D Point Cloud

개발 팀:
- Dr. Angle: SW 개발
- Dr. Jason: 연구 방법론
- Dr. Praha: 학술 논문 (필요시)
"""

import sys
import os
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Optional, Tuple
import time
import yaml

# 프로젝트 모듈 임포트
sys.path.append('/mnt/project')
sys.path.append('/home/claude')

from Figure_2 import FigureComponentSaver
from subaperture_extractor import SubApertureExtractor
from epi_generator import EPIGenerator
from disparity_estimator import EPIDisparityEstimator
from depth_reconstructor import DepthReconstructor

# 신규 모듈
from multiview_depth_refiner import MultiViewDepthRefiner, visualize_depth
from refocus_engine import RefocusEngine, create_refocus_animation
from view_synthesizer import ViewSynthesizer
from color_mapper import ColorMapper, export_all_outputs


class LightFieldMasterPipeline:
    """
    통합 Light Field 처리 파이프라인
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Parameters:
        -----------
        config : Optional[Dict]
            설정 딕셔너리
        """
        # 기본 설정
        self.config = self._get_default_config()
        
        if config is not None:
            self._update_config(config)
        
        self.output_dir = Path(self.config['output_dir'])
        self.output_dir.mkdir(exist_ok=True)
        
        # 결과 저장용
        self.results = {}
        
        print("="*70)
        print(" " * 15 + "Light Field Master Pipeline")
        print("="*70)
        print(f"출력 디렉토리: {self.output_dir}")
        print("="*70)
    
    def _get_default_config(self) -> Dict:
        """기본 설정"""
        return {
            # 입력
            'light_field_path': './20mm_3D.bmp',
            'white_path': './white2.bmp',
            
            # 출력
            'output_dir': 'light_field_output',
            
            # 서브애퍼처
            'subaperture_resolution': (80, 80),  # 서브어퍼처 그리드 크기 (u, v)
            'enable_upsampling': True,  # ⭐ 고해상도 서브어퍼처 (280배 증가!)
            'subaperture_target_size': (280, 352),  # 업샘플링 목표 크기 (H, W)
            
            # 목표 해상도
            'target_size': (280, 352),  # (H, W)
            
            # 재초점
            'num_refocus_depths': 10,
            'create_all_in_focus': True,
            'create_refocus_animation': True,
            
            # 시점 합성
            'novel_view_resolution': (21, 21),
            'create_view_animation': True,
            
            # 깊이 정제
            'depth_refine_method': 'multiview_fusion',  # bilateral, guided, multiview_fusion
            'depth_post_process': True,
            
            # 컬러 매핑
            'color_method': 'center_view',  # center_view, multiview_fusion
            'create_point_cloud': True,
            
            # 카메라 파라미터
            'camera_params': {
                'focal_length': 50.0,        # mm
                'mla_pitch': 0.45,           # mm
                'magnification': 3.323,      # M = a/b
                'baseline': 0.45,            # mm
                'min_depth': 500.0,          # mm (0.5m)
                'max_depth': 20000.0,        # mm (20m)
                'f_number': 5.1,
                'baseline_pixels': 5.0,
            },
            
            # EPI & Disparity
            'disparity_sigma': 1.5,
            'disparity_confidence_threshold': 0.3,
            
            # 기타
            'save_intermediate': True,
            'verbose': True,
        }
    
    def _update_config(self, new_config: Dict):
        """설정 업데이트"""
        def update_recursive(base, new):
            for key, value in new.items():
                if isinstance(value, dict) and key in base:
                    update_recursive(base[key], value)
                else:
                    base[key] = value
        
        update_recursive(self.config, new_config)
    
    def run(self) -> Dict:
        """
        전체 파이프라인 실행
        
        Returns:
        --------
        results : Dict
            모든 결과물
        """
        start_time = time.time()
        
        print("\n" + "="*70)
        print("STEP 1: MLA 분할 및 캘리브레이션")
        print("="*70)
        
        # Step 1: MLA 분할
        crop_img, centers = self._step1_mla_segmentation()
        self.results['mla_crop'] = crop_img
        self.results['mla_centers'] = centers
        
        print("\n" + "="*70)
        print("STEP 2: 서브애퍼처 추출")
        print("="*70)
        
        # Step 2: 서브애퍼처 추출
        sub_apertures = self._step2_subaperture_extraction(crop_img, centers)
        self.results['sub_apertures'] = sub_apertures
        
        print("\n" + "="*70)
        print("STEP 3: EPI 생성")
        print("="*70)
        
        # Step 3: EPI 생성
        epis = self._step3_epi_generation(sub_apertures)
        self.results['epis'] = epis
        
        print("\n" + "="*70)
        print("STEP 4: Disparity 추정")
        print("="*70)
        
        # Step 4: Disparity 추정
        disparity, confidence = self._step4_disparity_estimation(epis)
        self.results['disparity'] = disparity
        self.results['confidence'] = confidence
        
        print("\n" + "="*70)
        print("STEP 5: 기본 Depth 재구성")
        print("="*70)
        
        # Step 5: 기본 Depth
        depth_basic = self._step5_basic_depth(disparity, confidence)
        self.results['depth_basic'] = depth_basic
        
        print("\n" + "="*70)
        print("STEP 6: 고해상도 Depth 정제 ★ (NEW!)")
        print("="*70)
        
        # Step 6: 고해상도 Depth
        depth_hires, conf_hires = self._step6_high_res_depth(
            depth_basic, confidence, sub_apertures
        )
        self.results['depth_hires'] = depth_hires
        self.results['confidence_hires'] = conf_hires
        
        print("\n" + "="*70)
        print("STEP 7: 고해상도 재초점 ★ (NEW!)")
        print("="*70)
        
        # Step 7: 재초점
        refocus_stack, all_in_focus = self._step7_refocusing(
            sub_apertures, depth_hires
        )
        self.results['refocus_stack'] = refocus_stack
        self.results['all_in_focus'] = all_in_focus
        
        print("\n" + "="*70)
        print("STEP 8: Novel View Synthesis ★ (NEW!)")
        print("="*70)
        
        # Step 8: 시점 합성
        dense_views = self._step8_view_synthesis(sub_apertures, depth_basic)
        self.results['dense_views'] = dense_views
        
        print("\n" + "="*70)
        print("STEP 9: Color Mapping & 3D Point Cloud ★ (NEW!)")
        print("="*70)
        
        # Step 9: 컬러 매핑
        color_map = self._step9_color_mapping(
            sub_apertures, depth_hires
        )
        self.results['color_map'] = color_map
        
        # 실행 시간
        elapsed = time.time() - start_time
        
        print("\n" + "="*70)
        print("파이프라인 완료!")
        print("="*70)
        print(f"총 실행 시간: {elapsed:.1f}초 ({elapsed/60:.1f}분)")
        print(f"출력 디렉토리: {self.output_dir}")
        print("="*70)
        
        # 최종 요약 저장
        self._save_summary()
        
        return self.results
    
    def _step1_mla_segmentation(self) -> Tuple[np.ndarray, np.ndarray]:
        """MLA 분할"""
        # output_dir 설정
        if self.config['save_intermediate']:
            output_path = self.output_dir / 'step1_mla'
            output_path.mkdir(exist_ok=True)
            saver = FigureComponentSaver(
                light_field_path=self.config['light_field_path'],
                white_path=self.config['white_path'],
                output_dir=str(output_path)
            )
        else:
            saver = FigureComponentSaver(
                light_field_path=self.config['light_field_path'],
                white_path=self.config['white_path']
            )
        
        saver.process_images()
        
        if self.config['save_intermediate']:
            saver.save_all()
        
        print(f"✓ MLA 분할 완료: {len(saver.centers)}개 마이크로렌즈")
        
        return saver.crop_img, saver.centers
    
    def _step2_subaperture_extraction(self,
                                     crop_img: np.ndarray,
                                     centers: np.ndarray) -> np.ndarray:
        """서브애퍼처 추출"""
        if crop_img.dtype != np.uint8:
            crop_img = (crop_img * 255).astype(np.uint8)
        
        extractor = SubApertureExtractor(crop_img, centers)
        
        sub_apertures = extractor.extract_subaperture_images(
            subaperture_resolution=self.config['subaperture_resolution'],
            enable_upsampling=self.config.get('enable_upsampling', True),
            target_spatial_res=self.config.get('subaperture_target_size', (280, 352))
        )
        
        if self.config['save_intermediate']:
            output_path = self.output_dir / 'step2_subapertures'
            output_path.mkdir(exist_ok=True)
            
            vis_path = output_path / 'subapertures_grid.png'
            extractor.visualize_subapertures(sub_apertures, str(vis_path))
        
        print(f"✓ 서브애퍼처 추출 완료: {sub_apertures.shape}")
        
        return sub_apertures
    
    def _step3_epi_generation(self, sub_apertures: np.ndarray) -> Dict:
        """EPI 생성"""
        generator = EPIGenerator(sub_apertures)
        epis = generator.generate_all_epis()
        
        if self.config['save_intermediate']:
            output_path = self.output_dir / 'step3_epis'
            output_path.mkdir(exist_ok=True)
            
            # 샘플 EPI 시각화
            if 'horizontal' in epis:
                sample_idx = epis['horizontal'].shape[0] // 2
                generator.visualize_epi(
                    epis['horizontal'][sample_idx],
                    str(output_path / 'horizontal_sample.png')
                )
        
        print(f"✓ EPI 생성 완료")
        
        return epis
    
    def _step4_disparity_estimation(self, epis: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """Disparity 추정"""
        estimator = EPIDisparityEstimator(epis)  # ✅ epis 전달
        
        # sigma와 confidence_threshold를 estimate_disparity_map에 전달
        result = estimator.estimate_disparity_map(
            method='both',  # 'horizontal', 'vertical', 'both' 중 선택
            sigma=self.config['disparity_sigma'],
            confidence_threshold=self.config['disparity_confidence_threshold']
        )
        
        # Dict에서 값 추출
        disparity = result['disparity']
        confidence = result['confidence']
        
        if self.config['save_intermediate']:
            output_path = self.output_dir / 'step4_disparity'
            output_path.mkdir(exist_ok=True)
            
            # visualize_disparity는 result Dict를 받음
            estimator.visualize_disparity(
                result,
                str(output_path / 'disparity.png')
            )
        
        print(f"✓ Disparity 추정 완료: {disparity.shape}")
        
        return disparity, confidence
    
    def _step5_basic_depth(self,
                        disparity: np.ndarray,
                        confidence: np.ndarray) -> np.ndarray:
        """기본 Depth 재구성"""
        reconstructor = DepthReconstructor(
            camera_params=self.config['camera_params']
        )
        
        # ✅ disparity와 confidence를 Dict로 묶어서 전달
        disparity_result = {
            'disparity': disparity,
            'confidence': confidence
        }
        
        # ✅ reconstruct_depth_map 호출 - Dict 반환
        depth_result = reconstructor.reconstruct_depth_map(
            disparity_result,
            refine=self.config['depth_post_process']
        )
        
        # ✅ Dict에서 적절한 깊이 맵 추출
        if self.config['depth_post_process'] and 'depth_refined' in depth_result:
            depth = depth_result['depth_refined']
        else:
            depth = depth_result['depth_raw']
        
        if self.config['save_intermediate']:
            output_path = self.output_dir / 'step5_depth_basic'
            output_path.mkdir(exist_ok=True)
            
            # ✅ visualize_depth는 depth_result Dict를 받음
            reconstructor.visualize_depth(
                depth_result,
                str(output_path / 'depth_basic.png')
            )
        
        print(f"✓ 기본 Depth 생성 완료: {depth.shape}")
        
        return depth
    
    def _step6_high_res_depth(self,
                             depth_basic: np.ndarray,
                             confidence: np.ndarray,
                             sub_apertures: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """고해상도 Depth 정제"""
        refiner = MultiViewDepthRefiner(
            target_size=tuple(self.config['target_size']),
            camera_params=self.config['camera_params']
        )
        
        depth_hires, conf_hires = refiner.refine_depth(
            depth_basic,
            confidence,
            sub_apertures,
            method=self.config['depth_refine_method']
        )
        
        if self.config['depth_post_process']:
            depth_hires = refiner.post_process_depth(
                depth_hires,
                conf_hires,
                fill_holes=True,
                smooth=True
            )
        
        # 저장
        output_path = self.output_dir / 'step6_depth_hires'
        output_path.mkdir(exist_ok=True)
        
        vis = visualize_depth(depth_hires, conf_hires,
                             str(output_path / 'depth_hires.png'))
        
        # 메트릭
        metrics = refiner.compute_depth_metrics(depth_hires)
        print(f"  Depth 메트릭:")
        for key, value in metrics.items():
            print(f"    - {key}: {value:.2f}")
        
        print(f"✓ 고해상도 Depth 생성: {depth_hires.shape}")
        
        return depth_hires, conf_hires
    
    def _step7_refocusing(self,
                         sub_apertures: np.ndarray,
                         depth_map: np.ndarray) -> Tuple[list, Optional[np.ndarray]]:
        """재초점"""
        engine = RefocusEngine(
            target_size=tuple(self.config['target_size']),
            camera_params=self.config['camera_params']
        )
        
        output_path = self.output_dir / 'step7_refocusing'
        output_path.mkdir(exist_ok=True)
        
        # 재초점 스택
        refocus_stack = engine.generate_refocus_stack(
            sub_apertures,
            depth_map,
            num_depths=self.config['num_refocus_depths'],
            output_dir=str(output_path / 'stack')
        )
        
        # 애니메이션
        if self.config['create_refocus_animation']:
            create_refocus_animation(
                refocus_stack,
                str(output_path / 'refocus_animation.gif'),
                fps=5
            )
        
        # All-in-focus
        all_in_focus = None
        if self.config['create_all_in_focus']:
            all_in_focus = engine.create_all_in_focus(
                sub_apertures,
                depth_map,
                num_slices=20
            )
            
            cv2.imwrite(
                str(output_path / 'all_in_focus.png'),
                cv2.cvtColor(all_in_focus, cv2.COLOR_RGB2BGR)
            )
        
        print(f"✓ 재초점 생성 완료: {len(refocus_stack)}개 깊이")
        
        return refocus_stack, all_in_focus
    
    def _step8_view_synthesis(self,
                             sub_apertures: np.ndarray,
                             depth_maps: Optional[np.ndarray] = None) -> np.ndarray:
        """시점 합성"""
        synthesizer = ViewSynthesizer(
            camera_params=self.config['camera_params']
        )
        
        dense_views = synthesizer.synthesize_dense_views(
            sub_apertures,
            depth_maps=None,  # 단순 보간 사용
            target_resolution=tuple(self.config['novel_view_resolution']),
            method='bilinear'
        )
        
        output_path = self.output_dir / 'step8_novel_views'
        output_path.mkdir(exist_ok=True)
        
        # 그리드 저장
        synthesizer.save_view_grid(
            dense_views,
            str(output_path / 'view_grid.png'),
            rows=7,
            cols=7
        )
        
        # 애니메이션
        if self.config['create_view_animation']:
            synthesizer.create_view_animation(
                dense_views,
                str(output_path / 'view_animation_horizontal.gif'),
                pattern='horizontal',
                fps=10
            )
        
        print(f"✓ 시점 합성 완료: {dense_views.shape[0]}×{dense_views.shape[1]} 시점")
        
        return dense_views
    
    def _step9_color_mapping(self,
                            sub_apertures: np.ndarray,
                            depth_map: np.ndarray) -> np.ndarray:
        """컬러 매핑"""
        mapper = ColorMapper(camera_params=self.config['camera_params'])
        
        color_map = mapper.extract_color_map(
            sub_apertures,
            depth_map,
            method=self.config['color_method']
        )
        
        output_path = self.output_dir / 'step9_color_mapping'
        output_path.mkdir(exist_ok=True)
        
        # 모든 출력 생성
        export_all_outputs(
            depth_map,
            color_map,
            str(output_path),
            camera_params=self.config['camera_params']
        )
        
        print(f"✓ 컬러 매핑 완료: {color_map.shape}")
        
        return color_map
    
    def _save_summary(self):
        """최종 요약 저장"""
        summary_path = self.output_dir / 'SUMMARY.txt'
        
        with open(summary_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("Light Field Processing Summary\n")
            f.write("="*70 + "\n\n")
            
            f.write("입력:\n")
            f.write(f"  - MLA 영상: {self.config['light_field_path']}\n")
            f.write(f"  - White 영상: {self.config['white_path']}\n\n")
            
            f.write("출력:\n")
            for key, value in self.results.items():
                if isinstance(value, np.ndarray):
                    f.write(f"  - {key}: {value.shape}\n")
                elif isinstance(value, list):
                    f.write(f"  - {key}: {len(value)}개 항목\n")
                else:
                    f.write(f"  - {key}: {type(value)}\n")
            
            f.write(f"\n출력 디렉토리: {self.output_dir}\n")
        
        print(f"✓ 요약 저장: {summary_path}")


def main():
    """메인 실행 함수"""
    # 설정 (필요시 수정)
    config = {
        'light_field_path': './EIA.bmp',
        'white_path': './white.bmp',
        'output_dir': 'light_field_output_final',
        
        'target_size': (280, 352),
        'novel_view_resolution': (21, 21),
        'num_refocus_depths': 10,
        
        'depth_refine_method': 'multiview_fusion',
        'color_method': 'center_view',
    }
    
    # 파이프라인 실행
    pipeline = LightFieldMasterPipeline(config)
    results = pipeline.run()
    
    print("\n" + "="*70)
    print("모든 처리 완료!")
    print("="*70)
    print(f"\n결과물을 확인하세요: {pipeline.output_dir}")
    print("\n주요 출력:")
    print("  1. step7_refocusing/: 재초점 영상 스택")
    print("  2. step8_novel_views/: 다시점 영상")
    print("  3. step6_depth_hires/: 고해상도 Depth Map")
    print("  4. step9_color_mapping/: Color Map + 3D Point Cloud")
    print("="*70)


if __name__ == "__main__":
    main()
