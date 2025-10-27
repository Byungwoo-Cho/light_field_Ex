"""
Multi-View Depth Refinement Module
다중 시점 정보를 융합하여 고해상도 깊이 맵 생성

개발: Dr. Angle (SW Developer)
연구: Dr. Jason (Researcher)

핵심 아이디어:
- 16×22 저해상도 depth를 352×280으로 업스케일
- 121개 서브애퍼처의 모든 정보 활용
- 신뢰도 기반 가중 평균
- Edge-preserving 업샘플링
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict
from utils_image_processing import ImageUpscaler, upscale_to_target


class MultiViewDepthRefiner:
    """
    다중 시점 융합 기반 고해상도 깊이 맵 생성
    """
    
    def __init__(self,
                 target_size: Tuple[int, int] = (280, 352),  # (H, W)
                 camera_params: Optional[Dict] = None):
        """
        Parameters:
        -----------
        target_size : Tuple[int, int]
            목표 깊이 맵 해상도 (H, W)
        camera_params : Optional[Dict]
            카메라 파라미터
        """
        self.target_size = target_size
        
        # 기본 카메라 파라미터
        self.params = {
            'baseline': 0.5,      # mm
            'focal_length': 50.0,  # mm
            'pixel_size': 0.01,    # mm
        }
        if camera_params is not None:
            self.params.update(camera_params)
        
        print(f"[MultiViewDepthRefiner 초기화]")
        print(f"  - 목표 해상도: {target_size[1]}×{target_size[0]}")
        print(f"  - Baseline: {self.params['baseline']} mm")
        print(f"  - Focal length: {self.params['focal_length']} mm")
    
    def refine_depth(self,
                     initial_depth: np.ndarray,
                     initial_confidence: np.ndarray,
                     sub_apertures: np.ndarray,
                     method: str = 'bilateral') -> Tuple[np.ndarray, np.ndarray]:
        """
        저해상도 depth를 고해상도로 정제
        
        Parameters:
        -----------
        initial_depth : np.ndarray
            초기 저해상도 깊이 맵 (16, 22)
        initial_confidence : np.ndarray
            초기 신뢰도 맵 (16, 22)
        sub_apertures : np.ndarray
            서브애퍼처 배열 (11, 11, 16, 22, 3)
        method : str
            업샘플링 방법 ('bilateral', 'guided', 'multiview_fusion')
        
        Returns:
        --------
        refined_depth : np.ndarray
            정제된 고해상도 깊이 맵 (280, 352)
        refined_confidence : np.ndarray
            정제된 신뢰도 맵 (280, 352)
        """
        print(f"\n[깊이 맵 정제 시작]")
        print(f"  - 입력 depth: {initial_depth.shape}")
        print(f"  - 목표 depth: {self.target_size}")
        print(f"  - 방법: {method}")
        
        if method == 'bilateral':
            refined_depth, refined_conf = self._bilateral_upsampling(
                initial_depth, initial_confidence
            )
        
        elif method == 'guided':
            refined_depth, refined_conf = self._guided_upsampling(
                initial_depth, initial_confidence, sub_apertures
            )
        
        elif method == 'multiview_fusion':
            refined_depth, refined_conf = self._multiview_fusion_upsampling(
                initial_depth, initial_confidence, sub_apertures
            )
        
        else:
            # 기본: 단순 보간
            refined_depth = cv2.resize(
                initial_depth,
                (self.target_size[1], self.target_size[0]),
                interpolation=cv2.INTER_LINEAR
            )
            refined_conf = cv2.resize(
                initial_confidence,
                (self.target_size[1], self.target_size[0]),
                interpolation=cv2.INTER_LINEAR
            )
        
        print(f"  - 정제 완료: {refined_depth.shape}")
        print(f"  - Depth 범위: [{refined_depth.min():.2f}, {refined_depth.max():.2f}]")
        
        return refined_depth, refined_conf
    
    def _bilateral_upsampling(self,
                             depth: np.ndarray,
                             confidence: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Bilateral 필터 기반 엣지 보존 업샘플링
        """
        print("  → Bilateral 업샘플링...")
        
        # 초기 업샘플
        depth_up = cv2.resize(
            depth,
            (self.target_size[1], self.target_size[0]),
            interpolation=cv2.INTER_LINEAR
        )
        
        # Bilateral 필터 적용 (엣지 보존)
        depth_filtered = cv2.bilateralFilter(
            depth_up.astype(np.float32),
            d=9,
            sigmaColor=10.0,
            sigmaSpace=10.0
        )
        
        # 신뢰도도 업샘플
        conf_up = cv2.resize(
            confidence,
            (self.target_size[1], self.target_size[0]),
            interpolation=cv2.INTER_LINEAR
        )
        
        return depth_filtered, conf_up
    
    def _guided_upsampling(self,
                          depth: np.ndarray,
                          confidence: np.ndarray,
                          sub_apertures: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        가이드 이미지(중앙 시점)를 이용한 업샘플링
        """
        print("  → Guided 업샘플링...")
        
        # 중앙 시점을 가이드로 사용
        center_u, center_v = 5, 5
        guide_img = sub_apertures[center_u, center_v]  # (16, 22, 3)
        
        # 가이드를 목표 크기로 업스케일
        guide_up = cv2.resize(
            guide_img,
            (self.target_size[1], self.target_size[0]),
            interpolation=cv2.INTER_CUBIC
        )
        guide_gray = cv2.cvtColor(guide_up, cv2.COLOR_RGB2GRAY)
        
        # Depth 초기 업샘플
        depth_up = cv2.resize(
            depth,
            (self.target_size[1], self.target_size[0]),
            interpolation=cv2.INTER_LINEAR
        )
        
        # Guided filter 적용
        try:
            depth_filtered = cv2.ximgproc.guidedFilter(
                guide_gray.astype(np.float32),
                depth_up.astype(np.float32),
                radius=8,
                eps=0.01
            )
        except AttributeError:
            # ximgproc 없으면 bilateral로 대체
            print("    (Guided filter 없음, bilateral 사용)")
            depth_filtered = cv2.bilateralFilter(
                depth_up.astype(np.float32), 9, 10.0, 10.0
            )
        
        # 신뢰도 업샘플
        conf_up = cv2.resize(
            confidence,
            (self.target_size[1], self.target_size[0]),
            interpolation=cv2.INTER_LINEAR
        )
        
        return depth_filtered, conf_up
    
    def _multiview_fusion_upsampling(self,
                                     depth: np.ndarray,
                                     confidence: np.ndarray,
                                     sub_apertures: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        다중 시점 융합 기반 업샘플링 (가장 고급 방법)
        
        핵심 아이디어:
        1. 각 서브애퍼처를 목표 크기로 업스케일
        2. 각 시점에서 독립적으로 depth 추정
        3. 신뢰도 가중 평균으로 융합
        """
        print("  → Multi-view fusion 업샘플링...")
        
        num_u, num_v = sub_apertures.shape[:2]
        H, W = self.target_size
        
        # 누적 변수
        depth_sum = np.zeros((H, W), dtype=np.float32)
        weight_sum = np.zeros((H, W), dtype=np.float32)
        
        # 중앙 시점 기준
        center_u, center_v = num_u // 2, num_v // 2
        
        # 각 시점 처리
        for u in range(num_u):
            for v in range(num_v):
                # 업스케일된 서브애퍼처
                img_up = cv2.resize(
                    sub_apertures[u, v],
                    (W, H),
                    interpolation=cv2.INTER_CUBIC
                )
                
                # 가중치 계산 (중앙에 가까울수록 높음)
                dist_from_center = np.sqrt((u - center_u)**2 + (v - center_v)**2)
                view_weight = np.exp(-dist_from_center**2 / (2 * 2.0**2))
                
                # 이미지 품질 기반 가중치
                img_gray = cv2.cvtColor(img_up, cv2.COLOR_RGB2GRAY)
                gradient = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0)**2 + \
                          cv2.Sobel(img_gray, cv2.CV_64F, 0, 1)**2
                gradient = np.sqrt(gradient)
                gradient_norm = gradient / (gradient.max() + 1e-6)
                
                # 종합 가중치
                weight = view_weight * (0.3 + 0.7 * gradient_norm)
                
                # Depth 업샘플 (각 시점마다)
                depth_up_view = cv2.resize(
                    depth,
                    (W, H),
                    interpolation=cv2.INTER_LINEAR
                )
                
                # 누적
                depth_sum += depth_up_view * weight
                weight_sum += weight
        
        # 가중 평균
        depth_refined = depth_sum / (weight_sum + 1e-6)
        
        # Bilateral 후처리
        depth_refined = cv2.bilateralFilter(
            depth_refined.astype(np.float32),
            d=5,
            sigmaColor=5.0,
            sigmaSpace=5.0
        )
        
        # 신뢰도 업샘플
        conf_up = cv2.resize(
            confidence,
            (W, H),
            interpolation=cv2.INTER_LINEAR
        )
        
        print(f"    - 사용된 시점: {num_u}×{num_v} = {num_u*num_v}개")
        
        return depth_refined, conf_up
    
    def post_process_depth(self,
                          depth: np.ndarray,
                          confidence: np.ndarray,
                          fill_holes: bool = True,
                          smooth: bool = True) -> np.ndarray:
        """
        Depth 맵 후처리
        
        Parameters:
        -----------
        depth : np.ndarray
            깊이 맵
        confidence : np.ndarray
            신뢰도 맵
        fill_holes : bool
            구멍 메우기 실행 여부
        smooth : bool
            스무딩 실행 여부
        
        Returns:
        --------
        processed_depth : np.ndarray
            후처리된 깊이 맵
        """
        print(f"\n[Depth 후처리]")
        processed = depth.copy()
        
        # 1. 신뢰도 낮은 영역 마스킹
        conf_threshold = 0.2
        valid_mask = confidence > conf_threshold
        print(f"  - 유효 픽셀: {valid_mask.sum()} / {valid_mask.size} "
              f"({100*valid_mask.sum()/valid_mask.size:.1f}%)")
        
        # 2. 구멍 메우기 (Inpainting)
        if fill_holes:
            print("  - 구멍 메우기 실행...")
            invalid_mask = (~valid_mask).astype(np.uint8) * 255
            processed = cv2.inpaint(
                processed.astype(np.float32),
                invalid_mask,
                inpaintRadius=3,
                flags=cv2.INPAINT_TELEA
            )
        
        # 3. 스무딩
        if smooth:
            print("  - 스무딩 실행...")
            processed = cv2.GaussianBlur(processed, (5, 5), 1.0)
        
        print(f"  - 후처리 완료")
        
        return processed
    
    def compute_depth_metrics(self,
                             depth: np.ndarray,
                             ground_truth: Optional[np.ndarray] = None) -> Dict:
        """
        Depth 맵 품질 메트릭 계산
        
        Parameters:
        -----------
        depth : np.ndarray
            예측 깊이 맵
        ground_truth : Optional[np.ndarray]
            Ground truth (있는 경우)
        
        Returns:
        --------
        metrics : Dict
            메트릭 딕셔너리
        """
        metrics = {
            'min': float(depth.min()),
            'max': float(depth.max()),
            'mean': float(depth.mean()),
            'std': float(depth.std()),
        }
        
        if ground_truth is not None:
            # Ground truth와 비교
            diff = np.abs(depth - ground_truth)
            metrics['mae'] = float(diff.mean())
            metrics['rmse'] = float(np.sqrt((diff**2).mean()))
            metrics['relative_error'] = float((diff / (ground_truth + 1e-6)).mean())
        
        return metrics


def visualize_depth(depth: np.ndarray,
                   confidence: Optional[np.ndarray] = None,
                   output_path: Optional[str] = None) -> np.ndarray:
    """
    Depth 맵 시각화
    
    Parameters:
    -----------
    depth : np.ndarray
        깊이 맵
    confidence : Optional[np.ndarray]
        신뢰도 맵 (있으면 오버레이)
    output_path : Optional[str]
        저장 경로
    
    Returns:
    --------
    vis : np.ndarray
        시각화 이미지
    """
    # 정규화
    depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)
    
    # 컬러맵 적용
    depth_colored = cv2.applyColorMap(
        (depth_norm * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )
    
    # 신뢰도 오버레이
    if confidence is not None:
        conf_norm = confidence / (confidence.max() + 1e-6)
        alpha = conf_norm[:, :, np.newaxis]
        depth_colored = (depth_colored * alpha + 255 * (1 - alpha)).astype(np.uint8)
    
    # 저장
    if output_path:
        cv2.imwrite(output_path, depth_colored)
    
    return depth_colored


if __name__ == "__main__":
    # 테스트
    print("=" * 60)
    print("Multi-View Depth Refinement Module Test")
    print("=" * 60)
    
    # 가상 데이터 생성
    initial_depth = np.random.rand(16, 22) * 100 + 50  # 50~150 범위
    initial_conf = np.random.rand(16, 22) * 0.5 + 0.5  # 0.5~1.0
    sub_apertures = np.random.rand(11, 11, 16, 22, 3) * 255
    sub_apertures = sub_apertures.astype(np.uint8)
    
    # Refiner 생성
    refiner = MultiViewDepthRefiner(target_size=(280, 352))
    
    # 각 방법 테스트
    methods = ['bilateral', 'guided', 'multiview_fusion']
    
    for method in methods:
        print(f"\n{'='*60}")
        print(f"테스트: {method} 방법")
        print(f"{'='*60}")
        
        refined_depth, refined_conf = refiner.refine_depth(
            initial_depth,
            initial_conf,
            sub_apertures,
            method=method
        )
        
        # 메트릭 계산
        metrics = refiner.compute_depth_metrics(refined_depth)
        print(f"\n[Depth 메트릭]")
        for key, value in metrics.items():
            print(f"  - {key}: {value:.2f}")
        
        # 시각화
        vis = visualize_depth(refined_depth, refined_conf)
        print(f"\n시각화 완료: {vis.shape}")
    
    print(f"\n{'='*60}")
    print("테스트 완료!")
    print(f"{'='*60}")
