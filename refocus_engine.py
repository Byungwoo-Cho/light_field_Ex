"""
High-Resolution Refocusing Engine
Shift-and-Sum 알고리즘 기반 다양한 깊이에서의 재초점 영상 생성

개발: Dr. Angle (SW Developer)
연구: Dr. Jason (Researcher)

핵심 원리:
- 121개 서브애퍼처를 깊이 정보로 정렬하여 합산
- 특정 깊이 평면에 초점 맞춤
- 결과: 원본 MLA 해상도에 가까운 고해상도 재초점 영상
"""

import numpy as np
import cv2
from typing import Tuple, List, Optional, Dict
from tqdm import tqdm
import os


class RefocusEngine:
    """
    고해상도 재초점 영상 생성 엔진
    """
    
    def __init__(self,
                 target_size: Tuple[int, int] = (280, 352),  # (H, W)
                 camera_params: Optional[Dict] = None):
        """
        Parameters:
        -----------
        target_size : Tuple[int, int]
            목표 영상 해상도 (H, W)
        camera_params : Optional[Dict]
            카메라 파라미터
        """
        self.target_size = target_size
        
        # 기본 카메라 파라미터
        self.params = {
            'baseline': 0.5,        # mm, 시점 간 간격
            'focal_length': 50.0,   # mm
            'pixel_size': 0.01,     # mm
            'f_number': 2.0,        # 조리개 값
        }
        if camera_params is not None:
            self.params.update(camera_params)
        
        print(f"[RefocusEngine 초기화]")
        print(f"  - 목표 해상도: {target_size[1]}×{target_size[0]}")
        print(f"  - Baseline: {self.params['baseline']} mm")
        print(f"  - F-number: f/{self.params['f_number']}")
    
    def refocus_at_depth(self,
                        sub_apertures: np.ndarray,
                        depth_map: np.ndarray,
                        target_depth: float,
                        weight_method: str = 'gaussian',
                        use_confidence: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        특정 깊이에서 재초점 영상 생성
        
        Parameters:
        -----------
        sub_apertures : np.ndarray
            서브애퍼처 배열 (11, 11, 16, 22, 3)
        depth_map : np.ndarray
            깊이 맵 (16, 22) 또는 (280, 352)
        target_depth : float
            재초점 목표 깊이
        weight_method : str
            가중치 방법 ('gaussian', 'uniform', 'distance')
        use_confidence : bool
            품질 기반 신뢰도 사용 여부
        
        Returns:
        --------
        refocused_image : np.ndarray
            재초점 영상 (280, 352, 3)
        weight_map : np.ndarray
            사용된 가중치 맵 (280, 352)
        """
        num_u, num_v = sub_apertures.shape[:2]
        H, W = self.target_size
        
        # Depth 맵을 목표 크기로 맞추기
        if depth_map.shape[:2] != (H, W):
            depth_map_resized = cv2.resize(
                depth_map, (W, H), interpolation=cv2.INTER_LINEAR
            )
        else:
            depth_map_resized = depth_map
        
        # 재초점 영상 및 가중치 누적
        refocused = np.zeros((H, W, 3), dtype=np.float32)
        weight_sum = np.zeros((H, W), dtype=np.float32)
        
        # 중앙 시점
        center_u, center_v = num_u // 2, num_v // 2
        
        # 각 서브애퍼처 처리
        for u in range(num_u):
            for v in range(num_v):
                # 1. 업스케일
                img_up = cv2.resize(
                    sub_apertures[u, v],
                    (W, H),
                    interpolation=cv2.INTER_CUBIC
                )
                
                # 2. Shift 계산 (depth-guided)
                # shift = (u - center_u) * (1/target_depth - 1/depth_map) * scale
                baseline_u = (u - center_u) * self.params['baseline']
                baseline_v = (v - center_v) * self.params['baseline']
                
                # Disparity 계산
                disparity_x = baseline_u * self.params['focal_length'] * \
                             (1.0 / target_depth - 1.0 / (depth_map_resized + 1e-6))
                disparity_y = baseline_v * self.params['focal_length'] * \
                             (1.0 / target_depth - 1.0 / (depth_map_resized + 1e-6))
                
                # 3. 워핑
                img_warped = self._warp_image(img_up, disparity_x, disparity_y)
                
                # 4. 가중치 계산
                weight = self._compute_weight(
                    u, v, center_u, center_v,
                    img_warped,
                    depth_map_resized,
                    target_depth,
                    method=weight_method
                )
                
                # 5. 신뢰도 적용
                if use_confidence:
                    confidence = self._compute_confidence(img_warped)
                    weight = weight * confidence
                
                # 6. 누적
                refocused += img_warped * weight[:, :, np.newaxis]
                weight_sum += weight
        
        # 가중 평균
        refocused = refocused / (weight_sum[:, :, np.newaxis] + 1e-6)
        refocused = np.clip(refocused, 0, 255).astype(np.uint8)
        
        return refocused, weight_sum
    
    def generate_refocus_stack(self,
                              sub_apertures: np.ndarray,
                              depth_map: np.ndarray,
                              num_depths: int = 10,
                              depth_range: Optional[Tuple[float, float]] = None,
                              output_dir: Optional[str] = None) -> List[np.ndarray]:
        """
        다양한 깊이에서의 재초점 영상 스택 생성
        
        Parameters:
        -----------
        sub_apertures : np.ndarray
            서브애퍼처 배열
        depth_map : np.ndarray
            깊이 맵
        num_depths : int
            생성할 깊이 레벨 수
        depth_range : Optional[Tuple[float, float]]
            깊이 범위 (min, max), None이면 자동 계산
        output_dir : Optional[str]
            저장 디렉토리
        
        Returns:
        --------
        refocus_stack : List[np.ndarray]
            재초점 영상 리스트
        """
        print(f"\n[재초점 스택 생성]")
        print(f"  - 깊이 레벨: {num_depths}개")
        
        # 깊이 범위 결정
        if depth_range is None:
            depth_min = depth_map.min()
            depth_max = depth_map.max()
            # 여유 추가
            depth_range = (depth_min * 0.8, depth_max * 1.2)
        
        print(f"  - 깊이 범위: {depth_range[0]:.1f} ~ {depth_range[1]:.1f}")
        
        # 깊이 값들
        depths = np.linspace(depth_range[0], depth_range[1], num_depths)
        
        # 각 깊이에서 재초점
        refocus_stack = []
        
        for i, depth in enumerate(tqdm(depths, desc="재초점 생성")):
            refocused, _ = self.refocus_at_depth(
                sub_apertures,
                depth_map,
                depth,
                weight_method='gaussian',
                use_confidence=True
            )
            
            refocus_stack.append(refocused)
            
            # 저장
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                filename = f"refocus_depth_{i:03d}_d{depth:.1f}.png"
                cv2.imwrite(
                    os.path.join(output_dir, filename),
                    cv2.cvtColor(refocused, cv2.COLOR_RGB2BGR)
                )
        
        print(f"  ✓ {len(refocus_stack)}개 재초점 영상 생성 완료")
        
        return refocus_stack
    
    def create_all_in_focus(self,
                           sub_apertures: np.ndarray,
                           depth_map: np.ndarray,
                           num_slices: int = 20) -> np.ndarray:
        """
        All-in-focus 영상 생성 (모든 깊이에 초점)
        
        Parameters:
        -----------
        sub_apertures : np.ndarray
            서브애퍼처 배열
        depth_map : np.ndarray
            깊이 맵
        num_slices : int
            깊이 슬라이스 수
        
        Returns:
        --------
        all_in_focus : np.ndarray
            전체 초점 영상
        """
        print(f"\n[All-in-focus 영상 생성]")
        print(f"  - 깊이 슬라이스: {num_slices}개")
        
        # 재초점 스택 생성
        refocus_stack = self.generate_refocus_stack(
            sub_apertures,
            depth_map,
            num_depths=num_slices,
            output_dir=None
        )
        
        H, W = self.target_size
        all_in_focus = np.zeros((H, W, 3), dtype=np.float32)
        
        # Depth 맵을 목표 크기로
        if depth_map.shape[:2] != (H, W):
            depth_resized = cv2.resize(depth_map, (W, H))
        else:
            depth_resized = depth_map
        
        # 각 픽셀에서 가장 선명한 슬라이스 선택
        depth_min = depth_map.min()
        depth_max = depth_map.max()
        depths = np.linspace(depth_min * 0.8, depth_max * 1.2, num_slices)
        
        for y in range(H):
            for x in range(W):
                # 이 픽셀의 깊이에 가장 가까운 슬라이스 찾기
                pixel_depth = depth_resized[y, x]
                closest_idx = np.argmin(np.abs(depths - pixel_depth))
                
                # 해당 슬라이스의 픽셀 선택
                all_in_focus[y, x] = refocus_stack[closest_idx][y, x]
        
        all_in_focus = np.clip(all_in_focus, 0, 255).astype(np.uint8)
        
        print(f"  ✓ All-in-focus 생성 완료")
        
        return all_in_focus
    
    def _warp_image(self,
                   image: np.ndarray,
                   disp_x: np.ndarray,
                   disp_y: np.ndarray) -> np.ndarray:
        """
        이미지 워핑 (픽셀별 disparity)
        """
        h, w = image.shape[:2]
        
        # 메시 그리드
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        
        # Disparity 적용
        x_new = x + disp_x
        y_new = y + disp_y
        
        # 경계 처리
        x_new = np.clip(x_new, 0, w - 1)
        y_new = np.clip(y_new, 0, h - 1)
        
        # 보간
        warped = cv2.remap(
            image,
            x_new.astype(np.float32),
            y_new.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )
        
        return warped
    
    def _compute_weight(self,
                       u: int, v: int,
                       center_u: int, center_v: int,
                       image: np.ndarray,
                       depth_map: np.ndarray,
                       target_depth: float,
                       method: str = 'gaussian') -> np.ndarray:
        """
        시점별 가중치 계산
        """
        h, w = image.shape[:2]
        
        if method == 'uniform':
            # 균일 가중치
            weight = np.ones((h, w), dtype=np.float32)
        
        elif method == 'gaussian':
            # 가우시안 가중치 (중앙 시점에 높은 가중치)
            dist = np.sqrt((u - center_u)**2 + (v - center_v)**2)
            sigma = 2.0
            weight = np.exp(-dist**2 / (2 * sigma**2))
            weight = np.ones((h, w)) * weight
        
        elif method == 'distance':
            # 깊이 차이 기반 가중치 (목표 깊이와 가까울수록 높음)
            depth_diff = np.abs(depth_map - target_depth)
            weight = np.exp(-depth_diff / 10.0)
        
        else:
            weight = np.ones((h, w), dtype=np.float32)
        
        return weight
    
    def _compute_confidence(self, image: np.ndarray) -> np.ndarray:
        """
        이미지 품질 기반 신뢰도 계산
        """
        # 그레이스케일 변환
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # 그래디언트 크기
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient = np.sqrt(gx**2 + gy**2)
        
        # 정규화
        confidence = gradient / (gradient.max() + 1e-6)
        
        # 스무딩
        confidence = cv2.GaussianBlur(confidence.astype(np.float32), (5, 5), 1.0)
        
        return confidence
    
    def compute_focus_measure(self, image: np.ndarray) -> float:
        """
        초점 측정 (선명도)
        
        Parameters:
        -----------
        image : np.ndarray
            입력 영상
        
        Returns:
        --------
        focus_measure : float
            초점 측정값 (높을수록 선명)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Laplacian variance (선명도 지표)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        focus_measure = laplacian.var()
        
        return focus_measure


def create_refocus_animation(refocus_stack: List[np.ndarray],
                             output_path: str,
                             fps: int = 10):
    """
    재초점 스택으로 애니메이션 생성
    
    Parameters:
    -----------
    refocus_stack : List[np.ndarray]
        재초점 영상 리스트
    output_path : str
        출력 경로 (.gif 또는 .mp4)
    fps : int
        프레임 레이트
    """
    import imageio
    
    # RGB → BGR 변환 (imageio는 RGB)
    frames = [img for img in refocus_stack]
    
    # 저장
    imageio.mimsave(output_path, frames, fps=fps)
    print(f"  ✓ 애니메이션 저장: {output_path}")


if __name__ == "__main__":
    # 테스트
    print("=" * 60)
    print("High-Resolution Refocusing Engine Test")
    print("=" * 60)
    
    # 가상 데이터
    sub_apertures = np.random.rand(11, 11, 16, 22, 3) * 255
    sub_apertures = sub_apertures.astype(np.uint8)
    
    depth_map = np.random.rand(16, 22) * 50 + 50  # 50~100 범위
    
    # 엔진 생성
    engine = RefocusEngine(target_size=(280, 352))
    
    # 테스트 1: 단일 깊이 재초점
    print(f"\n{'='*60}")
    print("테스트 1: 특정 깊이 재초점")
    print(f"{'='*60}")
    
    target_depth = 75.0
    refocused, weight = engine.refocus_at_depth(
        sub_apertures,
        depth_map,
        target_depth,
        weight_method='gaussian'
    )
    
    print(f"재초점 영상: {refocused.shape}")
    print(f"초점 측정값: {engine.compute_focus_measure(refocused):.2f}")
    
    # 테스트 2: 재초점 스택
    print(f"\n{'='*60}")
    print("테스트 2: 재초점 스택 생성")
    print(f"{'='*60}")
    
    stack = engine.generate_refocus_stack(
        sub_apertures,
        depth_map,
        num_depths=5,
        output_dir='/home/claude/test_refocus'
    )
    
    print(f"생성된 스택: {len(stack)}개 영상")
    
    # 테스트 3: All-in-focus
    print(f"\n{'='*60}")
    print("테스트 3: All-in-focus 생성")
    print(f"{'='*60}")
    
    all_in_focus = engine.create_all_in_focus(
        sub_apertures,
        depth_map,
        num_slices=10
    )
    
    print(f"All-in-focus: {all_in_focus.shape}")
    
    print(f"\n{'='*60}")
    print("테스트 완료!")
    print(f"{'='*60}")
