"""
Novel View Synthesis Module
기존 11×11 시점을 보간하여 21×21 또는 더 많은 가상 시점 생성

개발: Dr. Angle (SW Developer)
연구: Dr. Jason (Researcher)

방법:
1. Bilinear interpolation (간단)
2. Depth-guided warping (고급)
3. Multi-view blending
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict
from tqdm import tqdm
import os


class ViewSynthesizer:
    """
    Novel View Synthesis - 새로운 가상 시점 생성
    """
    
    def __init__(self,
                 camera_params: Optional[Dict] = None):
        """
        Parameters:
        -----------
        camera_params : Optional[Dict]
            카메라 파라미터
        """
        self.params = {
            'baseline': 0.5,
            'focal_length': 50.0,
        }
        if camera_params is not None:
            self.params.update(camera_params)
        
        print(f"[ViewSynthesizer 초기화]")
        print(f"  - Baseline: {self.params['baseline']} mm")
    
    def synthesize_dense_views(self,
                              sub_apertures: np.ndarray,
                              depth_maps: Optional[np.ndarray] = None,
                              target_resolution: Tuple[int, int] = (21, 21),
                              method: str = 'bilinear') -> np.ndarray:
        """
        고밀도 시점 생성
        
        Parameters:
        -----------
        sub_apertures : np.ndarray
            원본 서브애퍼처 (11, 11, H, W, 3)
        depth_maps : Optional[np.ndarray]
            각 시점의 깊이 맵 (11, 11, H, W)
        target_resolution : Tuple[int, int]
            목표 시점 해상도 (u_new, v_new)
        method : str
            합성 방법 ('bilinear', 'depth_guided')
        
        Returns:
        --------
        dense_views : np.ndarray
            고밀도 시점 배열 (u_new, v_new, H, W, 3)
        """
        print(f"\n[시점 합성 시작]")
        print(f"  - 입력: {sub_apertures.shape[0]}×{sub_apertures.shape[1]} 시점")
        print(f"  - 목표: {target_resolution[0]}×{target_resolution[1]} 시점")
        print(f"  - 방법: {method}")
        
        num_u_src, num_v_src = sub_apertures.shape[:2]
        num_u_tgt, num_v_tgt = target_resolution
        h, w = sub_apertures.shape[2:4]
        
        # 출력 배열
        dense_views = np.zeros((num_u_tgt, num_v_tgt, h, w, 3), dtype=np.uint8)
        
        # 각 목표 시점 생성
        for u_tgt in tqdm(range(num_u_tgt), desc="시점 생성 (u)"):
            for v_tgt in range(num_v_tgt):
                # 목표 위치를 원본 좌표계로 변환
                u_src_float = u_tgt * (num_u_src - 1) / (num_u_tgt - 1)
                v_src_float = v_tgt * (num_v_src - 1) / (num_v_tgt - 1)
                
                if method == 'bilinear':
                    # Bilinear 보간
                    view = self._bilinear_view_interpolation(
                        sub_apertures,
                        (u_src_float, v_src_float)
                    )
                
                elif method == 'depth_guided' and depth_maps is not None:
                    # Depth-guided 합성
                    view = self._depth_guided_synthesis(
                        sub_apertures,
                        depth_maps,
                        (u_src_float, v_src_float)
                    )
                
                else:
                    # 가장 가까운 이웃 사용
                    u_nearest = int(round(u_src_float))
                    v_nearest = int(round(v_src_float))
                    u_nearest = np.clip(u_nearest, 0, num_u_src - 1)
                    v_nearest = np.clip(v_nearest, 0, num_v_src - 1)
                    view = sub_apertures[u_nearest, v_nearest]
                
                dense_views[u_tgt, v_tgt] = view
        
        print(f"  ✓ 시점 합성 완료: {dense_views.shape[0]}×{dense_views.shape[1]} 시점")
        
        return dense_views
    
    def _bilinear_view_interpolation(self,
                                     views: np.ndarray,
                                     position: Tuple[float, float]) -> np.ndarray:
        """
        Bilinear 시점 보간
        
        Parameters:
        -----------
        views : np.ndarray
            원본 시점 배열 (u, v, h, w, c)
        position : Tuple[float, float]
            목표 위치 (u_float, v_float)
        
        Returns:
        --------
        interpolated : np.ndarray
            보간된 시점
        """
        u_float, v_float = position
        num_u, num_v = views.shape[:2]
        
        # 인접 정수 좌표
        u0 = int(np.floor(u_float))
        u1 = min(u0 + 1, num_u - 1)
        v0 = int(np.floor(v_float))
        v1 = min(v0 + 1, num_v - 1)
        
        # 가중치
        wu = u_float - u0
        wv = v_float - v0
        
        # Bilinear 보간
        interpolated = (
            (1 - wu) * (1 - wv) * views[u0, v0] +
            wu * (1 - wv) * views[u1, v0] +
            (1 - wu) * wv * views[u0, v1] +
            wu * wv * views[u1, v1]
        )
        
        return interpolated.astype(np.uint8)
    
    def _depth_guided_synthesis(self,
                               views: np.ndarray,
                               depths: np.ndarray,
                               position: Tuple[float, float]) -> np.ndarray:
        """
        Depth-guided 시점 합성
        
        더 정확한 방법: depth로 워핑 후 블렌딩
        """
        u_float, v_float = position
        num_u, num_v = views.shape[:2]
        h, w = views.shape[2:4]
        
        # 가장 가까운 4개 시점 찾기
        u0 = int(np.floor(u_float))
        u1 = min(u0 + 1, num_u - 1)
        v0 = int(np.floor(v_float))
        v1 = min(v0 + 1, num_v - 1)
        
        # 각 시점을 목표 위치로 워핑
        warped_views = []
        weights = []
        
        for u, v in [(u0, v0), (u1, v0), (u0, v1), (u1, v1)]:
            # Baseline 계산
            baseline_u = u_float - u
            baseline_v = v_float - v
            
            # Depth로 워핑
            view = views[u, v]
            depth = depths[u, v]
            
            # Disparity 계산
            # disp = baseline * f / depth
            disp_x = baseline_u * self.params['focal_length'] / (depth + 1e-6)
            disp_y = baseline_v * self.params['focal_length'] / (depth + 1e-6)
            
            # 워핑
            warped = self._warp_image(view, disp_x, disp_y)
            warped_views.append(warped)
            
            # 가중치 (거리 기반)
            dist = np.sqrt((u - u_float)**2 + (v - v_float)**2)
            weight = np.exp(-dist**2 / (2 * 0.5**2))
            weights.append(weight)
        
        # 가중 평균
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        synthesized = np.zeros_like(warped_views[0], dtype=np.float32)
        for warped, weight in zip(warped_views, weights):
            synthesized += warped.astype(np.float32) * weight
        
        return synthesized.astype(np.uint8)
    
    def _warp_image(self,
                   image: np.ndarray,
                   disp_x: np.ndarray,
                   disp_y: np.ndarray) -> np.ndarray:
        """
        이미지 워핑
        """
        h, w = image.shape[:2]
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        
        x_new = x + disp_x
        y_new = y + disp_y
        
        x_new = np.clip(x_new, 0, w - 1).astype(np.float32)
        y_new = np.clip(y_new, 0, h - 1).astype(np.float32)
        
        warped = cv2.remap(
            image,
            x_new,
            y_new,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT
        )
        
        return warped
    
    def create_view_animation(self,
                             dense_views: np.ndarray,
                             output_path: str,
                             pattern: str = 'horizontal',
                             fps: int = 10):
        """
        시점 이동 애니메이션 생성
        
        Parameters:
        -----------
        dense_views : np.ndarray
            고밀도 시점 (u, v, h, w, c)
        output_path : str
            출력 경로
        pattern : str
            이동 패턴 ('horizontal', 'vertical', 'circular', 'zigzag')
        fps : int
            프레임 레이트
        """
        import imageio
        
        print(f"\n[시점 애니메이션 생성]")
        print(f"  - 패턴: {pattern}")
        
        num_u, num_v = dense_views.shape[:2]
        frames = []
        
        if pattern == 'horizontal':
            # 수평 이동 (중앙 v 고정)
            v_center = num_v // 2
            for u in range(num_u):
                frames.append(dense_views[u, v_center])
            # 역방향
            for u in range(num_u - 2, 0, -1):
                frames.append(dense_views[u, v_center])
        
        elif pattern == 'vertical':
            # 수직 이동 (중앙 u 고정)
            u_center = num_u // 2
            for v in range(num_v):
                frames.append(dense_views[u_center, v])
            for v in range(num_v - 2, 0, -1):
                frames.append(dense_views[u_center, v])
        
        elif pattern == 'circular':
            # 원형 이동
            center_u, center_v = num_u // 2, num_v // 2
            radius = min(num_u, num_v) // 2 - 1
            
            for angle in np.linspace(0, 2 * np.pi, 36, endpoint=False):
                u = int(center_u + radius * np.cos(angle))
                v = int(center_v + radius * np.sin(angle))
                u = np.clip(u, 0, num_u - 1)
                v = np.clip(v, 0, num_v - 1)
                frames.append(dense_views[u, v])
        
        elif pattern == 'zigzag':
            # 지그재그
            for v in range(num_v):
                if v % 2 == 0:
                    # 좌→우
                    for u in range(num_u):
                        frames.append(dense_views[u, v])
                else:
                    # 우→좌
                    for u in range(num_u - 1, -1, -1):
                        frames.append(dense_views[u, v])
        
        # 저장
        imageio.mimsave(output_path, frames, fps=fps)
        print(f"  ✓ 애니메이션 저장: {output_path}")
        print(f"    - 프레임 수: {len(frames)}")
    
    def save_view_grid(self,
                      dense_views: np.ndarray,
                      output_path: str,
                      rows: Optional[int] = None,
                      cols: Optional[int] = None):
        """
        시점 그리드 이미지 저장
        
        Parameters:
        -----------
        dense_views : np.ndarray
            고밀도 시점
        output_path : str
            출력 경로
        rows, cols : Optional[int]
            그리드 행/열 수 (None이면 전체)
        """
        num_u, num_v = dense_views.shape[:2]
        h, w = dense_views.shape[2:4]
        
        if rows is None:
            rows = num_u
        if cols is None:
            cols = num_v
        
        # 그리드 생성
        grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        
        for i in range(rows):
            for j in range(cols):
                u = int(i * (num_u - 1) / (rows - 1))
                v = int(j * (num_v - 1) / (cols - 1))
                
                grid[i*h:(i+1)*h, j*w:(j+1)*w] = dense_views[u, v]
        
        # 저장
        cv2.imwrite(output_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(f"  ✓ 시점 그리드 저장: {output_path}")
        print(f"    - 크기: {grid.shape}")


if __name__ == "__main__":
    # 테스트
    print("=" * 60)
    print("Novel View Synthesis Module Test")
    print("=" * 60)
    
    # 가상 데이터
    sub_apertures = np.random.rand(11, 11, 16, 22, 3) * 255
    sub_apertures = sub_apertures.astype(np.uint8)
    
    # 간단한 depth (옵션)
    depth_maps = np.random.rand(11, 11, 16, 22) * 50 + 50
    
    # Synthesizer 생성
    synthesizer = ViewSynthesizer()
    
    # 테스트 1: Bilinear 보간
    print(f"\n{'='*60}")
    print("테스트 1: Bilinear 시점 합성")
    print(f"{'='*60}")
    
    dense_views = synthesizer.synthesize_dense_views(
        sub_apertures,
        depth_maps=None,
        target_resolution=(21, 21),
        method='bilinear'
    )
    
    print(f"결과: {dense_views.shape}")
    
    # 테스트 2: 그리드 저장
    print(f"\n{'='*60}")
    print("테스트 2: 시점 그리드 저장")
    print(f"{'='*60}")
    
    synthesizer.save_view_grid(
        dense_views,
        '/home/claude/test_view_grid.png',
        rows=5,
        cols=5
    )
    
    # 테스트 3: 애니메이션
    print(f"\n{'='*60}")
    print("테스트 3: 시점 애니메이션")
    print(f"{'='*60}")
    
    synthesizer.create_view_animation(
        dense_views,
        '/home/claude/test_view_anim.gif',
        pattern='horizontal'
    )
    
    print(f"\n{'='*60}")
    print("테스트 완료!")
    print(f"{'='*60}")
