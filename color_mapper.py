"""
Color Mapping Module
Depth 맵과 정확히 매칭되는 컬러 정보 생성
3D 포인트 클라우드 (.ply 파일) 출력

개발: Dr. Angle (SW Developer)
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict
import struct


class ColorMapper:
    """
    Depth-aligned Color Map 생성 및 3D 포인트 클라우드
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
            'focal_length': 50.0,    # mm
            'pixel_size': 0.01,      # mm
            'baseline': 0.5,         # mm
        }
        if camera_params is not None:
            self.params.update(camera_params)
        
        print(f"[ColorMapper 초기화]")
    
    def extract_color_map(self,
                         sub_apertures: np.ndarray,
                         depth_map: np.ndarray,
                         method: str = 'center_view') -> np.ndarray:
        """
        Depth 맵과 정렬된 컬러 맵 추출
        
        Parameters:
        -----------
        sub_apertures : np.ndarray
            서브애퍼처 배열 (11, 11, h, w, 3)
        depth_map : np.ndarray
            깊이 맵 (H, W)
        method : str
            추출 방법 ('center_view', 'multiview_fusion')
        
        Returns:
        --------
        color_map : np.ndarray
            컬러 맵 (H, W, 3)
        """
        print(f"\n[컬러 맵 추출]")
        print(f"  - 방법: {method}")
        print(f"  - Depth 크기: {depth_map.shape}")
        
        H, W = depth_map.shape
        
        if method == 'center_view':
            # 중앙 시점 사용 (가장 간단)
            color_map = self._extract_from_center_view(
                sub_apertures, (H, W)
            )
        
        elif method == 'multiview_fusion':
            # 다중 시점 융합 (더 정확)
            color_map = self._multiview_color_fusion(
                sub_apertures, depth_map
            )
        
        else:
            color_map = self._extract_from_center_view(
                sub_apertures, (H, W)
            )
        
        print(f"  ✓ 컬러 맵 생성: {color_map.shape}")
        
        return color_map
    
    def _extract_from_center_view(self,
                                  sub_apertures: np.ndarray,
                                  target_size: Tuple[int, int]) -> np.ndarray:
        """
        중앙 시점에서 컬러 추출
        """
        num_u, num_v = sub_apertures.shape[:2]
        center_u, center_v = num_u // 2, num_v // 2
        
        # 중앙 시점
        center_view = sub_apertures[center_u, center_v]
        
        # 목표 크기로 업스케일
        H, W = target_size
        color_map = cv2.resize(center_view, (W, H), interpolation=cv2.INTER_CUBIC)
        
        return color_map
    
    def _multiview_color_fusion(self,
                               sub_apertures: np.ndarray,
                               depth_map: np.ndarray) -> np.ndarray:
        """
        다중 시점 컬러 융합 (depth-guided)
        """
        num_u, num_v = sub_apertures.shape[:2]
        H, W = depth_map.shape
        
        # 누적 변수
        color_sum = np.zeros((H, W, 3), dtype=np.float32)
        weight_sum = np.zeros((H, W), dtype=np.float32)
        
        center_u, center_v = num_u // 2, num_v // 2
        
        # 각 시점 융합
        for u in range(num_u):
            for v in range(num_v):
                # 업스케일
                img_up = cv2.resize(
                    sub_apertures[u, v],
                    (W, H),
                    interpolation=cv2.INTER_CUBIC
                )
                
                # 가중치 (중앙에 가까울수록)
                dist = np.sqrt((u - center_u)**2 + (v - center_v)**2)
                weight = np.exp(-dist**2 / (2 * 2.0**2))
                
                # 누적
                color_sum += img_up.astype(np.float32) * weight
                weight_sum += weight
        
        # 평균
        color_map = color_sum / (weight_sum[:, :, np.newaxis] + 1e-6)
        color_map = np.clip(color_map, 0, 255).astype(np.uint8)
        
        return color_map
    
    def create_point_cloud(self,
                          depth_map: np.ndarray,
                          color_map: np.ndarray,
                          output_path: str,
                          scale: float = 1.0):
        """
        3D 포인트 클라우드 생성 및 저장
        
        Parameters:
        -----------
        depth_map : np.ndarray
            깊이 맵 (H, W)
        color_map : np.ndarray
            컬러 맵 (H, W, 3)
        output_path : str
            출력 경로 (.ply)
        scale : float
            깊이 스케일 조정
        """
        print(f"\n[3D 포인트 클라우드 생성]")
        
        H, W = depth_map.shape
        
        # 3D 좌표 계산
        points = []
        colors = []
        
        for y in range(H):
            for x in range(W):
                depth = depth_map[y, x] * scale
                
                if depth > 0:  # 유효한 깊이만
                    # 3D 좌표 (카메라 좌표계)
                    X = (x - W / 2) * depth / self.params['focal_length']
                    Y = (y - H / 2) * depth / self.params['focal_length']
                    Z = depth
                    
                    points.append([X, Y, Z])
                    
                    # 컬러 (RGB)
                    r, g, b = color_map[y, x]
                    colors.append([r, g, b])
        
        points = np.array(points, dtype=np.float32)
        colors = np.array(colors, dtype=np.uint8)
        
        print(f"  - 포인트 수: {len(points)}")
        
        # PLY 파일 저장
        self._write_ply(output_path, points, colors)
        
        print(f"  ✓ 저장 완료: {output_path}")
        
        return points, colors
    
    def _write_ply(self,
                  filename: str,
                  points: np.ndarray,
                  colors: np.ndarray):
        """
        PLY 파일 작성 (ASCII 형식)
        
        Parameters:
        -----------
        filename : str
            파일명
        points : np.ndarray
            3D 좌표 (N, 3)
        colors : np.ndarray
            RGB 컬러 (N, 3)
        """
        with open(filename, 'w') as f:
            # 헤더
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            # 데이터
            for point, color in zip(points, colors):
                f.write(f"{point[0]} {point[1]} {point[2]} "
                       f"{color[0]} {color[1]} {color[2]}\n")
    
    def create_texture_map(self,
                          color_map: np.ndarray,
                          output_path: str):
        """
        텍스처 맵 저장
        
        Parameters:
        -----------
        color_map : np.ndarray
            컬러 맵
        output_path : str
            출력 경로
        """
        cv2.imwrite(
            output_path,
            cv2.cvtColor(color_map, cv2.COLOR_RGB2BGR)
        )
        print(f"  ✓ 텍스처 맵 저장: {output_path}")
    
    def visualize_depth_color_overlay(self,
                                     depth_map: np.ndarray,
                                     color_map: np.ndarray,
                                     output_path: Optional[str] = None) -> np.ndarray:
        """
        Depth와 Color를 오버레이한 시각화
        
        Parameters:
        -----------
        depth_map : np.ndarray
            깊이 맵
        color_map : np.ndarray
            컬러 맵
        output_path : Optional[str]
            저장 경로
        
        Returns:
        --------
        overlay : np.ndarray
            오버레이 이미지
        """
        # Depth를 컬러맵으로 변환
        depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-6)
        depth_colored = cv2.applyColorMap(
            (depth_norm * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
        
        # 블렌딩
        alpha = 0.5
        overlay = cv2.addWeighted(color_map, alpha, depth_colored, 1 - alpha, 0)
        
        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        
        return overlay


def export_all_outputs(depth_map: np.ndarray,
                      color_map: np.ndarray,
                      output_dir: str,
                      camera_params: Optional[Dict] = None):
    """
    모든 출력 생성 및 저장
    
    Parameters:
    -----------
    depth_map : np.ndarray
        깊이 맵
    color_map : np.ndarray
        컬러 맵
    output_dir : str
        출력 디렉토리
    camera_params : Optional[Dict]
        카메라 파라미터
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    mapper = ColorMapper(camera_params)
    
    # 1. 컬러 맵 저장
    mapper.create_texture_map(
        color_map,
        os.path.join(output_dir, 'color_map.png')
    )
    
    # 2. 깊이 맵 저장
    depth_vis = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-6)
    depth_vis = (depth_vis * 255).astype(np.uint8)
    cv2.imwrite(
        os.path.join(output_dir, 'depth_map.png'),
        depth_vis
    )
    
    # 3. 오버레이
    overlay = mapper.visualize_depth_color_overlay(
        depth_map,
        color_map,
        os.path.join(output_dir, 'depth_color_overlay.png')
    )
    
    # 4. 포인트 클라우드
    mapper.create_point_cloud(
        depth_map,
        color_map,
        os.path.join(output_dir, 'point_cloud.ply'),
        scale=1.0
    )
    
    print(f"\n✓ 모든 출력 저장 완료: {output_dir}")


if __name__ == "__main__":
    # 테스트
    print("=" * 60)
    print("Color Mapping Module Test")
    print("=" * 60)
    
    # 가상 데이터
    sub_apertures = np.random.rand(11, 11, 16, 22, 3) * 255
    sub_apertures = sub_apertures.astype(np.uint8)
    
    depth_map = np.random.rand(280, 352) * 50 + 50
    
    # Mapper 생성
    mapper = ColorMapper()
    
    # 테스트 1: 컬러 맵 추출
    print(f"\n{'='*60}")
    print("테스트 1: 컬러 맵 추출")
    print(f"{'='*60}")
    
    color_map = mapper.extract_color_map(
        sub_apertures,
        depth_map,
        method='center_view'
    )
    
    print(f"컬러 맵: {color_map.shape}")
    
    # 테스트 2: 포인트 클라우드
    print(f"\n{'='*60}")
    print("테스트 2: 포인트 클라우드 생성")
    print(f"{'='*60}")
    
    points, colors = mapper.create_point_cloud(
        depth_map,
        color_map,
        '/home/claude/test_point_cloud.ply'
    )
    
    print(f"포인트: {points.shape}")
    print(f"컬러: {colors.shape}")
    
    # 테스트 3: 전체 출력
    print(f"\n{'='*60}")
    print("테스트 3: 전체 출력 생성")
    print(f"{'='*60}")
    
    export_all_outputs(
        depth_map,
        color_map,
        '/home/claude/test_color_output'
    )
    
    print(f"\n{'='*60}")
    print("테스트 완료!")
    print(f"{'='*60}")
