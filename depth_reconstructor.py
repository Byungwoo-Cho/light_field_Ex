"""
Depth Map Reconstruction Module
Disparity로부터 실제 깊이(Depth) 계산
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import Dict, Tuple
import os


class DepthReconstructor:
    """
    Disparity로부터 실제 깊이 맵 계산
    
    삼각측량 원리:
    depth = (baseline × focal_length) / disparity
    
    여기서:
    - baseline: 서브애퍼처 간 거리
    - focal_length: 카메라의 초점거리
    - disparity: 두 시점 간 픽셀 변위
    """
    
    def __init__(self, camera_params: Dict = None):
        """
        Parameters:
        -----------
        camera_params : Dict
            카메라 파라미터 (실제 하드웨어 스펙)
            - 'focal_length': 주렌즈 초점거리 (mm)
            - 'mla_pitch': MLA 피치 (mm)
            - 'magnification': M = a/b
            - 'baseline': 센서 상의 baseline (mm)
            - 'min_depth': 최소 워킹 디스턴스 (mm)
            - 'max_depth': 최대 워킹 디스턴스 (mm)
            - 'baseline_pixels': sub-aperture 범위
        """
        if camera_params is None:
            # 기본 파라미터 (실제 하드웨어 스펙)
            camera_params = {
                'focal_length': 50.0,       # mm
                'mla_pitch': 0.45,          # mm
                'magnification': 3.323,     # M = a/b
                'baseline': 0.45,           # mm (= MLA pitch)
                'min_depth': 500.0,         # mm (0.5m)
                'max_depth': 20000.0,       # mm (20m)
                'baseline_pixels': 5.0,     # sub-aperture range
            }
        
        self.camera_params = camera_params
        self.focal_length = camera_params.get('focal_length', 50.0)
        self.mla_pitch = camera_params.get('mla_pitch', 0.45)
        self.magnification = camera_params.get('magnification', 3.323)
        self.baseline = camera_params.get('baseline', 0.45)
        self.min_depth = camera_params.get('min_depth', 500.0)
        self.max_depth = camera_params.get('max_depth', 20000.0)
        self.baseline_pixels = camera_params.get('baseline_pixels', 5.0)
        
        # Effective baseline 계산
        self.baseline_eff = self.baseline * self.baseline_pixels * self.magnification
        
        print(f"[DepthReconstructor - Hardware Calibrated] 초기화 완료")
        print(f"  - Main lens FL: {self.focal_length} mm")
        print(f"  - MLA pitch: {self.mla_pitch} mm")
        print(f"  - Magnification: {self.magnification:.3f}")
        print(f"  - Baseline (effective): {self.baseline_eff:.3f} mm")
        print(f"  - Working distance: {self.min_depth/1000:.1f}m ~ {self.max_depth/1000:.1f}m")
    
    def disparity_to_depth(self, disparity_map: np.ndarray, 
                          scale_factor: float = 1.0) -> np.ndarray:
        """
        Disparity를 깊이로 변환
        
        depth = (baseline × focal_length) / (disparity × pixel_size)
        
        Parameters:
        -----------
        disparity_map : np.ndarray
            Disparity 맵 (픽셀 단위)
        scale_factor : float
            스케일 조정 인자
        
        Returns:
        --------
        depth_map : np.ndarray
            깊이 맵 (mm 단위)
        """
        print(f"\n[Disparity → Depth 변환]")
        
        # 0 disparity 방지 (무한대 깊이)
        disparity_safe = disparity_map.copy()
        disparity_safe[np.abs(disparity_safe) < 1e-6] = 1e-6
        
        # 깊이 계산
        depth_map = (self.baseline * self.focal_length * scale_factor) / np.abs(disparity_safe)
        
        # 비현실적인 깊이값 제한 (0~10000mm)
        depth_map = np.clip(depth_map, 0, 10000)
        
        print(f"  - 깊이 범위: [{depth_map.min():.2f}, {depth_map.max():.2f}] mm")
        print(f"  - 평균 깊이: {depth_map.mean():.2f} mm")
        
        return depth_map
    
    def refine_depth(self, depth_map: np.ndarray, 
                    confidence_map: np.ndarray = None,
                    bilateral_filter: bool = True,
                    confidence_threshold: float = 0.3) -> np.ndarray:
        """
        깊이 맵 정제
        
        Parameters:
        -----------
        depth_map : np.ndarray
            원본 깊이 맵
        confidence_map : np.ndarray
            신뢰도 맵 (optional)
        bilateral_filter : bool
            Bilateral 필터 적용 여부
        confidence_threshold : float
            신뢰도 임계값
        
        Returns:
        --------
        refined_depth : np.ndarray
            정제된 깊이 맵
        """
        print(f"\n[깊이 맵 정제]")
        
        refined_depth = depth_map.copy()
        
        # 1. 신뢰도 기반 마스킹
        if confidence_map is not None:
            mask = confidence_map < confidence_threshold
            refined_depth[mask] = 0
            print(f"  - 낮은 신뢰도 영역 마스킹: {mask.sum()} 픽셀")
        
        # 2. Bilateral 필터 (에지 보존하며 스무딩)
        if bilateral_filter:
            # 정규화 (0-255 범위)
            depth_norm = cv2.normalize(refined_depth, None, 0, 255, cv2.NORM_MINMAX)
            depth_norm = depth_norm.astype(np.uint8)
            
            # Bilateral 필터 적용
            depth_filtered = cv2.bilateralFilter(depth_norm, d=9, 
                                                 sigmaColor=75, sigmaSpace=75)
            
            # 원래 범위로 복원
            refined_depth = depth_filtered.astype(np.float32)
            refined_depth = refined_depth * (depth_map.max() / 255.0)
            
            print(f"  - Bilateral 필터 적용 완료")
        
        # 3. Hole filling (선택적)
        # 신뢰도가 낮은 영역을 주변값으로 채움
        if confidence_map is not None:
            mask = (confidence_map < confidence_threshold) & (refined_depth == 0)
            if mask.sum() > 0:
                # Inpainting으로 채우기
                mask_uint8 = mask.astype(np.uint8) * 255
                refined_depth_norm = cv2.normalize(refined_depth, None, 0, 255, 
                                                   cv2.NORM_MINMAX).astype(np.uint8)
                
                inpainted = cv2.inpaint(refined_depth_norm, mask_uint8, 
                                       inpaintRadius=3, flags=cv2.INPAINT_TELEA)
                
                refined_depth = inpainted.astype(np.float32)
                refined_depth = refined_depth * (depth_map.max() / 255.0)
                
                print(f"  - Hole filling 완료: {mask.sum()} 픽셀")
        
        print(f"  - 정제 완료")
        
        return refined_depth
    
    def reconstruct_depth_map(self, disparity_result: Dict[str, np.ndarray],
                             refine: bool = True,
                             scale_factor: float = 1.0) -> Dict[str, np.ndarray]:
        """
        전체 깊이 맵 재구성 파이프라인
        
        Parameters:
        -----------
        disparity_result : Dict
            'disparity'와 'confidence' 포함
        refine : bool
            정제 수행 여부
        scale_factor : float
            깊이 스케일 조정
        
        Returns:
        --------
        result : Dict
            'depth_raw': 원본 깊이 맵
            'depth_refined': 정제된 깊이 맵 (if refine=True)
            'confidence': 신뢰도 맵
        """
        print(f"\n{'='*50}")
        print(f"깊이 맵 재구성 시작")
        print(f"{'='*50}")
        
        disparity = disparity_result['disparity']
        confidence = disparity_result['confidence']
        
        # 1. Disparity → Depth 변환
        depth_raw = self.disparity_to_depth(disparity, scale_factor)
        
        result = {
            'depth_raw': depth_raw,
            'confidence': confidence
        }
        
        # 2. 정제 (선택적)
        if refine:
            depth_refined = self.refine_depth(depth_raw, confidence)
            result['depth_refined'] = depth_refined
        
        print(f"\n{'='*50}")
        print(f"깊이 맵 재구성 완료")
        print(f"{'='*50}")
        
        return result
    
    def visualize_depth(self, depth_result: Dict[str, np.ndarray],
                       save_path: str = None):
        """
        깊이 맵 시각화
        """
        depth_raw = depth_result['depth_raw']
        confidence = depth_result['confidence']
        
        has_refined = 'depth_refined' in depth_result
        
        if has_refined:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            axes = axes.flatten()
        else:
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 1. Raw Depth
        im1 = axes[0].imshow(depth_raw, cmap='jet')
        axes[0].set_title('Raw Depth Map (mm)')
        axes[0].axis('off')
        plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        
        # 2. Confidence
        im2 = axes[1].imshow(confidence, cmap='gray', vmin=0, vmax=1)
        axes[1].set_title('Confidence Map')
        axes[1].axis('off')
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        
        if has_refined:
            depth_refined = depth_result['depth_refined']
            
            # 3. Refined Depth
            im3 = axes[2].imshow(depth_refined, cmap='jet')
            axes[2].set_title('Refined Depth Map (mm)')
            axes[2].axis('off')
            plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
            
            # 4. Difference
            diff = np.abs(depth_refined - depth_raw)
            im4 = axes[3].imshow(diff, cmap='hot')
            axes[3].set_title('|Refined - Raw|')
            axes[3].axis('off')
            plt.colorbar(im4, ax=axes[3], fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n깊이 맵 시각화 저장: {save_path}")
        
        plt.close()
    
    def save_depth_map(self, depth_result: Dict[str, np.ndarray], 
                      output_dir: str):
        """
        깊이 맵 저장
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n[깊이 맵 저장]")
        print(f"  - 저장 경로: {output_dir}")
        
        # NumPy 포맷으로 저장
        np.save(os.path.join(output_dir, 'depth_raw.npy'), 
                depth_result['depth_raw'])
        
        if 'depth_refined' in depth_result:
            np.save(os.path.join(output_dir, 'depth_refined.npy'), 
                    depth_result['depth_refined'])
        
        np.save(os.path.join(output_dir, 'confidence.npy'), 
                depth_result['confidence'])
        
        # PNG로도 저장 (시각화용)
        depth_vis = cv2.normalize(depth_result['depth_raw'], None, 0, 255, 
                                 cv2.NORM_MINMAX).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        cv2.imwrite(os.path.join(output_dir, 'depth_raw.png'), depth_colored)
        
        if 'depth_refined' in depth_result:
            depth_refined_vis = cv2.normalize(depth_result['depth_refined'], None, 
                                             0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth_refined_colored = cv2.applyColorMap(depth_refined_vis, cv2.COLORMAP_JET)
            cv2.imwrite(os.path.join(output_dir, 'depth_refined.png'), 
                       depth_refined_colored)
        
        print(f"  - 저장 완료")
        
        # 시각화도 저장
        self.visualize_depth(depth_result, 
                           os.path.join(output_dir, 'depth_visualization.png'))


if __name__ == "__main__":
    print("Depth Reconstructor 모듈 로드 완료")
    print("Disparity로부터 깊이 맵을 재구성합니다.")
