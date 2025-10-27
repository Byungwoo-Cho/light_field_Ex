"""
Disparity Estimation from EPI Module
EPI의 선 기울기 분석을 통한 Disparity 추정
"""

import numpy as np
import cv2
from scipy import ndimage
from typing import Tuple, Dict
import matplotlib.pyplot as plt
import os


class EPIDisparityEstimator:
    """
    EPI로부터 Disparity 추정
    
    방법론:
    1. Structure Tensor 기반: EPI의 국소 방향 구조 분석
    2. Line Fitting 기반: EPI에서 직선 검출 및 기울기 계산
    
    EPI에서 선의 기울기 = disparity
    - 거리 먼 물체: 작은 기울기 (거의 수직)
    - 거리 가까운 물체: 큰 기울기 (대각선)
    """
    
    def __init__(self, epis: Dict[str, np.ndarray], 
                 disparity_range: Tuple[float, float] = (-2, 2)):
        """
        Parameters:
        -----------
        epis : Dict
            'horizontal'과 'vertical' EPI 배열
        disparity_range : Tuple[float, float]
            Disparity 범위 (min, max)
        """
        self.epis = epis
        self.h_epis = epis['horizontal']  # Shape: (h, u, w, 3)
        self.v_epis = epis['vertical']    # Shape: (w, v, h, 3)
        
        self.disparity_range = disparity_range
        
        # EPI 크기 정보
        self.n_h_epis, self.u_max, self.w, _ = self.h_epis.shape
        self.n_v_epis, self.v_max, self.h, _ = self.v_epis.shape
        
        print(f"[EPIDisparityEstimator] 초기화 완료")
        print(f"  - 수평 EPI: {self.n_h_epis}개, 크기 ({self.u_max}×{self.w})")
        print(f"  - 수직 EPI: {self.n_v_epis}개, 크기 ({self.v_max}×{self.h})")
        print(f"  - Disparity 범위: {disparity_range}")
    
    def compute_structure_tensor(self, epi_gray: np.ndarray, 
                                 sigma: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Structure Tensor 계산
        
        국소 영역의 기울기 정보를 인코딩하는 2×2 행렬
        
        Parameters:
        -----------
        epi_gray : np.ndarray
            그레이스케일 EPI (angular_dim, spatial_dim)
        sigma : float
            가우시안 스무딩 파라미터
        
        Returns:
        --------
        J11, J12, J22 : np.ndarray
            Structure Tensor 요소들
        """
        # 그래디언트 계산 (Sobel)
        dy = cv2.Sobel(epi_gray, cv2.CV_64F, 0, 1, ksize=3)  # 각도 방향
        dx = cv2.Sobel(epi_gray, cv2.CV_64F, 1, 0, ksize=3)  # 공간 방향
        
        # Structure Tensor 요소들
        J11 = ndimage.gaussian_filter(dy * dy, sigma)
        J12 = ndimage.gaussian_filter(dy * dx, sigma)
        J22 = ndimage.gaussian_filter(dx * dx, sigma)
        
        return J11, J12, J22
    
    def estimate_orientation_from_structure_tensor(self, J11: np.ndarray, 
                                                    J12: np.ndarray, 
                                                    J22: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Structure Tensor로부터 방향 및 신뢰도 추정
        
        Parameters:
        -----------
        J11, J12, J22 : np.ndarray
            Structure Tensor 요소들
        
        Returns:
        --------
        orientation : np.ndarray
            각 픽셀의 방향 (라디안)
        confidence : np.ndarray
            신뢰도 (0~1)
        """
        # 고유값 계산 (2×2 행렬의 고유값)
        trace = J11 + J22
        det = J11 * J22 - J12 * J12
        
        lambda1 = (trace + np.sqrt(trace**2 - 4*det + 1e-10)) / 2
        lambda2 = (trace - np.sqrt(trace**2 - 4*det + 1e-10)) / 2
        
        # 방향 추정 (주 고유벡터의 방향)
        orientation = 0.5 * np.arctan2(2 * J12, J11 - J22)
        
        # 신뢰도: 고유값의 비율 (이방성)
        confidence = (lambda1 - lambda2) / (lambda1 + lambda2 + 1e-10)
        confidence = np.clip(confidence, 0, 1)
        
        return orientation, confidence
    
    def orientation_to_disparity(self, orientation: np.ndarray) -> np.ndarray:
        """
        방향(각도)을 disparity로 변환
        
        EPI에서:
        - 수직선 (θ=0) → disparity=0 (무한대 거리)
        - 기울어진 선 → disparity ≠ 0 (유한 거리)
        
        Parameters:
        -----------
        orientation : np.ndarray
            방향 (라디안)
        
        Returns:
        --------
        disparity : np.ndarray
            Disparity 맵
        """
        # tan(θ) = disparity / baseline
        # 여기서는 단순화: disparity ≈ tan(θ) * scale_factor
        
        # 수직에서의 편차를 disparity로 변환
        # orientation: -π/2 ~ π/2
        # disparity: 기울기에 비례
        
        disparity = np.tan(orientation)
        
        # Disparity 범위 제한
        disparity = np.clip(disparity, 
                          self.disparity_range[0], 
                          self.disparity_range[1])
        
        return disparity
    
    def estimate_disparity_from_horizontal_epis(self, 
                                                sigma: float = 1.5,
                                                confidence_threshold: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
        """
        수평 EPI로부터 Disparity 맵 추정
        
        Parameters:
        -----------
        sigma : float
            Structure Tensor 스무딩 파라미터
        confidence_threshold : float
            신뢰도 임계값
        
        Returns:
        --------
        disparity_map : np.ndarray
            Disparity 맵 (h, w)
        confidence_map : np.ndarray
            신뢰도 맵 (h, w)
        """
        print(f"\n[수평 EPI로부터 Disparity 추정]")
        print(f"  - 처리 EPI 수: {self.n_h_epis}")
        
        disparity_map = np.zeros((self.h, self.w))
        confidence_map = np.zeros((self.h, self.w))
        
        # 각 y 위치(수평 EPI)에 대해
        for y in range(self.n_h_epis):
            epi = self.h_epis[y]  # (u, w, 3)
            
            # 그레이스케일 변환
            if epi.shape[-1] == 3:
                epi_gray = cv2.cvtColor(epi.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
            else:
                epi_gray = epi.astype(np.float64)
            
            # Structure Tensor 계산
            J11, J12, J22 = self.compute_structure_tensor(epi_gray, sigma)
            
            # 방향 및 신뢰도 추정
            orientation, confidence = self.estimate_orientation_from_structure_tensor(J11, J12, J22)
            
            # Disparity 변환
            disparity = self.orientation_to_disparity(orientation)
            
            # 중심 행의 결과를 사용 (u 방향 중심)
            center_u = self.u_max // 2
            disparity_map[y, :] = disparity[center_u, :]
            confidence_map[y, :] = confidence[center_u, :]
            
            if (y + 1) % 5 == 0:
                print(f"  - 진행: {y+1}/{self.n_h_epis}")
        
        print(f"  - 추정 완료")
        
        # 신뢰도 기반 필터링
        low_confidence = confidence_map < confidence_threshold
        disparity_map[low_confidence] = 0
        
        return disparity_map, confidence_map
    
    def estimate_disparity_from_vertical_epis(self, 
                                              sigma: float = 1.5,
                                              confidence_threshold: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
        """
        수직 EPI로부터 Disparity 맵 추정
        
        Returns:
        --------
        disparity_map : np.ndarray
            Disparity 맵 (h, w)
        confidence_map : np.ndarray
            신뢰도 맵 (h, w)
        """
        print(f"\n[수직 EPI로부터 Disparity 추정]")
        print(f"  - 처리 EPI 수: {self.n_v_epis}")
        
        disparity_map = np.zeros((self.h, self.w))
        confidence_map = np.zeros((self.h, self.w))
        
        # 각 x 위치(수직 EPI)에 대해
        for x in range(self.n_v_epis):
            epi = self.v_epis[x]  # (v, h, 3)
            
            # 그레이스케일 변환
            if epi.shape[-1] == 3:
                epi_gray = cv2.cvtColor(epi.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
            else:
                epi_gray = epi.astype(np.float64)
            
            # Structure Tensor 계산
            J11, J12, J22 = self.compute_structure_tensor(epi_gray, sigma)
            
            # 방향 및 신뢰도 추정
            orientation, confidence = self.estimate_orientation_from_structure_tensor(J11, J12, J22)
            
            # Disparity 변환
            disparity = self.orientation_to_disparity(orientation)
            
            # 중심 열의 결과를 사용 (v 방향 중심)
            center_v = self.v_max // 2
            disparity_map[:, x] = disparity[center_v, :]
            confidence_map[:, x] = confidence[center_v, :]
            
            if (x + 1) % 5 == 0:
                print(f"  - 진행: {x+1}/{self.n_v_epis}")
        
        print(f"  - 추정 완료")
        
        # 신뢰도 기반 필터링
        low_confidence = confidence_map < confidence_threshold
        disparity_map[low_confidence] = 0
        
        return disparity_map, confidence_map
    
    def estimate_disparity_map(self, 
                              method: str = 'horizontal',
                              sigma: float = 1.5,
                              confidence_threshold: float = 0.3) -> Dict[str, np.ndarray]:
        """
        전체 Disparity 맵 추정
        
        Parameters:
        -----------
        method : str
            'horizontal', 'vertical', 또는 'both' (융합)
        sigma : float
            Structure Tensor 스무딩
        confidence_threshold : float
            신뢰도 임계값
        
        Returns:
        --------
        result : Dict
            'disparity': Disparity 맵
            'confidence': 신뢰도 맵
        """
        print(f"\n{'='*50}")
        print(f"Disparity 맵 추정 시작 (method: {method})")
        print(f"{'='*50}")
        
        if method == 'horizontal':
            disparity, confidence = self.estimate_disparity_from_horizontal_epis(
                sigma, confidence_threshold
            )
        elif method == 'vertical':
            disparity, confidence = self.estimate_disparity_from_vertical_epis(
                sigma, confidence_threshold
            )
        elif method == 'both':
            # 수평과 수직 결과 융합
            disp_h, conf_h = self.estimate_disparity_from_horizontal_epis(
                sigma, confidence_threshold
            )
            disp_v, conf_v = self.estimate_disparity_from_vertical_epis(
                sigma, confidence_threshold
            )
            
            # 가중 평균 (신뢰도 기반)
            total_conf = conf_h + conf_v + 1e-10
            disparity = (disp_h * conf_h + disp_v * conf_v) / total_conf
            confidence = (conf_h + conf_v) / 2
        else:
            raise ValueError(f"Unknown method: {method}")
        
        print(f"\n{'='*50}")
        print(f"Disparity 맵 추정 완료")
        print(f"  - Disparity 범위: [{disparity.min():.2f}, {disparity.max():.2f}]")
        print(f"  - 평균 신뢰도: {confidence.mean():.3f}")
        print(f"{'='*50}")
        
        return {
            'disparity': disparity,
            'confidence': confidence
        }
    
    def visualize_disparity(self, result: Dict[str, np.ndarray], 
                          save_path: str = None):
        """
        Disparity 맵 시각화
        """
        disparity = result['disparity']
        confidence = result['confidence']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Disparity 맵
        im1 = axes[0].imshow(disparity, cmap='jet')
        axes[0].set_title('Disparity Map')
        axes[0].axis('off')
        plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        
        # 신뢰도 맵
        im2 = axes[1].imshow(confidence, cmap='gray', vmin=0, vmax=1)
        axes[1].set_title('Confidence Map')
        axes[1].axis('off')
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        
        # 마스크된 Disparity
        masked_disparity = disparity.copy()
        masked_disparity[confidence < 0.3] = np.nan
        im3 = axes[2].imshow(masked_disparity, cmap='jet')
        axes[2].set_title('Disparity (High Confidence)')
        axes[2].axis('off')
        plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\nDisparity 시각화 저장: {save_path}")
        
        plt.close()


if __name__ == "__main__":
    print("EPI Disparity Estimator 모듈 로드 완료")
    print("EPI로부터 Disparity를 추정합니다.")
