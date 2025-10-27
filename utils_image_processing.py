"""
Image Warping and Interpolation Utilities
이미지 워핑, 보간, 업스케일링 등의 유틸리티 함수 모음

개발: Dr. Angle (SW Developer)
"""

import numpy as np
import cv2
from scipy import ndimage
from typing import Tuple, Optional


class ImageWarper:
    """
    이미지 워핑 관련 함수들
    """
    
    @staticmethod
    def warp_by_disparity(image: np.ndarray,
                          disparity_x: float,
                          disparity_y: float,
                          mode: str = 'bilinear') -> np.ndarray:
        """
        Disparity 값에 따라 이미지를 워핑
        
        Parameters:
        -----------
        image : np.ndarray
            입력 이미지 (H, W, C)
        disparity_x : float
            수평 방향 disparity (픽셀 단위)
        disparity_y : float
            수직 방향 disparity (픽셀 단위)
        mode : str
            보간 방법 ('bilinear', 'bicubic')
        
        Returns:
        --------
        warped : np.ndarray
            워핑된 이미지
        """
        h, w = image.shape[:2]
        
        # 메시 그리드 생성
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        
        # Disparity 적용
        x_new = x + disparity_x
        y_new = y + disparity_y
        
        # 보간 방법 선택
        if mode == 'bilinear':
            order = 1
        elif mode == 'bicubic':
            order = 3
        else:
            order = 1
        
        # 채널별로 워핑 (컬러 이미지 처리)
        if len(image.shape) == 3:
            warped = np.zeros_like(image)
            for c in range(image.shape[2]):
                warped[:, :, c] = ndimage.map_coordinates(
                    image[:, :, c],
                    [y_new, x_new],
                    order=order,
                    mode='constant',
                    cval=0
                )
        else:
            warped = ndimage.map_coordinates(
                image,
                [y_new, x_new],
                order=order,
                mode='constant',
                cval=0
            )
        
        return warped
    
    @staticmethod
    def warp_by_depth(image: np.ndarray,
                      depth: np.ndarray,
                      baseline: Tuple[float, float],
                      focal_length: float = 50.0,
                      target_depth: Optional[float] = None) -> np.ndarray:
        """
        Depth 정보를 이용한 이미지 워핑
        
        Parameters:
        -----------
        image : np.ndarray
            입력 이미지
        depth : np.ndarray
            깊이 맵 (같은 크기 또는 업스케일 필요)
        baseline : Tuple[float, float]
            카메라 baseline (dx, dy)
        focal_length : float
            초점 거리
        target_depth : Optional[float]
            목표 깊이 (None이면 depth 맵 사용)
        
        Returns:
        --------
        warped : np.ndarray
            워핑된 이미지
        """
        h, w = image.shape[:2]
        
        # Depth를 이미지 크기로 맞추기
        if depth.shape[:2] != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # Disparity 계산: disparity = baseline * f / depth
        dx, dy = baseline
        
        if target_depth is not None:
            # 특정 깊이로 워핑 (재초점용)
            disparity_x = dx * focal_length / target_depth - dx * focal_length / depth
            disparity_y = dy * focal_length / target_depth - dy * focal_length / depth
        else:
            # Depth에 따른 일반 워핑
            disparity_x = dx * focal_length / (depth + 1e-6)
            disparity_y = dy * focal_length / (depth + 1e-6)
        
        # 메시 그리드
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        x_new = x + disparity_x
        y_new = y + disparity_y
        
        # 워핑
        if len(image.shape) == 3:
            warped = np.zeros_like(image)
            for c in range(image.shape[2]):
                warped[:, :, c] = ndimage.map_coordinates(
                    image[:, :, c],
                    [y_new, x_new],
                    order=1,
                    mode='constant',
                    cval=0
                )
        else:
            warped = ndimage.map_coordinates(
                image,
                [y_new, x_new],
                order=1,
                mode='constant',
                cval=0
            )
        
        return warped
    
    @staticmethod
    def create_visibility_mask(image: np.ndarray,
                               threshold: float = 1.0) -> np.ndarray:
        """
        워핑된 이미지에서 유효한 영역 마스크 생성
        
        Parameters:
        -----------
        image : np.ndarray
            이미지
        threshold : float
            유효 픽셀 판단 임계값
        
        Returns:
        --------
        mask : np.ndarray
            유효 영역 마스크 (0 또는 1)
        """
        if len(image.shape) == 3:
            # 컬러 이미지: 모든 채널의 합
            valid = np.sum(image, axis=2) > threshold
        else:
            # 그레이스케일
            valid = image > threshold
        
        return valid.astype(np.float32)


class ImageUpscaler:
    """
    이미지 업스케일링 관련 함수들
    """
    
    @staticmethod
    def bicubic_upscale(image: np.ndarray,
                        target_size: Tuple[int, int]) -> np.ndarray:
        """
        Bicubic 보간 업스케일
        
        Parameters:
        -----------
        image : np.ndarray
            입력 이미지
        target_size : Tuple[int, int]
            목표 크기 (width, height)
        
        Returns:
        --------
        upscaled : np.ndarray
            업스케일된 이미지
        """
        return cv2.resize(image, target_size, interpolation=cv2.INTER_CUBIC)
    
    @staticmethod
    def bilateral_upscale(image: np.ndarray,
                         target_size: Tuple[int, int],
                         d: int = 9,
                         sigma_color: float = 75,
                         sigma_space: float = 75) -> np.ndarray:
        """
        Bilateral 필터를 이용한 엣지 보존 업스케일
        
        Parameters:
        -----------
        image : np.ndarray
            입력 이미지
        target_size : Tuple[int, int]
            목표 크기
        d, sigma_color, sigma_space : 
            Bilateral 필터 파라미터
        
        Returns:
        --------
        upscaled : np.ndarray
            업스케일된 이미지
        """
        # 먼저 단순 업스케일
        upscaled = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
        
        # Bilateral 필터 적용 (엣지 보존)
        if len(upscaled.shape) == 3:
            filtered = cv2.bilateralFilter(upscaled, d, sigma_color, sigma_space)
        else:
            filtered = cv2.bilateralFilter(
                upscaled.astype(np.float32), d, sigma_color, sigma_space
            )
        
        return filtered
    
    @staticmethod
    def guided_upscale(image: np.ndarray,
                       guide: np.ndarray,
                       target_size: Tuple[int, int],
                       radius: int = 8,
                       eps: float = 0.01) -> np.ndarray:
        """
        Guided filter를 이용한 업스케일
        가이드 이미지(예: 고해상도 컬러)를 참고하여 업스케일
        
        Parameters:
        -----------
        image : np.ndarray
            업스케일할 이미지 (저해상도)
        guide : np.ndarray
            가이드 이미지 (고해상도)
        target_size : Tuple[int, int]
            목표 크기
        radius, eps :
            Guided filter 파라미터
        
        Returns:
        --------
        upscaled : np.ndarray
            업스케일된 이미지
        """
        # Guide를 목표 크기로 맞춤
        if guide.shape[:2] != target_size[::-1]:
            guide = cv2.resize(guide, target_size, interpolation=cv2.INTER_LINEAR)
        
        # 이미지를 목표 크기로 초기 업스케일
        image_up = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
        
        # Guided filter 적용
        if len(guide.shape) == 3:
            guide_gray = cv2.cvtColor(guide, cv2.COLOR_RGB2GRAY)
        else:
            guide_gray = guide
        
        filtered = cv2.ximgproc.guidedFilter(
            guide_gray.astype(np.float32),
            image_up.astype(np.float32),
            radius,
            eps
        )
        
        return filtered


class ViewInterpolator:
    """
    시점 보간 함수들
    """
    
    @staticmethod
    def bilinear_view_interpolation(views: np.ndarray,
                                     target_position: Tuple[float, float]) -> np.ndarray:
        """
        4개의 인접 시점을 bilinear 보간
        
        Parameters:
        -----------
        views : np.ndarray
            시점 배열 (u, v, h, w, c)
        target_position : Tuple[float, float]
            목표 위치 (u_target, v_target), 소수점 가능
        
        Returns:
        --------
        interpolated : np.ndarray
            보간된 시점 이미지
        """
        u_target, v_target = target_position
        num_u, num_v = views.shape[:2]
        
        # 인접 정수 좌표
        u0 = int(np.floor(u_target))
        u1 = min(u0 + 1, num_u - 1)
        v0 = int(np.floor(v_target))
        v1 = min(v0 + 1, num_v - 1)
        
        # 가중치
        wu = u_target - u0
        wv = v_target - v0
        
        # Bilinear 보간
        interpolated = (
            (1 - wu) * (1 - wv) * views[u0, v0] +
            wu * (1 - wv) * views[u1, v0] +
            (1 - wu) * wv * views[u0, v1] +
            wu * wv * views[u1, v1]
        )
        
        return interpolated
    
    @staticmethod
    def depth_guided_view_interpolation(views: np.ndarray,
                                        depths: np.ndarray,
                                        source_pos: Tuple[int, int],
                                        target_pos: Tuple[float, float],
                                        focal_length: float = 50.0) -> np.ndarray:
        """
        Depth 정보를 이용한 시점 보간
        
        Parameters:
        -----------
        views : np.ndarray
            시점 배열
        depths : np.ndarray
            각 시점의 깊이 맵
        source_pos : Tuple[int, int]
            소스 시점 위치
        target_pos : Tuple[float, float]
            목표 시점 위치
        focal_length : float
            초점 거리
        
        Returns:
        --------
        interpolated : np.ndarray
            보간된 시점 이미지
        """
        u_src, v_src = source_pos
        u_tgt, v_tgt = target_pos
        
        # Baseline 계산
        baseline_u = u_tgt - u_src
        baseline_v = v_tgt - v_src
        
        # Depth로 워핑
        source_view = views[u_src, v_src]
        source_depth = depths[u_src, v_src]
        
        warped = ImageWarper.warp_by_depth(
            source_view,
            source_depth,
            baseline=(baseline_u, baseline_v),
            focal_length=focal_length
        )
        
        return warped


def gaussian_kernel_2d(size: int, sigma: float) -> np.ndarray:
    """
    2D 가우시안 커널 생성
    
    Parameters:
    -----------
    size : int
        커널 크기 (홀수)
    sigma : float
        표준편차
    
    Returns:
    --------
    kernel : np.ndarray
        정규화된 가우시안 커널
    """
    center = size // 2
    x, y = np.meshgrid(np.arange(size), np.arange(size))
    kernel = np.exp(-((x - center)**2 + (y - center)**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel


def compute_weight_map(image: np.ndarray,
                       method: str = 'gradient') -> np.ndarray:
    """
    이미지 품질/신뢰도 가중치 맵 계산
    
    Parameters:
    -----------
    image : np.ndarray
        입력 이미지
    method : str
        가중치 계산 방법 ('gradient', 'variance', 'laplacian')
    
    Returns:
    --------
    weight : np.ndarray
        가중치 맵 (0~1)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    if method == 'gradient':
        # 그래디언트 크기
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        weight = np.sqrt(gx**2 + gy**2)
    
    elif method == 'variance':
        # 로컬 분산
        kernel_size = 5
        mean = cv2.blur(gray, (kernel_size, kernel_size))
        mean_sq = cv2.blur(gray**2, (kernel_size, kernel_size))
        weight = mean_sq - mean**2
    
    elif method == 'laplacian':
        # Laplacian (선명도)
        weight = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    
    else:
        weight = np.ones_like(gray)
    
    # 정규화
    if weight.max() > 0:
        weight = weight / weight.max()
    
    return weight


# 편의 함수들
def upscale_to_target(image: np.ndarray,
                      target_size: Tuple[int, int],
                      method: str = 'bicubic') -> np.ndarray:
    """
    편의 업스케일 함수
    """
    upscaler = ImageUpscaler()
    
    if method == 'bicubic':
        return upscaler.bicubic_upscale(image, target_size)
    elif method == 'bilateral':
        return upscaler.bilateral_upscale(image, target_size)
    else:
        return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)


def warp_with_disparity(image: np.ndarray,
                        disp_x: float,
                        disp_y: float) -> np.ndarray:
    """
    편의 워핑 함수
    """
    return ImageWarper.warp_by_disparity(image, disp_x, disp_y)


if __name__ == "__main__":
    # 테스트 코드
    print("Image Warping & Interpolation Utilities")
    print("- ImageWarper: 이미지 워핑 기능")
    print("- ImageUpscaler: 고급 업스케일링")
    print("- ViewInterpolator: 시점 보간")
    
    # 간단한 테스트
    test_img = np.random.rand(16, 22, 3) * 255
    test_img = test_img.astype(np.uint8)
    
    # 업스케일 테스트
    upscaled = upscale_to_target(test_img, (220, 160), method='bicubic')
    print(f"\n테스트: 16×22 → 220×160 업스케일 완료")
    print(f"  입력 shape: {test_img.shape}")
    print(f"  출력 shape: {upscaled.shape}")
