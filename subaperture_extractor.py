"""
Sub-aperture Image Extraction Module
MLA 기반 Light Field 카메라에서 서브애퍼처 영상 추출
"""

import numpy as np
import cv2
from typing import Tuple, List
import matplotlib.pyplot as plt


class SubApertureExtractor:
    """
    분할된 요소영상(Elemental Images)으로부터 서브애퍼처 영상 추출
    
    원리:
    - 각 마이크로렌즈 아래의 픽셀들이 메인 렌즈의 서로 다른 서브애퍼처에 대응
    - 모든 마이크로렌즈에서 같은 상대 위치의 픽셀을 모으면 하나의 서브애퍼처 영상 생성
    """
    
    def __init__(self, crop_img: np.ndarray, centers: List[Tuple[int, int]], 
                 elem_size: Tuple[int, int] = (90, 80)):
        """
        Parameters:
        -----------
        crop_img : np.ndarray
            크롭된 Light Field 영상 (H, W, 3)
        centers : List[Tuple[int, int]]
            각 마이크로렌즈 중심점 좌표 리스트 [(x1, y1), (x2, y2), ...]
        elem_size : Tuple[int, int]
            요소영상 크기 (width, height) - default (90, 80)
        """
        self.crop_img = crop_img
        self.centers = centers
        self.elem_size = elem_size
        self.n_microlens = len(centers)
        
        # 격자 구조 파악 (30x20)
        self.grid_cols = 30
        self.grid_rows = 20
        
        print(f"[SubApertureExtractor] 초기화 완료")
        print(f"  - 마이크로렌즈 개수: {self.n_microlens}")
        print(f"  - 격자 구조: {self.grid_rows}×{self.grid_cols}")
        print(f"  - 요소영상 크기: {elem_size}")
    
    def extract_elemental_images(self) -> np.ndarray:
        """
        각 마이크로렌즈 영역에서 요소영상 추출
        
        Returns:
        --------
        elemental_images : np.ndarray
            Shape (N, H, W, 3) - N개의 요소영상
        """
        elem_w, elem_h = self.elem_size
        half_w, half_h = elem_w // 2, elem_h // 2
        
        elemental_images = []
        
        for cx, cy in self.centers:
            # 중심점 기준으로 요소영상 크롭
            y1 = max(0, cy - half_h)
            y2 = min(self.crop_img.shape[0], cy + half_h)
            x1 = max(0, cx - half_w)
            x2 = min(self.crop_img.shape[1], cx + half_w)
            
            elem_img = self.crop_img[y1:y2, x1:x2, :]
            
            # 크기 맞추기 (경계 처리)
            if elem_img.shape[0] != elem_h or elem_img.shape[1] != elem_w:
                elem_img = cv2.resize(elem_img, (elem_w, elem_h))
            
            elemental_images.append(elem_img)
        
        return np.array(elemental_images)
    
    def extract_subaperture_images(self, 
                                  subaperture_resolution: Tuple[int, int] = (80, 80),
                                  enable_upsampling: bool = True,
                                  target_spatial_res: Tuple[int, int] = (280, 352)) -> np.ndarray:
        """
        서브애퍼처 영상 추출 - Plenoptic 2.0 (Focused Plenoptic) 방식
        
        ⭐ 업그레이드: 고해상도 서브어퍼처 지원!
        - enable_upsampling=True: 각 서브어퍼처를 280×352로 업샘플링 (280배 증가!)
        - enable_upsampling=False: 기존 방식 유지 (18x24)
        
        Plenoptic 2.0 원리:
        - 각 마이크로렌즈는 장면의 작은 부분을 여러 각도에서 촬영
        - 요소영상의 각 픽셀 = 특정 각도(시점)에서 본 정보
        - 모든 요소영상의 같은 픽셀 위치 = 같은 시점에서 본 전체 장면
        
        추출 방법:
        - 각 요소영상(90×80)에서 같은 픽셀 위치(u, v)를 추출
        - 이 픽셀들을 24×18 격자로 배열
        - 결과: 각 서브애퍼처는 하나의 시점에서 본 장면
        - (선택적) 각 서브애퍼처를 고해상도로 업샘플링
        
        Parameters:
        -----------
        subaperture_resolution : Tuple[int, int]
            서브애퍼처 해상도 (u, v) - 각 요소영상 내에서 샘플링할 위치 개수
        enable_upsampling : bool
            업샘플링 활성화 여부 (기본값: True)
            - True: Plenoptic 1.0 스타일의 고해상도 서브어퍼처
            - False: 원본 Plenoptic 2.0 방식
        target_spatial_res : Tuple[int, int]
            업샘플링 목표 해상도 (height, width) - 기본값: (280, 352)
        
        Returns:
        --------
        sub_apertures : np.ndarray
            enable_upsampling=True:  Shape (u, v, target_h, target_w, 3)
            enable_upsampling=False: Shape (u, v, grid_rows, grid_cols, 3)
        """
        print(f"\n{'='*70}")
        print(f"[서브애퍼처 추출 시작]")
        print(f"{'='*70}")
        
        if enable_upsampling:
            print(f"  모드: ⭐ 고해상도 업샘플링 (Plenoptic 1.0 스타일)")
        else:
            print(f"  모드: 기본 Plenoptic 2.0")
        
        print(f"  - 서브애퍼처 그리드: {subaperture_resolution[0]}×{subaperture_resolution[1]}")
        
        u_max, v_max = subaperture_resolution
        elem_w, elem_h = self.elem_size
        
        # 서브애퍼처의 공간 해상도 = 마이크로렌즈 격자 크기
        spatial_h = self.grid_rows  # 18
        spatial_w = self.grid_cols  # 24
        
        print(f"  - 요소영상 크기: {elem_h}×{elem_w}")
        print(f"  - 원본 공간 해상도: {spatial_h}×{spatial_w} = {spatial_h*spatial_w}픽셀")
        
        if enable_upsampling:
            target_h, target_w = target_spatial_res
            print(f"  - 목표 공간 해상도: {target_h}×{target_w} = {target_h*target_w:,}픽셀")
            print(f"  - 해상도 증가율: {(target_h*target_w)/(spatial_h*spatial_w):.1f}배!")
        
        # 1단계: 원본 해상도로 추출
        print(f"\n[1단계] 원본 해상도 추출")
        sub_apertures_small = np.zeros((u_max, v_max, spatial_h, spatial_w, 3), dtype=np.uint8)
        
        # 요소영상 추출
        elemental_images = self.extract_elemental_images()
        
        print(f"  - 추출된 요소영상: {len(elemental_images)}개")
        print(f"  - 처리 중...")
        
        # 각 서브애퍼처 위치 (u, v)에 대해
        for u in range(u_max):
            for v in range(v_max):
                # 요소영상 내에서의 픽셀 위치 계산
                # 요소영상을 u_max × v_max 그리드로 나누어 샘플링
                pixel_x = int((u + 0.5) * elem_w / u_max)
                pixel_y = int((v + 0.5) * elem_h / v_max)
                
                # 모든 마이크로렌즈(요소영상)에서 해당 위치의 픽셀 수집
                for grid_y in range(spatial_h):
                    for grid_x in range(spatial_w):
                        idx = grid_y * self.grid_cols + grid_x
                        
                        if idx < len(elemental_images):
                            elem_img = elemental_images[idx]
                            
                            # 경계 체크 및 픽셀 추출
                            if pixel_y < elem_img.shape[0] and pixel_x < elem_img.shape[1]:
                                sub_apertures_small[u, v, grid_y, grid_x, :] = elem_img[pixel_y, pixel_x, :]
            
            if (u + 1) % 10 == 0:
                print(f"    진행: {u+1}/{u_max}")
        
        print(f"  - 1단계 완료!")
        
        # 2단계: 업샘플링 (선택적)
        if enable_upsampling:
            print(f"\n[2단계] 업샘플링 (Bicubic 보간)")
            target_h, target_w = target_spatial_res
            sub_apertures = np.zeros((u_max, v_max, target_h, target_w, 3), dtype=np.uint8)
            
            for u in range(u_max):
                for v in range(v_max):
                    small_img = sub_apertures_small[u, v]
                    # Bicubic 보간으로 고품질 확대
                    large_img = cv2.resize(small_img, (target_w, target_h), 
                                          interpolation=cv2.INTER_CUBIC)
                    sub_apertures[u, v] = large_img
                
                if (u + 1) % 10 == 0:
                    print(f"    진행: {u+1}/{u_max}")
            
            print(f"  - 2단계 완료!")
        else:
            sub_apertures = sub_apertures_small
        
        # 최종 결과
        print(f"\n{'='*70}")
        print(f"[추출 완료!]")
        print(f"{'='*70}")
        print(f"  - 서브애퍼처 개수: {u_max}×{v_max} = {u_max*v_max}개")
        print(f"  - 각 서브애퍼처 크기: {sub_apertures.shape[2]}×{sub_apertures.shape[3]} = {sub_apertures.shape[2]*sub_apertures.shape[3]:,}픽셀")
        print(f"  - 전체 메모리: {sub_apertures.nbytes / (1024*1024):.2f} MB")
        
        # 비어있는 서브애퍼처 확인
        non_zero_count = np.count_nonzero(sub_apertures.sum(axis=-1))
        total_pixels = u_max * v_max * sub_apertures.shape[2] * sub_apertures.shape[3]
        print(f"  - 유효 픽셀 비율: {non_zero_count/total_pixels*100:.1f}%")
        
        if enable_upsampling:
            print(f"\n  ⭐ Plenoptic 1.0 스타일 고품질 서브어퍼처!")
        
        return sub_apertures
    
    def visualize_subapertures(self, sub_apertures: np.ndarray, 
                              save_path: str = None, 
                              show_count: int = 9):
        """
        서브애퍼처 영상 시각화
        
        Parameters:
        -----------
        sub_apertures : np.ndarray
            서브애퍼처 배열 (u, v, h, w, 3)
        save_path : str
            저장 경로 (None이면 표시만)
        show_count : int
            표시할 영상 개수 (정사각형 배열)
        """
        u_max, v_max, h, w, _ = sub_apertures.shape
        
        # 통계 정보 출력
        print(f"\n[서브애퍼처 통계]")
        print(f"  - 최소값: {sub_apertures.min():.2f}")
        print(f"  - 최대값: {sub_apertures.max():.2f}")
        print(f"  - 평균값: {sub_apertures.mean():.2f}")
        print(f"  - 0이 아닌 픽셀 수: {np.count_nonzero(sub_apertures)}")
        
        # 중심 주변의 영상들 선택
        u_center, v_center = u_max // 2, v_max // 2
        grid_size = int(np.sqrt(show_count))
        half_size = grid_size // 2
        
        fig, axes = plt.subplots(grid_size, grid_size, figsize=(15, 15))
        fig.suptitle(f'Sub-aperture Images (Plenoptic 2.0)', fontsize=16)
        
        for i in range(grid_size):
            for j in range(grid_size):
                u_idx = u_center - half_size + i
                v_idx = v_center - half_size + j
                
                if 0 <= u_idx < u_max and 0 <= v_idx < v_max:
                    img = sub_apertures[u_idx, v_idx, :, :, :]
                    
                    # 통계
                    img_min, img_max, img_mean = img.min(), img.max(), img.mean()
                    
                    # 정규화 (0이 아닌 값이 있으면)
                    if img_max > 0:
                        img_display = np.clip(img, 0, 255).astype(np.uint8)
                    else:
                        img_display = np.zeros_like(img, dtype=np.uint8)
                    
                    axes[i, j].imshow(img_display)
                    axes[i, j].set_title(f'({u_idx},{v_idx})\nmin:{img_min:.0f} max:{img_max:.0f}', 
                                        fontsize=8)
                    axes[i, j].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n서브애퍼처 시각화 저장: {save_path}")
        
        plt.close()
    
    def debug_extraction(self, save_dir: str = 'debug_output'):
        """
        디버깅용: 추출 과정 검증
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"\n{'='*70}")
        print(f"디버깅 시작")
        print(f"{'='*70}")
        
        # 1. 입력 이미지 확인
        print(f"\n[1] 입력 이미지 확인")
        print(f"  - crop_img shape: {self.crop_img.shape}")
        print(f"  - crop_img dtype: {self.crop_img.dtype}")
        print(f"  - crop_img 범위: [{self.crop_img.min()}, {self.crop_img.max()}]")
        print(f"  - 0이 아닌 픽셀: {np.count_nonzero(self.crop_img)}")
        
        # 입력 이미지 저장
        cv2.imwrite(os.path.join(save_dir, '00_input_crop.png'), 
                   cv2.cvtColor(self.crop_img.astype(np.uint8), cv2.COLOR_RGB2BGR))
        
        # 2. 중심점 확인
        print(f"\n[2] 중심점 확인")
        print(f"  - 중심점 개수: {len(self.centers)}")
        print(f"  - 첫 5개 중심점: {self.centers[:5]}")
        
        # 중심점 시각화
        img_with_centers = self.crop_img.copy()
        for cx, cy in self.centers:
            cv2.circle(img_with_centers, (cx, cy), 3, (255, 0, 0), -1)
        cv2.imwrite(os.path.join(save_dir, '01_centers.png'),
                   cv2.cvtColor(img_with_centers.astype(np.uint8), cv2.COLOR_RGB2BGR))
        
        # 3. 요소영상 추출 확인
        print(f"\n[3] 요소영상 추출 확인")
        elemental_images = self.extract_elemental_images()
        print(f"  - 추출된 요소영상 개수: {len(elemental_images)}")
        
        if len(elemental_images) > 0:
            print(f"  - 첫 번째 요소영상 shape: {elemental_images[0].shape}")
            print(f"  - 첫 번째 요소영상 범위: [{elemental_images[0].min()}, {elemental_images[0].max()}]")
            
            # 처음 9개 요소영상 저장
            fig, axes = plt.subplots(3, 3, figsize=(12, 12))
            fig.suptitle('First 9 Elemental Images', fontsize=16)
            
            for idx in range(min(9, len(elemental_images))):
                i, j = idx // 3, idx % 3
                img = elemental_images[idx]
                img_display = np.clip(img, 0, 255).astype(np.uint8)
                
                axes[i, j].imshow(img_display)
                axes[i, j].set_title(f'Elem {idx}\nRange: [{img.min():.0f}, {img.max():.0f}]')
                axes[i, j].axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, '02_elemental_images.png'), dpi=150)
            plt.close()
        
        print(f"\n{'='*70}")
        print(f"디버깅 완료 - 결과 저장: {save_dir}")
        print(f"{'='*70}")
    
    def save_subapertures(self, sub_apertures: np.ndarray, output_dir: str):
        """
        서브애퍼처 영상들을 개별 파일로 저장
        
        Parameters:
        -----------
        sub_apertures : np.ndarray
            서브애퍼처 배열
        output_dir : str
            출력 디렉토리
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        u_max, v_max, h, w, _ = sub_apertures.shape
        
        print(f"\n[서브애퍼처 저장 시작]")
        print(f"  - 저장 경로: {output_dir}")
        
        for u in range(u_max):
            for v in range(v_max):
                img = sub_apertures[u, v, :, :, :].astype(np.uint8)
                filename = os.path.join(output_dir, f'subaperture_{u:02d}_{v:02d}.png')
                cv2.imwrite(filename, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        print(f"  - 저장 완료: {u_max * v_max}개 파일")


if __name__ == "__main__":
    # 테스트 코드
    print("Sub-aperture Extractor 모듈 로드 완료")
    print("FigureComponentSaver와 함께 사용하여 서브애퍼처 영상을 추출합니다.")
