"""
EPI (Epipolar Plane Image) Generator Module
서브애퍼처 영상으로부터 EPI 생성
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import Tuple, Dict
import os


class EPIGenerator:
    """
    서브애퍼처 영상으로부터 Epipolar Plane Image (EPI) 생성
    
    EPI는 4D Light Field의 2D 슬라이스로:
    - 수평 EPI: (x, u) 평면 (y, v 고정)
    - 수직 EPI: (y, v) 평면 (x, u 고정)
    
    EPI에서 같은 3D 점은 직선으로 나타나며, 기울기가 disparity를 나타냄
    """
    
    def __init__(self, sub_apertures: np.ndarray):
        """
        Parameters:
        -----------
        sub_apertures : np.ndarray
            Shape (u, v, h, w, 3) - 서브애퍼처 영상 배열
        """
        self.sub_apertures = sub_apertures
        self.u_max, self.v_max, self.h, self.w, self.c = sub_apertures.shape
        
        print(f"[EPIGenerator] 초기화 완료")
        print(f"  - 서브애퍼처 해상도: {self.u_max}×{self.v_max}")
        print(f"  - 공간 해상도: {self.h}×{self.w}")
    
    def generate_horizontal_epi(self, y: int, v_fixed: int) -> np.ndarray:
        """
        수평 EPI 생성: (x, u) 평면
        
        고정된 y 위치에서 모든 u 시점의 x 방향 픽셀들을 스택
        
        Parameters:
        -----------
        y : int
            고정된 공간 y 좌표 (0 ~ h-1)
        v_fixed : int
            고정된 각도 v 좌표 (0 ~ v_max-1)
        
        Returns:
        --------
        epi : np.ndarray
            Shape (u_max, w, 3) - 수평 EPI 이미지
            u_max: 시점 개수, w: 공간 x 좌표
        """
        epi = np.zeros((self.u_max, self.w, self.c))
        
        for u in range(self.u_max):
            epi[u, :, :] = self.sub_apertures[u, v_fixed, y, :, :]
        
        return epi
    
    def generate_vertical_epi(self, x: int, u_fixed: int) -> np.ndarray:
        """
        수직 EPI 생성: (y, v) 평면
        
        고정된 x 위치에서 모든 v 시점의 y 방향 픽셀들을 스택
        
        Parameters:
        -----------
        x : int
            고정된 공간 x 좌표 (0 ~ w-1)
        u_fixed : int
            고정된 각도 u 좌표 (0 ~ u_max-1)
        
        Returns:
        --------
        epi : np.ndarray
            Shape (v_max, h, 3) - 수직 EPI 이미지
        """
        epi = np.zeros((self.v_max, self.h, self.c))
        
        for v in range(self.v_max):
            epi[v, :, :] = self.sub_apertures[u_fixed, v, :, x, :]
        
        return epi
    
    def generate_all_horizontal_epis(self, v_center: int = None) -> np.ndarray:
        """
        모든 y 위치에 대한 수평 EPI 생성
        
        Parameters:
        -----------
        v_center : int
            고정할 v 좌표 (None이면 중심 사용)
        
        Returns:
        --------
        epis : np.ndarray
            Shape (h, u_max, w, 3) - h개의 수평 EPI
        """
        if v_center is None:
            v_center = self.v_max // 2
        
        print(f"\n[수평 EPI 생성 시작]")
        print(f"  - 생성 개수: {self.h}개")
        print(f"  - 고정 v 좌표: {v_center}")
        
        epis = np.zeros((self.h, self.u_max, self.w, self.c))
        
        for y in range(self.h):
            epis[y] = self.generate_horizontal_epi(y, v_center)
        
        print(f"  - 생성 완료: {self.h}개 수평 EPI")
        
        return epis
    
    def generate_all_vertical_epis(self, u_center: int = None) -> np.ndarray:
        """
        모든 x 위치에 대한 수직 EPI 생성
        
        Parameters:
        -----------
        u_center : int
            고정할 u 좌표 (None이면 중심 사용)
        
        Returns:
        --------
        epis : np.ndarray
            Shape (w, v_max, h, 3) - w개의 수직 EPI
        """
        if u_center is None:
            u_center = self.u_max // 2
        
        print(f"\n[수직 EPI 생성 시작]")
        print(f"  - 생성 개수: {self.w}개")
        print(f"  - 고정 u 좌표: {u_center}")
        
        epis = np.zeros((self.w, self.v_max, self.h, self.c))
        
        for x in range(self.w):
            epis[x] = self.generate_vertical_epi(x, u_center)
        
        print(f"  - 생성 완료: {self.w}개 수직 EPI")
        
        return epis
    
    def generate_all_epis(self) -> Dict[str, np.ndarray]:
        """
        모든 EPI 생성 (수평 + 수직)
        
        Returns:
        --------
        epis : Dict
            'horizontal': 수평 EPI 배열
            'vertical': 수직 EPI 배열
        """
        print(f"\n{'='*50}")
        print(f"전체 EPI 생성 시작")
        print(f"{'='*50}")
        
        epis = {
            'horizontal': self.generate_all_horizontal_epis(),
            'vertical': self.generate_all_vertical_epis()
        }
        
        print(f"\n{'='*50}")
        print(f"EPI 생성 완료")
        print(f"  - 수평 EPI: {epis['horizontal'].shape}")
        print(f"  - 수직 EPI: {epis['vertical'].shape}")
        print(f"{'='*50}")
        
        return epis
    
    def visualize_epi(self, epi: np.ndarray, title: str = "EPI", 
                     save_path: str = None, show_lines: bool = True):
        """
        EPI 시각화
        
        Parameters:
        -----------
        epi : np.ndarray
            EPI 이미지 (angular_dim, spatial_dim, 3)
        title : str
            제목
        save_path : str
            저장 경로
        show_lines : bool
            예시 직선 표시 여부
        """
        # RGB → Grayscale 변환 (선 구조 더 잘 보임)
        if epi.shape[-1] == 3:
            epi_gray = cv2.cvtColor(epi.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            epi_gray = epi.astype(np.uint8)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # 컬러 EPI
        axes[0].imshow(epi.astype(np.uint8))
        axes[0].set_title(f'{title} (Color)')
        axes[0].set_xlabel('Spatial Coordinate (x or y)')
        axes[0].set_ylabel('Angular Coordinate (u or v)')
        
        # 그레이스케일 EPI
        axes[1].imshow(epi_gray, cmap='gray')
        axes[1].set_title(f'{title} (Grayscale)')
        axes[1].set_xlabel('Spatial Coordinate')
        axes[1].set_ylabel('Angular Coordinate')
        
        # 예시 직선 표시 (다양한 기울기)
        if show_lines:
            angular_dim, spatial_dim = epi_gray.shape[:2]
            
            # 예시 기울기들 (disparity에 대응)
            slopes = [-2, -1, 0, 1, 2]
            colors = ['red', 'orange', 'yellow', 'green', 'cyan']
            
            for slope, color in zip(slopes, colors):
                x = np.linspace(0, spatial_dim - 1, 100)
                y = angular_dim // 2 + slope * (x - spatial_dim // 2) / 10
                
                # 범위 내 점들만 플롯
                valid = (y >= 0) & (y < angular_dim)
                axes[1].plot(x[valid], y[valid], color=color, 
                           linewidth=2, alpha=0.7, 
                           label=f'slope={slope}')
            
            axes[1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  - EPI 시각화 저장: {save_path}")
        
        plt.close()
    
    def visualize_multiple_epis(self, epis: np.ndarray, 
                               epi_type: str = 'horizontal',
                               save_dir: str = None,
                               sample_count: int = 9):
        """
        여러 EPI 샘플 시각화
        
        Parameters:
        -----------
        epis : np.ndarray
            EPI 배열 (n, angular_dim, spatial_dim, 3)
        epi_type : str
            'horizontal' 또는 'vertical'
        save_dir : str
            저장 디렉토리
        sample_count : int
            샘플링할 EPI 개수
        """
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        n_epis = epis.shape[0]
        indices = np.linspace(0, n_epis - 1, sample_count, dtype=int)
        
        grid_size = int(np.sqrt(sample_count))
        fig, axes = plt.subplots(grid_size, grid_size, figsize=(15, 15))
        fig.suptitle(f'{epi_type.capitalize()} EPIs (샘플 {sample_count}개)', 
                    fontsize=16)
        
        for idx, epi_idx in enumerate(indices):
            i = idx // grid_size
            j = idx % grid_size
            
            epi = epis[epi_idx]
            if epi.shape[-1] == 3:
                epi_gray = cv2.cvtColor(epi.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            else:
                epi_gray = epi.astype(np.uint8)
            
            axes[i, j].imshow(epi_gray, cmap='gray')
            axes[i, j].set_title(f'Index {epi_idx}', fontsize=10)
            axes[i, j].axis('off')
        
        plt.tight_layout()
        
        if save_dir:
            save_path = os.path.join(save_dir, f'{epi_type}_epis_sample.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  - 다중 EPI 시각화 저장: {save_path}")
        
        plt.close()
    
    def save_epi_stack(self, epis: Dict[str, np.ndarray], output_dir: str):
        """
        EPI 스택을 파일로 저장
        
        Parameters:
        -----------
        epis : Dict
            'horizontal'과 'vertical' EPI 배열
        output_dir : str
            출력 디렉토리
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n[EPI 스택 저장 시작]")
        print(f"  - 저장 경로: {output_dir}")
        
        # NumPy 포맷으로 저장 (메모리 효율적)
        np.save(os.path.join(output_dir, 'horizontal_epis.npy'), 
                epis['horizontal'])
        np.save(os.path.join(output_dir, 'vertical_epis.npy'), 
                epis['vertical'])
        
        print(f"  - 수평 EPI 저장 완료")
        print(f"  - 수직 EPI 저장 완료")
        
        # 샘플 이미지 저장
        self.visualize_multiple_epis(epis['horizontal'], 'horizontal', output_dir)
        self.visualize_multiple_epis(epis['vertical'], 'vertical', output_dir)
        
        print(f"  - 샘플 시각화 저장 완료")


if __name__ == "__main__":
    print("EPI Generator 모듈 로드 완료")
    print("서브애퍼처 영상으로부터 EPI를 생성합니다.")
