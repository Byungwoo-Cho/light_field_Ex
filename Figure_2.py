import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.morphology import erosion, diamond
from skimage.measure import label, regionprops
import os

class FigureComponentSaver:
    """도 2와 도 3의 각 구성 요소를 개별 저장하는 클래스"""
    
    def __init__(self, light_field_path, white_path, output_dir='figure_components'):
        self.light_field_path = light_field_path
        self.white_path = white_path
        self.output_dir = output_dir
        self.centers = []
        self.crop_img = None
        self.cali_crop = None
        
        # 출력 디렉토리 생성
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 도 2, 도 3 서브 디렉토리 생성
        self.fig2_dir = os.path.join(output_dir, 'figure2')
        self.fig3_dir = os.path.join(output_dir, 'figure3')
        os.makedirs(self.fig2_dir, exist_ok=True)
        os.makedirs(self.fig3_dir, exist_ok=True)
    
    def _rotate_image(self, image, angle):
        """영상 회전"""
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h))
    
    def process_images(self):
        """영상 처리 및 중심점 검출"""
        # 영상 로드
        self.centers = []

        light_field = cv2.imread(self.light_field_path).astype(float)
        white_image = cv2.imread(self.white_path)
        light_field = cv2.normalize(light_field, None, 0, 1, cv2.NORM_MINMAX)
        
        # 회전 보정
        #light_field = self._rotate_image(light_field, 0.7)
        #white_image = self._rotate_image(white_image, 0.7)
        
        # 크롭
        self.crop_img = light_field[77:2179,13:3183,:]
        self.cali_crop = white_image[77:2179,13:3183,:]
        
        # 중심점 검출
        white_gray = cv2.cvtColor(self.cali_crop, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(white_gray, 110, 255, cv2.THRESH_BINARY)
        binary_eroded = erosion(binary > 0, diamond(2))
        
        label_img = label(binary_eroded)
        regions = regionprops(label_img)
        
        for r in regions:
            if r.area > 2500:
                x, y = r.centroid[::-1]
                self.centers.append((round(x), round(y)))
                self.cali_crop[round(y)-5:round(y)+5,round(x)-5:round(x)+5,:] = (255,0,0)
                self.cali_crop[round(y),round(x),:] = (255,0,0)

        # 격자 정렬
        for i in range(20):
            start = 30 * i
            end = 30 * (i + 1)
            if end <= len(self.centers):
                self.centers[start:end] = sorted(
                    self.centers[start:end], key=lambda x: x[0]
                )
        return white_gray, binary, binary_eroded, label_img
    
    def save_figure2_components(self):
        """도 2의 각 구성 요소 저장"""
        print("\n도 2 구성 요소 저장 중...")
        
        # 처리 과정 수행
        white_gray, binary, binary_eroded, label_img = self.process_images()
        
        # (a) 캘리브레이션 영상
        cv2.imwrite(os.path.join(self.fig2_dir, 'a_calibration.png'), 
                   self.cali_crop)
        print("  - (a) 캘리브레이션 영상 저장 완료")
        
        # (b) 이진화 결과
        cv2.imwrite(os.path.join(self.fig2_dir, 'b_binary.png'), 
                   binary)
        print("  - (b) 이진화 결과 저장 완료")
        
        # (c) 침식 연산 결과
        cv2.imwrite(os.path.join(self.fig2_dir, 'c_eroded.png'), 
                   (binary_eroded * 255).astype(np.uint8))
        print("  - (c) 침식 연산 결과 저장 완료")
        
        # (d) 중심점 표시
        result = self.cali_crop.copy()
        for x, y in self.centers:
            cv2.circle(result, (x, y), 5, (0, 0, 255), -1)  # BGR: Red
        cv2.imwrite(os.path.join(self.fig2_dir, 'd_centers.png'), 
                   result)
        print(f"  - (d) {len(self.centers)}개 중심점 표시 저장 완료")
        
        # 추가: 라벨링 이미지
        label_colored = np.zeros((label_img.shape[0], label_img.shape[1], 3), dtype=np.uint8)
        for i in range(1, label_img.max() + 1):
            label_colored[label_img == i] = np.random.randint(0, 255, 3)
        cv2.imwrite(os.path.join(self.fig2_dir, 'extra_labeled.png'), 
                   label_colored)
        print("  - 추가: 라벨링 이미지 저장 완료")
        
        # 그레이스케일 이미지
        cv2.imwrite(os.path.join(self.fig2_dir, 'extra_grayscale.png'), 
                   white_gray)
        print("  - 추가: 그레이스케일 이미지 저장 완료")
    
    def save_figure3_components(self):
        """도 3의 각 구성 요소 저장"""
        print("\n도 3 구성 요소 저장 중...")
        
        # 원본 영상 변환
        img_bgr = (self.crop_img * 255).astype(np.uint8)
        
        # (a) 고정 격자 분할
        fixed_grid = img_bgr.copy()
        print(fixed_grid.shape[0], fixed_grid.shape[1])
        # 검은 선으로 격자 그리기
        for y in range(0, fixed_grid.shape[0], 80):
            cv2.line(fixed_grid, (0, y), (fixed_grid.shape[1], y), (0, 0, 255), 2)
        for x in range(0, fixed_grid.shape[1], 80):
            cv2.line(fixed_grid, (x, 0), (x, fixed_grid.shape[0]), (0, 0, 255), 2)
        cv2.imwrite(os.path.join(self.fig3_dir, 'a_fixed_grid.png'), 
                   fixed_grid)
        print("  - (a) 고정 격자 분할 저장 완료")
        
        # (b) 중심점 기반 분할
        center_based = img_bgr.copy()
        for i, (cx, cy) in enumerate(self.centers):
            cv2.rectangle(center_based, 
                         (cx-40, cy-40), (cx+40, cy+40), 
                         (0, 255, 0), 1)  # BGR: Green
        cv2.imwrite(os.path.join(self.fig3_dir, 'b_center_based.png'), 
                   center_based)
        print("  - (b) 중심점 기반 분할 저장 완료")
        
        # (c) 확대 비교 - 여러 위치에서
        if len(self.centers) > 50:
            for idx, pos in enumerate([50, 100, 150]):
                if pos < len(self.centers):
                    cx, cy = self.centers[pos]
                    size = 100
                    
                    # 고정 격자 확대
                    fixed_zoom = fixed_grid[max(0, cy-size):cy+size, 
                                           max(0, cx-size):cx+size]
                    cv2.imwrite(os.path.join(self.fig3_dir, f'c_fixed_zoom_{idx+1}.png'), 
                               fixed_zoom)
                    
                    # 중심점 기반 확대
                    center_zoom = center_based[max(0, cy-size):cy+size,
                                              max(0, cx-size):cx+size]
                    cv2.imwrite(os.path.join(self.fig3_dir, f'c_center_zoom_{idx+1}.png'), 
                               center_zoom)
                    
                    # 비교 이미지 (상하)
                    compare_v = np.vstack([fixed_zoom, center_zoom])
                    cv2.imwrite(os.path.join(self.fig3_dir, f'c_compare_vertical_{idx+1}.png'), 
                               compare_v)
                    
                    # 비교 이미지 (좌우)
                    compare_h = np.hstack([fixed_zoom, center_zoom])
                    cv2.imwrite(os.path.join(self.fig3_dir, f'c_compare_horizontal_{idx+1}.png'), 
                               compare_h)
                    
                    print(f"  - (c) 확대 비교 위치 {idx+1} 저장 완료")
        
        # 추가: 전체 중심점 표시
        all_centers = img_bgr.copy()
        for cx, cy in self.centers:
            cv2.circle(all_centers, (cx, cy), 3, (0, 0, 255), -1)  # BGR: Red
        cv2.imwrite(os.path.join(self.fig3_dir, 'extra_all_centers.png'), 
                   all_centers)
        print("  - 추가: 전체 중심점 표시 저장 완료")
        
        # 추가: 개별 요소영상 몇 개 저장
        elem_dir = os.path.join(self.fig3_dir, 'elemental_images')
        os.makedirs(elem_dir, exist_ok=True)
        
        for i in range(min(10, len(self.centers))):
            cx, cy = self.centers[i]
            elem_img = img_bgr[max(0, cy-40):cy+40, 
                              max(0, cx-45):cx+40]
            cv2.imwrite(os.path.join(elem_dir, f'elem_{i:03d}.png'), 
                       elem_img)
        print(f"  - 추가: 10개 요소영상 샘플 저장 완료")
    
    def save_info_file(self):
        """처리 정보를 텍스트 파일로 저장"""
        info_path = os.path.join(self.output_dir, 'processing_info.txt')
        with open(info_path, 'w', encoding='utf-8') as f:
            f.write("집적영상 자동 분할 처리 정보\n")
            f.write("="*50 + "\n\n")
            f.write(f"입력 영상:\n")
            f.write(f"  - Light Field: {self.light_field_path}\n")
            f.write(f"  - Calibration: {self.white_path}\n\n")
            f.write(f"처리 파라미터:\n")
            f.write(f"  - 회전 각도: 0.7도\n")
            f.write(f"  - 크롭 영역: [77:2179,13:3183]\n")
            f.write(f"  - 이진화 임계값: 110\n")
            f.write(f"  - 침식 구조요소: 다이아몬드(반경 2)\n")
            f.write(f"  - 면적 필터: >2500 픽셀\n")
            f.write(f"  - 요소영상 크기: 80×80 픽셀\n\n")
            f.write(f"처리 결과:\n")
            f.write(f"  - 검출된 중심점 수: {len(self.centers)}개\n")
            f.write(f"  - 격자 구조: 30×20\n")
            f.write(f"  - 출력 디렉토리: {self.output_dir}\n")
        print(f"\n처리 정보 저장 완료: {info_path}")
    
    def save_all(self):
        """모든 구성 요소 저장"""
        print("="*50)
        print("도 2와 도 3 구성 요소 개별 저장 시작")
        print("="*50)
        
        # 도 2 저장
        self.save_figure2_components()
        
        # 도 3 저장
        self.save_figure3_components()
        
        # 정보 파일 저장
        self.save_info_file()
        
        print("\n" + "="*50)
        print("모든 파일 저장 완료!")
        print(f"저장 위치: {self.output_dir}")
        print("="*50)

# 실행
if __name__ == "__main__":
    saver = FigureComponentSaver(
        light_field_path='./20mm_3D.bmp',
        white_path='./white2.bmp',
        output_dir='figure_components'
    )
    saver.save_all()