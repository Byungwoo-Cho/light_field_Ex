"""
Quick Start Script
가장 간단하게 전체 파이프라인 실행

사용법:
  python run_pipeline_simple.py
"""

import sys
sys.path.append('/home/claude')
sys.path.append('/mnt/project')

from master_pipeline import LightFieldMasterPipeline


def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║     High-Resolution Light Field Processing System           ║
║                                                              ║
║     입력: MLA 원본 영상                                       ║
║     출력: 재초점 / 다시점 / Depth / Color / 3D Point Cloud   ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # 간단한 설정
    config = {
        # 입력 경로 (필요시 수정)
        'light_field_path': './EIA.bmp',
        'white_path': './white.bmp',
        
        # 출력 경로
        'output_dir': 'light_field_output_final',
        
        # 빠른 실행 (테스트용)
        # 'num_refocus_depths': 5,
        # 'novel_view_resolution': (11, 11),
        
        # 고품질 (최종 결과)
        'num_refocus_depths': 15,
        'novel_view_resolution': (21, 21),
        
        # 고급 설정
        'target_size': (280, 352),  # 출력 해상도
        'depth_refine_method': 'multiview_fusion',  # 가장 고급 방법
        'depth_post_process': True,
        'color_method': 'center_view',
        
        # 애니메이션 생성
        'create_all_in_focus': True,
        'create_refocus_animation': True,
        'create_view_animation': True,
        'create_point_cloud': True,
    }
    
    # 파이프라인 실행
    pipeline = LightFieldMasterPipeline(config)
    
    try:
        results = pipeline.run()
        
        print("""
╔══════════════════════════════════════════════════════════════╗
║                     처리 완료! ✓                             ║
╚══════════════════════════════════════════════════════════════╝

📂 결과 확인:
   {}/
   
📊 주요 출력:
   ✓ step6_depth_hires/depth_hires.png - 고해상도 Depth (352×280)
   ✓ step7_refocusing/all_in_focus.png - All-in-focus 영상
   ✓ step7_refocusing/refocus_animation.gif - 재초점 애니메이션
   ✓ step8_novel_views/view_animation_horizontal.gif - 시점 애니메이션
   ✓ step9_color_mapping/point_cloud.ply - 3D 포인트 클라우드
   
🔍 MeshLab, CloudCompare 등으로 .ply 파일을 열어보세요!
        """.format(config['output_dir']))
        
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
