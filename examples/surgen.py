

def prepare_segmodel():
    return model

def prepare_lmmodel():
    return model


def section_fuse(src, tgt, sections):
    """
    src의 특정 부위를 tgt의 부위로 옮기는 함수
    눈, 코, 입
    여러개를 지원할 수 있어야

    Args:
        src [PIL.Image]
        tgt [PIL.Image]
        sections: [list]
    """
    section2idx = {"nose":, "eye_l", "eye_r", "mouth"}
    seg_map_src = face_parsing(src)
    tgt_map_src = face_parsing(tgt)
    # 더 큰거면 상관없이 쉽게 덮으면 되는데 더 작은거면 빈공간 생김
    # 인페인팅 같은걸로 채우면 되지 않을까?

    if section == 'eye':
    for section in sections:
        
    if section == 'eye':
        crop_sections = 
    section_pixel_src = np.unique(section2idx[section], seg_map)
    section_pixel_tgt = np.unique(section2idx[section], tgt_map)

    # src에 대하선 중앙 포인트 값을 얻어낸다

    # tgt에 대해서도 중앙 포인트값을 얻고 
    # 얻어낸 부분에 대해 정사각형을 만들어야

    # 그리고 중앙 포인트
    