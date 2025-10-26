import time

import cv2

from sub_models.face_parser import FaceParser, fuse_face_components
from sub_models.faceswap.faceswapper import FaceSimSwap


def test_face_swap(source_112_crop_rgb, target_224_crop_rgb):
    face_swapper = FaceSimSwap('sub_models/faceswap/ir100_18-17.pth', 'sub_models/faceswap/G_last.pth')
    swapped_img = face_swapper(source_112_crop_rgb, target_224_crop_rgb)

    swapped_img = cv2.resize(swapped_img, (112, 112), interpolation=cv2.INTER_AREA)
    cv2.imwrite('swap.png', swapped_img[..., ::-1])


def test_face_parser(device: str):
    face_parser = FaceParser(device)

    img = cv2.cvtColor(cv2.imread('samples/source02.jpg'), cv2.COLOR_BGR2RGB)

    a = time.perf_counter()
    mask, label_names = face_parser(img)
    print(f'추론 시간: {time.perf_counter() - a: 0.4f} 초')

    drawed_mask = face_parser.draw_mask()
    cv2.imwrite('out_samples/mask.png', mask)
    cv2.imwrite('out_samples/drawed_mask.jpg', cv2.cvtColor(drawed_mask, cv2.COLOR_RGB2BGR))


def test_fuse_face_components(swap_face_path: str, my_face_path: str, output_path: str,
                              eyes: bool, nose: bool, mouth: bool, device: str):
    swap_face = cv2.cvtColor(cv2.imread(swap_face_path), cv2.COLOR_BGR2RGB)
    my_face = cv2.cvtColor(cv2.imread(my_face_path), cv2.COLOR_BGR2RGB)

    face_parser = FaceParser(device)
    out = fuse_face_components(face_parser, swap_face, my_face, eyes, nose, mouth)

    cv2.imwrite(output_path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))


if __name__ == '__main__':
    # test_face_swap(
    #     cv2.imread('samples/crop_112/src000.png')[..., ::-1],
    #     cv2.imread('samples/crop_112/trg000.png')[..., ::-1],
    # )
    # test_face_parser('cpu')
    test_fuse_face_components(
        'samples/crop_224/swap000.png',
        'samples/crop_224/trg000.png',
        'fuse.png',
        eyes=True, nose=True, mouth=True,
        device='cpu'
    )
