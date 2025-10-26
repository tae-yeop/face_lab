import os
import torch
import torchvision.transforms as transforms
import torchvision.utils as vutils
from PIL import Image

def resize_image(image):
    return image.resize((256, 256))

def create_image_grid(image_folder, nrow=4):
    transform = transforms.ToTensor()

    # 이미지를 읽고 텐서로 변환하여 리스트에 저장
    grid_images = []
    for i in range(0, 360, 10):
        # 랜드마크 이미지
        kps_image_path = os.path.join(image_folder, f'kps_{i}.png')
        kps_image = Image.open(kps_image_path).convert('RGB')
        grid_images.append(transform(resize_image(kps_image)))

        # 생성된 얼굴 이미지
        out_image_path = os.path.join(image_folder, f'out_{i}.png')
        out_image = Image.open(out_image_path).convert('RGB')
        grid_images.append(transform(resize_image(out_image)))

    # 이미지들을 그리드로 만들기, 여기서 nrow는 한 행에 몇 개의 이미지를 배치할지 결정
    grid = vutils.make_grid(grid_images, nrow=nrow, padding=2, normalize=True)

    # 그리드 이미지 저장 또는 시각화
    vutils.save_image(grid, 'combined_grid.jpg')

    return grid

# 이미지 개수와 이미지 폴더
image_folder = '/purestorage/project/tyk/2_ImageGenProjects/InstantID'  # 이미지가 저장된 폴더 경로
grid = create_image_grid(image_folder, nrow=16)  # 한 행에 이미지 4개를 원하는 경우
