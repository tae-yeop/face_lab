import os
import diffusers
from diffusers.utils import load_image
from diffusers.models import ControlNetModel

from diffusers import LCMScheduler
import cv2
import torch
import numpy as np
from PIL import Image
import mediapipe as mp
import PIL

from insightface.app import FaceAnalysis
from pipeline_stable_diffusion_xl_instantid import StableDiffusionXLInstantIDPipeline, draw_kps

torch.set_grad_enabled(False)

from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="InstantX/InstantID", filename="ControlNetModel/config.json", local_dir="./checkpoints")
hf_hub_download(repo_id="InstantX/InstantID", filename="ControlNetModel/diffusion_pytorch_model.safetensors", local_dir="./checkpoints")
hf_hub_download(repo_id="InstantX/InstantID", filename="ip-adapter.bin", local_dir="./checkpoints")
hf_hub_download(repo_id="latent-consistency/lcm-lora-sdxl", filename="pytorch_lora_weights.safetensors", local_dir="./checkpoints")


def get_landmarks(img, part_indices):
    # MediaPipe FaceMesh 설정
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, 
                                      min_detection_confidence=0.5,refine_landmarks=True)
    results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    part_landmarks = []
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            for idx, mp_idx in enumerate(part_indices):
                lm = face_landmarks.landmark
                part_landmarks.append((lm[mp_idx].x, lm[mp_idx].y, lm[mp_idx].z))

            return part_landmarks
    return None

def get_kps_from_mp_lm(landmark, height, width):
    kps_idx = [468, 473, 1, 61, 291]
    kps = np.zeros((5,2)).astype(np.float32)
    for idx, kp in enumerate(kps_idx):
        kps[idx][0] = landmark[kp][0] * width
        kps[idx][1] = landmark[kp][1] * height
    return kps


def rotate_face_landmarks(face_landmakrs, rotate_z):


    theta_z = rotate_z
    theta_z = theta_z * np.pi / 180
    theta_y = 0.00
    theta_x = 0.00
    Rz = np.array([[np.cos(theta_z), 0, np.sin(theta_z)],
                [0, 1, 0],
                [-np.sin(theta_z), 0, np.cos(theta_z)]])
    Ry = np.array([[np.cos(theta_y), -np.sin(theta_y), 0],
                [np.sin(theta_y), np.cos(theta_y), 0],
                [0, 0, 1]])
    Rx = np.array([[1, 0, 0],
                [0, np.cos(theta_x), -np.sin(theta_x)],
                [0, np.sin(theta_x), np.cos(theta_x)]])
    
    
    T = np.mean(face_landmakrs, axis=0)
    face_landmakrs -= T
    face_landmakrs = np.matmul(Rz, face_landmakrs.T).T
    face_landmakrs += T

    return face_landmakrs 

# 이거 안넣으면 그림 이상하게 나옴
def resize_img(
    input_image,
    max_side=1280,
    min_side=1024,
    size=None,
    pad_to_max_side=False,
    mode=PIL.Image.BILINEAR,
    base_pixel_number=64,
):
    w, h = input_image.size
    if size is not None:
        w_resize_new, h_resize_new = size
    else:
        ratio = min_side / min(h, w)
        w, h = round(ratio * w), round(ratio * h)
        ratio = max_side / max(h, w)
        input_image = input_image.resize([round(ratio * w), round(ratio * h)], mode)
        w_resize_new = (round(ratio * w) // base_pixel_number) * base_pixel_number
        h_resize_new = (round(ratio * h) // base_pixel_number) * base_pixel_number
    input_image = input_image.resize([w_resize_new, h_resize_new], mode)

    if pad_to_max_side:
        res = np.ones([max_side, max_side, 3], dtype=np.uint8) * 255
        offset_x = (max_side - w_resize_new) // 2
        offset_y = (max_side - h_resize_new) // 2
        res[offset_y : offset_y + h_resize_new, offset_x : offset_x + w_resize_new] = np.array(input_image)
        input_image = Image.fromarray(res)
    return input_image



app = FaceAnalysis(name='antelopev2', root='./', providers=['CPUExecutionProvider', 'CUDAExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))


# prepare models under ./checkpoints
face_adapter = f'./checkpoints/ip-adapter.bin'
controlnet_path = f'./checkpoints/ControlNetModel'

# load IdentityNet
controlnet = ControlNetModel.from_pretrained(controlnet_path, 
                                             torch_dtype=torch.float16,
                                            cache_dir='/purestorage/project/tyk/tmp')

base_model = 'SG161222/RealVisXL_V1.0' 
 
# "stabilityai/stable-diffusion-xl-base-1.0" # "SG161222/RealVisXL_V1.0" # 'wangqixun/YamerMIX_v8'  # from https://civitai.com/models/84040?modelVersionId=196039
pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(
    base_model,
    controlnet=controlnet,
    torch_dtype=torch.float16,
    cache_dir='/purestorage/project/tyk/tmp',
    safety_checker=None,
    feature_extractor=None,
)
pipe.cuda()

# load adapter
pipe.load_ip_adapter_instantid(face_adapter)
pipe.image_proj_model.to("cuda")
pipe.unet.to("cuda")

# lcm_lora_path = "./checkpoints/pytorch_lora_weights.safetensors"

# pipe.load_lora_weights(lcm_lora_path)
# pipe.fuse_lora()
# pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)


generator = torch.Generator(device='cuda').manual_seed(25663)


face_image = load_image("./seed0025.png")
face_image = resize_img(face_image)
img_cv = cv2.cvtColor(np.array(face_image), cv2.COLOR_RGB2BGR)
height, width = img_cv.shape[:2]
face_info = app.get(cv2.cvtColor(np.array(face_image), cv2.COLOR_RGB2BGR))
face_info = sorted(face_info, key=lambda x:(x['bbox'][2]-x['bbox'][0])*x['bbox'][3]-x['bbox'][1])[-1]  # only use the maximum face
face_emb = face_info['embedding']

control_mask = np.zeros([height, width, 3])
x1, y1, x2, y2 = face_info["bbox"]
x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
control_mask[y1:y2, x1:x2] = 255
control_mask = Image.fromarray(control_mask.astype(np.uint8))


all_idx = [i for i in range(478)]
initial_lm = get_landmarks(img_cv, all_idx)
initial_lm_np = np.array(initial_lm)
new_lm_np = initial_lm_np
for i in range(0, 360, 10):
    if i == 0:
        kps = get_kps_from_mp_lm(new_lm_np, height, width)
    else:
        new_lm_np = rotate_face_landmarks(new_lm_np, rotate_z=10)
        kps = get_kps_from_mp_lm(new_lm_np, height, width)
    
    face_kps = draw_kps(face_image, kps)
    # prompt = "a photo of person, soft lighting, closeup on face, face shown, RAW photo, close-up professional portrait, crisp clear rpg portrait, watercolor painting, vibrant, beautiful, painterly, detailed, textural, artistic"

    prompt = "a photo of person, soft lighting, closeup on face, face shown, RAW photo"
    negative_prompt = "(lowres, low quality, worst quality:1.2), (text:1.2), watermark, anime, photorealistic, 35mm film, deformed, glitch, low contrast, noisy"
    
    # generate image
    image = pipe(
        prompt,
        negative_prompt=negative_prompt,
        image_embeds=face_emb,
        image=face_kps,
        control_mask=control_mask,
        controlnet_conditioning_scale=0.8,
        ip_adapter_scale=0.8,
        generator=generator
    ).images[0]
    face_kps.save(f'kps_{i}.png')
    image.save(f'out_{i}.png')
    

