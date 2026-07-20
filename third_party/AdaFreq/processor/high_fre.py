import numpy as np
import cv2
import torch
import os
import torchvision.transforms as transforms
import torch.nn as nn
import random
def gaussian_high_pass_filter(fshift, D):
    h, w = fshift.shape
    y, x = np.ogrid[:h, :w]
    center = (h / 2, w / 2)
    distance = np.sqrt((x - center[1])**2 + (y - center[0])**2)
    gaussian = 1 - np.exp(-(distance**2) / (2 * (D**2)))
    return fshift * gaussian

def ifft(fshift):
    ishift = np.fft.ifftshift(fshift)
    iimg = np.fft.ifft2(ishift)
    iimg = np.abs(iimg)
    return iimg

def extract_high_freq_component(img, D):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    high_freq_fshift = gaussian_high_pass_filter(fshift, D)

    high_freq_img = ifft(high_freq_fshift)

    high_freq_img = cv2.normalize(high_freq_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return high_freq_img



def gaussian_filter_high_f(fshift, D):
    h, w = fshift.shape
    x, y = np.mgrid[0:h, 0:w]
    center = (int((h - 1) / 2), int((w - 1) / 2))

    dis_square = (x - center[0]) ** 2 + (y - center[1]) ** 2

    template = np.exp(- dis_square / (2 * D ** 2))

    return template * fshift


def gaussian_filter_low_f(fshift, D):

    h, w = fshift.shape            # high_freq_part_img = high_freq_part_img.permute()

    x, y = np.mgrid[0:h, 0:w]
    center = (int((h - 1) / 2), int((w - 1) / 2))

    dis_square = (x - center[0]) ** 2 + (y - center[1]) ** 2

    template = 1 - np.exp(- dis_square / (2 * D ** 2))  # 高斯过滤器

    return template * fshift

def bbox(size, lam):
    W = size[0]
    H = size[1]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2



def fft_image(image):
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    return fshift
def ifft(fshift):

    ishift = np.fft.ifftshift(fshift)
    iimg = np.fft.ifftn(ishift)
    iimg = np.abs(iimg)
    return iimg


class HighFrequencyFilter:
    def __init__(self, cfg=None):
        super().__init__()
        self.rc_enable = self._cfg_get(cfg, "RC_FREQ_ENABLE", False)
        self.inner_mask = self._cfg_get(cfg, "RC_FREQ_INNER_MASK", False)
        self.erode_ratio = float(self._cfg_get(cfg, "RC_FREQ_ERODE_RATIO", 0.08))
        self.specular_suppression = self._cfg_get(cfg, "RC_FREQ_SPECULAR_SUPPRESSION", False)
        self.specular_v_thresh = float(self._cfg_get(cfg, "RC_FREQ_SPECULAR_V_THRESH", 0.88))
        self.specular_s_thresh = float(self._cfg_get(cfg, "RC_FREQ_SPECULAR_S_THRESH", 0.25))
        self.disable_fft_mix = self._cfg_get(cfg, "RC_FREQ_DISABLE_FFT_MIX", False)
        self.loss_scale_enable = self._cfg_get(cfg, "RC_HF_LOSS_SCALE_ENABLE", False)
        self.loss_scale_min = float(self._cfg_get(cfg, "RC_HF_LOSS_SCALE_MIN", 0.25))
        self.loss_scale_mode = str(self._cfg_get(cfg, "RC_HF_LOSS_SCALE_MODE", "sqrt_area_x_connectivity") or "sqrt_area_x_connectivity").lower()
        self.pixel_mean = np.asarray(self._cfg_get(cfg, "PIXEL_MEAN", [0.5, 0.5, 0.5], section="INPUT"), dtype=np.float32)
        self.pixel_std = np.asarray(self._cfg_get(cfg, "PIXEL_STD", [0.5, 0.5, 0.5], section="INPUT"), dtype=np.float32)

    @staticmethod
    def _cfg_get(cfg, name, default, section="MODEL"):
        if cfg is None:
            return default
        node = getattr(cfg, section, None)
        if node is None:
            return default
        try:
            return getattr(node, name)
        except AttributeError:
            return default

    def _to_rgb_uint8(self, image):
        img = image.permute(1, 2, 0).numpy().astype(np.float32)
        if self.rc_enable:
            img = img * self.pixel_std.reshape(1, 1, 3) + self.pixel_mean.reshape(1, 1, 3)
        img = np.clip(img, 0.0, 1.0)
        return np.asarray(img * 255.0, dtype=np.uint8)

    @staticmethod
    def _largest_component(mask):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if num_labels <= 1:
            return mask.astype(np.uint8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(np.argmax(areas)) + 1
        return (labels == largest).astype(np.uint8)

    @staticmethod
    def _fallback_ellipse(shape):
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2, h // 2)
        axes = (max(4, int(w * 0.42)), max(4, int(h * 0.42)))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
        return mask

    def _reliable_mask(self, rgb):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1].astype(np.float32) / 255.0
        value = hsv[:, :, 2].astype(np.float32) / 255.0
        fruit = ((saturation > 0.12) & (value > 0.08)).astype(np.uint8)
        kernel = np.ones((5, 5), np.uint8)
        fruit = cv2.morphologyEx(fruit, cv2.MORPH_CLOSE, kernel)
        fruit = cv2.morphologyEx(fruit, cv2.MORPH_OPEN, kernel)
        fruit = self._largest_component(fruit)
        if fruit.mean() < 0.12:
            fruit = self._fallback_ellipse(fruit.shape)

        reliable = fruit.copy()
        if self.inner_mask:
            k = max(3, int(round(min(rgb.shape[:2]) * self.erode_ratio)))
            if k % 2 == 0:
                k += 1
            reliable = cv2.erode(reliable, np.ones((k, k), np.uint8), iterations=1)
            if reliable.mean() < 0.05:
                reliable = fruit

        if self.specular_suppression:
            specular = ((value > self.specular_v_thresh) & (saturation < self.specular_s_thresh) & (fruit > 0)).astype(np.uint8)
            specular = cv2.dilate(specular, np.ones((5, 5), np.uint8), iterations=1)
            reliable = reliable * (1 - specular)
            if reliable.mean() < 0.04:
                reliable = fruit * (1 - specular)
            if reliable.mean() < 0.04:
                reliable = fruit

        return reliable.astype(np.float32)

    @staticmethod
    def _largest_component_ratio(mask):
        total = int(mask.astype(np.uint8).sum())
        if total <= 0:
            return 0.0
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if num_labels <= 1:
            return 0.0
        largest = float(stats[1:, cv2.CC_STAT_AREA].max())
        return largest / float(total)

    def _reliability_score(self, mask):
        selected_ratio = float(np.clip(mask.mean(), 0.0, 1.0))
        connectivity = float(np.clip(self._largest_component_ratio(mask), 0.0, 1.0))
        if self.loss_scale_mode in ("area", "selected_ratio"):
            reliability = selected_ratio
        elif self.loss_scale_mode in ("connectivity", "connectedness"):
            reliability = connectivity
        elif self.loss_scale_mode in ("area_x_connectivity", "product"):
            reliability = selected_ratio * connectivity
        else:
            reliability = np.sqrt(max(selected_ratio, 0.0)) * connectivity
        reliability = float(np.clip(reliability, 0.0, 1.0))
        return self.loss_scale_min + (1.0 - self.loss_scale_min) * reliability

    def get_low_high_f(self, img, radius_ratio, D):

        f = np.fft.fftn(img)  # Compute the N-dimensional discrete Fourier Transform.
        fshift = np.fft.fftshift(f)


        hight_parts_fshift = gaussian_filter_low_f(fshift.copy(), D=D)
        low_parts_fshift = gaussian_filter_high_f(fshift.copy(), D=D)

        low_parts_img = ifft(low_parts_fshift)
        high_parts_img = ifft(hight_parts_fshift)

        img_new_low = (low_parts_img - np.amin(low_parts_img)) / (
                    np.amax(low_parts_img) - np.amin(low_parts_img) + 0.00001)
        img_new_high = (high_parts_img - np.amin(high_parts_img) + 0.00001) / (
                np.amax(high_parts_img) - np.amin(high_parts_img) + 0.00001)

        # uint8
        img_new_low = np.array(img_new_low * 255, np.uint8)
        img_new_high = np.array(img_new_high * 255, np.uint8)
        return img_new_low, img_new_high



    def apply_filter(self, images, y=1):

            high_freq_results = []
            reliability_scores = []
            radius_ratio = 0.5
            for idx, image in enumerate(images):

                if self.rc_enable:
                    rgb = self._to_rgb_uint8(image)
                    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    reliable_mask = self._reliable_mask(rgb)
                    if self.loss_scale_enable:
                        reliability_scores.append(self._reliability_score(reliable_mask))
                else:
                    img = image.permute(1, 2, 0).numpy()
                    image = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                    reliable_mask = None
                    if self.loss_scale_enable:
                        reliability_scores.append(1.0)
                D = 70

                low_freq_Part_img, high_freq_part_img = self.get_low_high_f(image, radius_ratio, D)
                if y==0:
                    use_img = low_freq_Part_img
                else:
                    use_img = high_freq_part_img

                if not (self.rc_enable and self.disable_fft_mix):
                    fshift1 = fft_image(image)
                    fshift2 = fft_image(use_img)
                    lam = np.random.beta(1.0, 1.0) * 0.5
                    bbx1, bby1, bbx2, bby2 = bbox(fshift2.shape, lam)
                    fshift2[bbx1:bbx2, bby1:bby2] = fshift1[bbx1:bbx2, bby1:bby2]
                    use_img = ifft(fshift2)

                if reliable_mask is not None:
                    use_img = use_img * reliable_mask

                norm_img = cv2.normalize(use_img, None, 0, 255, cv2.NORM_MINMAX)
                use_img = np.uint8(norm_img)
                high_freq_part_img = cv2.cvtColor(use_img, cv2.COLOR_GRAY2BGR)
                transform = transforms.Compose([transforms.ToTensor()])
                high_freq_part_img = transform(high_freq_part_img)

                high_freq_results.append(high_freq_part_img)

            if self.loss_scale_enable:
                scale = torch.tensor(reliability_scores, dtype=torch.float32).mean()
                return high_freq_results, scale
            return high_freq_results
